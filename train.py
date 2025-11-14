"""
Complete training script for LTN adapter on symbolic reasoning tasks.
Supports: LM loss, rule loss, symbolic equivalence loss, LoRA, mixed precision.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from transformers import get_cosine_schedule_with_warmup
from tqdm import tqdm
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr

from adapter import AdapterConfig
from model_utils import (
    load_model_and_adapter,
    save_adapter_checkpoint,
    count_trainable_parameters
)


# Rule mapping
RULE_TO_IDX = {
    "expand": 0,
    "factor": 1,
    "simplify": 2,
    "distribute": 3,
    "differentiate_product": 4,
    "differentiate_chain": 5,
    "differentiate_quotient": 6
}


class SymbolicReasoningDataset(Dataset):
    """Dataset for symbolic reasoning tasks."""
    
    def __init__(
        self,
        jsonl_path: str,
        tokenizer,
        max_length: int = 512,
        rule_to_idx: Dict[str, int] = None
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.rule_to_idx = rule_to_idx or RULE_TO_IDX
        
        # Load data
        self.examples = []
        with open(jsonl_path, 'r') as f:
            for line in f:
                self.examples.append(json.loads(line))
        
        print(f"Loaded {len(self.examples)} examples from {jsonl_path}")
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        # Format: "Q: {prompt}\nA: {target}"
        text = f"Q: {example['prompt']}\nA: {example['target']}"
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        
        # Labels for LM loss (mask prompt, only supervise answer)
        labels = input_ids.clone()
        prompt_text = f"Q: {example['prompt']}\nA: "
        prompt_encoding = self.tokenizer(prompt_text, add_special_tokens=False)
        prompt_len = len(prompt_encoding["input_ids"])
        labels[:prompt_len] = -100  # Ignore prompt tokens
        
        # Rule label
        rule_label = self.rule_to_idx.get(example['rule_label'], 0)
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "rule_label": torch.tensor(rule_label, dtype=torch.long),
            "target_text": example['target'],
            "prompt_text": example['prompt']
        }


class SymbolicEquivalenceChecker:
    """Check symbolic equivalence using SymPy with caching."""
    
    def __init__(self):
        self.cache = {}
    
    def are_equivalent(self, expr1: str, expr2: str) -> bool:
        """Check if two expressions are symbolically equivalent."""
        cache_key = (expr1, expr2)
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        try:
            # Parse expressions
            e1 = parse_expr(expr1, evaluate=False)
            e2 = parse_expr(expr2, evaluate=False)
            
            # Simplify difference
            diff = sp.simplify(e1 - e2)
            
            # Check if difference is zero
            result = diff == 0 or (hasattr(diff, 'is_zero') and diff.is_zero)
            
            self.cache[cache_key] = result
            return result
            
        except Exception as e:
            # If parsing fails, fall back to string comparison
            self.cache[cache_key] = False
            return False


class Trainer:
    """Trainer for LTN adapter."""
    
    def __init__(
        self,
        model,
        tokenizer,
        train_dataset,
        val_dataset,
        args,
        device
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.args = args
        self.device = device
        
        # Move model to device
        self.model = self.model.to(device)
        
        # Equivalence checker
        self.equiv_checker = SymbolicEquivalenceChecker()
        
        # DataLoaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        ) if val_dataset else None
        
        # Optimizer (only adapter parameters)
        self.optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.learning_rate,
            weight_decay=args.weight_decay
        )
        
        # Scheduler
        total_steps = len(self.train_loader) * args.num_epochs // args.gradient_accumulation_steps
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps
        )
        
        # Mixed precision
        self.scaler = GradScaler() if args.use_amp else None
        
        # Tracking
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        # Loss weights
        self.lm_loss_weight = args.lm_loss_weight
        self.rule_loss_weight = args.rule_loss_weight
        self.equiv_loss_weight = args.equiv_loss_weight
    
    def compute_losses(self, batch, outputs):
        """Compute all losses."""
        losses = {}
        
        # 1. Language modeling loss
        if "lm_loss" in outputs:
            losses["lm_loss"] = outputs["lm_loss"]
        else:
            lm_logits = outputs["lm_logits"]
            labels = batch["labels"].to(self.device)
            shift_logits = lm_logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            lm_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100
            )
            losses["lm_loss"] = lm_loss
        
        # 2. Rule supervision loss
        rule_logits = outputs["rule_logits"]
        rule_labels = batch["rule_label"].to(self.device)
        rule_loss = F.cross_entropy(rule_logits, rule_labels)
        losses["rule_loss"] = rule_loss
        
        # 3. Symbolic equivalence loss (sampled to reduce computation)
        if self.equiv_loss_weight > 0 and self.global_step % 10 == 0:
            equiv_acc = self.compute_equivalence_accuracy(batch, outputs)
            # Convert accuracy to loss (1 - accuracy)
            equiv_loss = 1.0 - equiv_acc
            losses["equiv_loss"] = equiv_loss
            losses["equiv_acc"] = equiv_acc
        else:
            losses["equiv_loss"] = torch.tensor(0.0, device=self.device)
            losses["equiv_acc"] = torch.tensor(0.0, device=self.device)
        
        # Total loss
        total_loss = (
            self.lm_loss_weight * losses["lm_loss"] +
            self.rule_loss_weight * losses["rule_loss"] +
            self.equiv_loss_weight * losses["equiv_loss"]
        )
        losses["total_loss"] = total_loss
        
        return losses
    
    def compute_equivalence_accuracy(self, batch, outputs):
        """Compute symbolic equivalence accuracy."""
        batch_size = batch["input_ids"].size(0)
        
        # Generate predictions
        with torch.no_grad():
            generated_ids = self.model.generate(
                input_ids=batch["input_ids"].to(self.device),
                attention_mask=batch["attention_mask"].to(self.device),
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        # Decode predictions
        predictions = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        
        # Extract answer part (after "A: ")
        pred_answers = []
        for pred in predictions:
            if "A: " in pred:
                pred_answers.append(pred.split("A: ")[-1].strip())
            else:
                pred_answers.append(pred.strip())
        
        # Check equivalence
        correct = 0
        for pred, target in zip(pred_answers, batch["target_text"]):
            if self.equiv_checker.are_equivalent(pred, target):
                correct += 1
        
        return correct / batch_size
    
    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0
        total_lm_loss = 0
        total_rule_loss = 0
        total_equiv_acc = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        
        for step, batch in enumerate(pbar):
            # Move to device
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            # Forward pass
            if self.args.use_amp:
                with autocast():
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                    losses = self.compute_losses(batch, outputs)
                    loss = losses["total_loss"] / self.args.gradient_accumulation_steps
            else:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                losses = self.compute_losses(batch, outputs)
                loss = losses["total_loss"] / self.args.gradient_accumulation_steps
            
            # Backward pass
            if self.args.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Update weights
            if (step + 1) % self.args.gradient_accumulation_steps == 0:
                if self.args.use_amp:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
                    self.optimizer.step()
                
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1
            
            # Tracking
            total_loss += losses["total_loss"].item()
            total_lm_loss += losses["lm_loss"].item()
            total_rule_loss += losses["rule_loss"].item()
            if "equiv_acc" in losses:
                total_equiv_acc += losses["equiv_acc"].item()
            
            # Update progress bar
            pbar.set_postfix({
                "loss": f"{losses['total_loss'].item():.4f}",
                "lm": f"{losses['lm_loss'].item():.4f}",
                "rule": f"{losses['rule_loss'].item():.4f}",
                "lr": f"{self.scheduler.get_last_lr()[0]:.2e}"
            })
            
            # Periodic logging
            if self.global_step % self.args.logging_steps == 0:
                print(f"\nStep {self.global_step}: Loss={total_loss/(step+1):.4f}, "
                      f"LM={total_lm_loss/(step+1):.4f}, Rule={total_rule_loss/(step+1):.4f}")
        
        return {
            "loss": total_loss / len(self.train_loader),
            "lm_loss": total_lm_loss / len(self.train_loader),
            "rule_loss": total_rule_loss / len(self.train_loader)
        }
    
    @torch.no_grad()
    def evaluate(self):
        """Evaluate on validation set."""
        if self.val_loader is None:
            return {}
        
        self.model.eval()
        
        total_loss = 0
        total_lm_loss = 0
        total_rule_loss = 0
        
        for batch in tqdm(self.val_loader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            losses = self.compute_losses(batch, outputs)
            
            total_loss += losses["total_loss"].item()
            total_lm_loss += losses["lm_loss"].item()
            total_rule_loss += losses["rule_loss"].item()
        
        return {
            "val_loss": total_loss / len(self.val_loader),
            "val_lm_loss": total_lm_loss / len(self.val_loader),
            "val_rule_loss": total_rule_loss / len(self.val_loader)
        }
    
    def train(self):
        """Full training loop."""
        print("Starting training...")
        print(f"Total steps: {len(self.train_loader) * self.args.num_epochs}")
        
        for epoch in range(self.args.num_epochs):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch + 1}/{self.args.num_epochs}")
            print(f"{'='*50}")
            
            # Train
            train_metrics = self.train_epoch(epoch)
            print(f"\nTrain metrics: {train_metrics}")
            
            # Evaluate
            if self.val_loader:
                val_metrics = self.evaluate()
                print(f"Val metrics: {val_metrics}")
                
                # Save best model
                if val_metrics["val_loss"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["val_loss"]
                    save_path = os.path.join(self.args.output_dir, "best_adapter.pt")
                    save_adapter_checkpoint(
                        self.model,
                        AdapterConfig(),  # Will be updated
                        save_path,
                        metadata={"epoch": epoch, "val_loss": val_metrics["val_loss"]}
                    )
                    print(f"Saved best model to {save_path}")
            
            # Save checkpoint
            if (epoch + 1) % self.args.save_epochs == 0:
                save_path = os.path.join(self.args.output_dir, f"adapter_epoch_{epoch+1}.pt")
                save_adapter_checkpoint(
                    self.model,
                    AdapterConfig(),
                    save_path,
                    metadata={"epoch": epoch}
                )
        
        print("\nTraining complete!")


def main():
    parser = argparse.ArgumentParser(description="Train LTN adapter for symbolic reasoning")
    
    # Model args
    parser.add_argument("--model_name", type=str, default="mistralai/Mistral-7B-v0.1")
    parser.add_argument("--use_lora", action="store_true", help="Use LoRA")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--load_in_8bit", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    
    # Data args
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--val_path", type=str, default=None)
    parser.add_argument("--max_length", type=int, default=512)
    
    # Training args
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--use_amp", action="store_true", help="Use mixed precision")
    
    # Loss weights
    parser.add_argument("--lm_loss_weight", type=float, default=1.0)
    parser.add_argument("--rule_loss_weight", type=float, default=0.5)
    parser.add_argument("--equiv_loss_weight", type=float, default=0.3)
    
    # Adapter args
    parser.add_argument("--adapter_dim", type=int, default=256)
    parser.add_argument("--use_token_bias", action="store_true")
    
    # Logging
    parser.add_argument("--output_dir", type=str, default="checkpoints")
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--save_epochs", type=int, default=1)
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load model
    adapter_config = AdapterConfig(
        num_rules=len(RULE_TO_IDX),
        adapter_dim=args.adapter_dim,
        use_token_bias=args.use_token_bias
    )
    
    model, tokenizer = load_model_and_adapter(
        model_name=args.model_name,
        adapter_config=adapter_config,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
        torch_dtype=torch.bfloat16 if args.use_amp else torch.float32
    )
    
    trainable, total = count_trainable_parameters(model)
    print(f"Trainable: {trainable:,} / Total: {total:,} ({100*trainable/total:.2f}%)")
    
    # Load datasets
    train_dataset = SymbolicReasoningDataset(
        args.train_path,
        tokenizer,
        max_length=args.max_length
    )
    
    val_dataset = None
    if args.val_path:
        val_dataset = SymbolicReasoningDataset(
            args.val_path,
            tokenizer,
            max_length=args.max_length
        )
    
    # Train
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        args=args,
        device=device
    )
    
    trainer.train()


if __name__ == "__main__":
    main()
