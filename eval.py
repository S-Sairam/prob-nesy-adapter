"""
Evaluation script for trained LTN adapter.
Computes: symbolic equivalence, rule accuracy, parse validity, step consistency.
"""

import argparse
import json
from collections import defaultdict
from typing import Dict, List
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr

from adapter import AdapterConfig
from model_utils import load_model_and_adapter, load_adapter_checkpoint
from train import SymbolicReasoningDataset, RULE_TO_IDX


class Evaluator:
    """Comprehensive evaluation for LTN adapter."""
    
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.idx_to_rule = {v: k for k, v in RULE_TO_IDX.items()}
    
    def parse_expression(self, text: str):
        """Try to parse expression with SymPy."""
        try:
            return parse_expr(text, evaluate=False)
        except:
            return None
    
    def are_equivalent(self, expr1_str: str, expr2_str: str) -> bool:
        """Check symbolic equivalence."""
        try:
            e1 = parse_expr(expr1_str, evaluate=False)
            e2 = parse_expr(expr2_str, evaluate=False)
            diff = sp.simplify(e1 - e2)
            return diff == 0 or (hasattr(diff, 'is_zero') and diff.is_zero)
        except:
            return False
    
    @torch.no_grad()
    def evaluate_batch(self, batch):
        """Evaluate a single batch."""
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        
        # Forward pass for rule prediction
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        rule_logits = outputs["rule_logits"]
        rule_preds = torch.argmax(rule_logits, dim=-1)
        
        # Generate text outputs
        generated_ids = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id
        )
        
        # Decode
        generated_texts = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        
        # Extract answers (after "A: ")
        answers = []
        for text in generated_texts:
            if "A: " in text:
                answer = text.split("A: ")[-1].strip()
            else:
                answer = text.strip()
            answers.append(answer)
        
        return {
            "rule_preds": rule_preds.cpu(),
            "rule_logits": rule_logits.cpu(),
            "answers": answers
        }
    
    def compute_metrics(self, dataset, batch_size=8):
        """Compute all evaluation metrics."""
        
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2
        )
        
        # Accumulators
        total_samples = 0
        
        # Rule accuracy
        correct_rules = 0
        rule_confusion = defaultdict(lambda: defaultdict(int))
        
        # Top-k rule accuracy
        correct_rules_at_k = {k: 0 for k in [1, 3, 5]}
        
        # Symbolic equivalence
        equiv_correct = 0
        
        # Parse validity
        parse_valid = 0
        
        # Per-rule metrics
        rule_metrics = {rule: {"total": 0, "correct": 0, "equiv": 0} 
                        for rule in RULE_TO_IDX.keys()}
        
        self.model.eval()
        
        for batch in tqdm(loader, desc="Evaluating"):
            batch_size = batch["input_ids"].size(0)
            total_samples += batch_size
            
            # Get predictions
            results = self.evaluate_batch(batch)
            
            rule_preds = results["rule_preds"]
            rule_logits = results["rule_logits"]
            answers = results["answers"]
            
            # Ground truth
            rule_labels = batch["rule_label"]
            target_texts = batch["target_text"]
            
            for i in range(batch_size):
                pred_rule_idx = rule_preds[i].item()
                true_rule_idx = rule_labels[i].item()
                
                pred_rule = self.idx_to_rule.get(pred_rule_idx, "unknown")
                true_rule = self.idx_to_rule.get(true_rule_idx, "unknown")
                
                # Rule accuracy
                if pred_rule_idx == true_rule_idx:
                    correct_rules += 1
                    rule_metrics[true_rule]["correct"] += 1
                
                rule_metrics[true_rule]["total"] += 1
                rule_confusion[true_rule][pred_rule] += 1
                
                # Top-k rule accuracy
                topk_values, topk_indices = torch.topk(rule_logits[i], k=5)
                for k in [1, 3, 5]:
                    if true_rule_idx in topk_indices[:k]:
                        correct_rules_at_k[k] += 1
                
                # Parse validity
                pred_expr = self.parse_expression(answers[i])
                if pred_expr is not None:
                    parse_valid += 1
                
                # Symbolic equivalence
                is_equiv = self.are_equivalent(answers[i], target_texts[i])
                if is_equiv:
                    equiv_correct += 1
                    rule_metrics[true_rule]["equiv"] += 1
        
        # Compute final metrics
        metrics = {
            "total_samples": total_samples,
            "rule_accuracy": correct_rules / total_samples,
            "rule_recall@1": correct_rules_at_k[1] / total_samples,
            "rule_recall@3": correct_rules_at_k[3] / total_samples,
            "rule_recall@5": correct_rules_at_k[5] / total_samples,
            "symbolic_equivalence": equiv_correct / total_samples,
            "parse_validity": parse_valid / total_samples,
            "per_rule_metrics": {}
        }
        
        # Per-rule breakdown
        for rule, stats in rule_metrics.items():
            if stats["total"] > 0:
                metrics["per_rule_metrics"][rule] = {
                    "count": stats["total"],
                    "rule_accuracy": stats["correct"] / stats["total"],
                    "equiv_accuracy": stats["equiv"] / stats["total"]
                }
        
        # Confusion matrix
        metrics["confusion_matrix"] = dict(rule_confusion)
        
        return metrics
    
    def print_metrics(self, metrics: Dict):
        """Pretty print evaluation metrics."""
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        
        print(f"\nTotal samples: {metrics['total_samples']}")
        print(f"\n{'Metric':<30} {'Value':<10}")
        print("-"*40)
        print(f"{'Rule Accuracy':<30} {metrics['rule_accuracy']:.4f}")
        print(f"{'Rule Recall@1':<30} {metrics['rule_recall@1']:.4f}")
        print(f"{'Rule Recall@3':<30} {metrics['rule_recall@3']:.4f}")
        print(f"{'Rule Recall@5':<30} {metrics['rule_recall@5']:.4f}")
        print(f"{'Symbolic Equivalence':<30} {metrics['symbolic_equivalence']:.4f}")
        print(f"{'Parse Validity':<30} {metrics['parse_validity']:.4f}")
        
        print(f"\n{'Per-Rule Performance'}")
        print("-"*60)
        print(f"{'Rule':<25} {'Count':<8} {'Rule Acc':<12} {'Equiv Acc':<12}")
        print("-"*60)
        
        for rule, stats in sorted(metrics["per_rule_metrics"].items()):
            print(f"{rule:<25} {stats['count']:<8} "
                  f"{stats['rule_accuracy']:<12.4f} {stats['equiv_accuracy']:<12.4f}")
        
        print("\n" + "="*60)
    
    def run_qualitative_analysis(self, dataset, num_examples=10):
        """Show qualitative examples."""
        print("\n" + "="*60)
        print("QUALITATIVE EXAMPLES")
        print("="*60)
        
        loader = DataLoader(dataset, batch_size=1, shuffle=True)
        
        examples_shown = 0
        for batch in loader:
            if examples_shown >= num_examples:
                break
            
            results = self.evaluate_batch(batch)
            
            prompt = batch["prompt_text"][0]
            target = batch["target_text"][0]
            prediction = results["answers"][0]
            
            true_rule_idx = batch["rule_label"][0].item()
            pred_rule_idx = results["rule_preds"][0].item()
            
            true_rule = self.idx_to_rule[true_rule_idx]
            pred_rule = self.idx_to_rule[pred_rule_idx]
            
            is_equiv = self.are_equivalent(prediction, target)
            
            print(f"\n{'='*60}")
            print(f"Example {examples_shown + 1}")
            print(f"{'='*60}")
            print(f"Prompt: {prompt}")
            print(f"Target: {target}")
            print(f"Predicted: {prediction}")
            print(f"True Rule: {true_rule}")
            print(f"Pred Rule: {pred_rule}")
            print(f"Rule Correct: {true_rule == pred_rule}")
            print(f"Symbolically Equivalent: {is_equiv}")
            
            examples_shown += 1


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained LTN adapter")
    
    # Model args
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--load_in_8bit", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    
    # Data args
    parser.add_argument("--test_path", type=str, required=True)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    
    # Evaluation args
    parser.add_argument("--num_qualitative", type=int, default=10)
    parser.add_argument("--output_path", type=str, default=None)
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    adapter_config = AdapterConfig(
        num_rules=len(RULE_TO_IDX),
        adapter_dim=256
    )
    
    print(f"Loading model: {args.model_name}")
    model, tokenizer = load_model_and_adapter(
        model_name=args.model_name,
        adapter_config=adapter_config,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
        device_map=device
    )
    
    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint_path}")
    metadata = load_adapter_checkpoint(model, args.checkpoint_path, device=str(device))
    print(f"Checkpoint metadata: {metadata}")
    
    # Load test dataset
    print(f"Loading test data: {args.test_path}")
    test_dataset = SymbolicReasoningDataset(
        args.test_path,
        tokenizer,
        max_length=args.max_length
    )
    
    # Evaluate
    evaluator = Evaluator(model, tokenizer, device)
    
    print("\nComputing metrics...")
    metrics = evaluator.compute_metrics(test_dataset, batch_size=args.batch_size)
    
    # Print results
    evaluator.print_metrics(metrics)
    
    # Qualitative analysis
    evaluator.run_qualitative_analysis(test_dataset, num_examples=args.num_qualitative)
    
    # Save metrics
    if args.output_path:
        with open(args.output_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"\nSaved metrics to {args.output_path}")


if __name__ == "__main__":
    main()
