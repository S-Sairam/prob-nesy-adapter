"""
Model utilities: wrapper for frozen LLM + LTN adapter
Supports HuggingFace models, optional LoRA, 4/8-bit quantization
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType
from typing import Optional, Dict, Any
import warnings

from adapter import LTNAdapter, AdapterConfig


class LTNModelWrapper(nn.Module):
    """
    Wrapper combining frozen (or LoRA) LLM with LTN adapter.
    Returns both LM logits and rule logits.
    """
    
    def __init__(
        self,
        base_model: nn.Module,
        adapter: LTNAdapter,
        tokenizer: Any,
        use_token_bias: bool = True
    ):
        super().__init__()
        
        self.base_model = base_model
        self.adapter = adapter
        self.tokenizer = tokenizer
        self.use_token_bias = use_token_bias
        
        # Freeze base model by default
        for param in self.base_model.parameters():
            param.requires_grad = False
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_hidden_states: bool = True
    ):
        """
        Forward pass through base model and adapter.
        
        Returns:
            dict with keys: lm_logits, rule_logits, token_bias (optional), loss (optional)
        """
        # Get base model outputs
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=True,
            return_dict=True
        )
        
        lm_logits = outputs.logits  # [batch, seq_len, vocab_size]
        hidden_states = outputs.hidden_states[-1]  # Last layer: [batch, seq_len, hidden_size]
        
        # Pass through adapter
        rule_logits, token_bias = self.adapter(hidden_states, attention_mask)
        
        # Optionally apply token bias to LM logits
        if self.use_token_bias and token_bias is not None:
            lm_logits = lm_logits + token_bias * 0.1  # Scale bias to avoid overwhelming LM logits
        
        result = {
            "lm_logits": lm_logits,
            "rule_logits": rule_logits,
            "token_bias": token_bias,
            "hidden_states": hidden_states
        }
        
        # Include base model loss if labels provided
        if labels is not None and hasattr(outputs, 'loss'):
            result["lm_loss"] = outputs.loss
        
        return result
    
    def generate(self, input_ids, attention_mask=None, max_new_tokens=128, **kwargs):
        """Generation wrapper."""
        return self.base_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            **kwargs
        )


def load_model_and_adapter(
    model_name: str,
    adapter_config: AdapterConfig,
    use_lora: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    load_in_8bit: bool = False,
    load_in_4bit: bool = False,
    device_map: str = "auto",
    torch_dtype: Optional[torch.dtype] = None
) -> tuple[LTNModelWrapper, Any]:
    """
    Load HuggingFace model with LTN adapter.
    
    Args:
        model_name: HF model identifier (e.g., 'mistralai/Mistral-7B-v0.1')
        adapter_config: Configuration for LTN adapter
        use_lora: Whether to use LoRA for efficient fine-tuning
        lora_r: LoRA rank
        lora_alpha: LoRA alpha
        load_in_8bit: Load model in 8-bit precision
        load_in_4bit: Load model in 4-bit precision  
        device_map: Device mapping strategy
        torch_dtype: Torch dtype for model weights
        
    Returns:
        (model_wrapper, tokenizer)
    """
    print(f"Loading base model: {model_name}")
    
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Quantization config
    quantization_config = None
    if load_in_4bit or load_in_8bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit,
            bnb_4bit_compute_dtype=torch_dtype or torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
    
    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map=device_map,
        torch_dtype=torch_dtype,
        trust_remote_code=True
    )
    
    # Apply LoRA if requested
    if use_lora:
        print(f"Applying LoRA (r={lora_r}, alpha={lora_alpha})")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.1,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none"
        )
        base_model = get_peft_model(base_model, lora_config)
        base_model.print_trainable_parameters()
    
    # Update adapter config with model specifics
    adapter_config.hidden_size = base_model.config.hidden_size
    adapter_config.vocab_size = base_model.config.vocab_size
    
    # Create adapter
    print("Creating LTN adapter...")
    adapter = LTNAdapter(
        hidden_size=adapter_config.hidden_size,
        num_rules=adapter_config.num_rules,
        vocab_size=adapter_config.vocab_size,
        adapter_dim=adapter_config.adapter_dim,
        use_token_bias=adapter_config.use_token_bias,
        dropout=adapter_config.dropout
    )
    
    print(f"Adapter parameters: {adapter.get_num_parameters():,}")
    
    # Create wrapper
    model_wrapper = LTNModelWrapper(
        base_model=base_model,
        adapter=adapter,
        tokenizer=tokenizer,
        use_token_bias=adapter_config.use_token_bias
    )
    
    return model_wrapper, tokenizer


def count_trainable_parameters(model: nn.Module) -> tuple[int, int]:
    """Count trainable and total parameters."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def save_adapter_checkpoint(
    model_wrapper: LTNModelWrapper,
    adapter_config: AdapterConfig,
    save_path: str,
    metadata: Optional[Dict] = None
):
    """Save only adapter weights (not full LLM)."""
    checkpoint = {
        "adapter_state_dict": model_wrapper.adapter.state_dict(),
        "adapter_config": adapter_config.to_dict(),
        "metadata": metadata or {}
    }
    torch.save(checkpoint, save_path)
    print(f"Saved adapter checkpoint to {save_path}")


def load_adapter_checkpoint(
    model_wrapper: LTNModelWrapper,
    checkpoint_path: str,
    device: str = "cuda"
):
    """Load adapter weights from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_wrapper.adapter.load_state_dict(checkpoint["adapter_state_dict"])
    print(f"Loaded adapter checkpoint from {checkpoint_path}")
    return checkpoint.get("metadata", {})


if __name__ == "__main__":
    # Test loading
    print("Testing model loading...")
    
    adapter_config = AdapterConfig(
        num_rules=7,
        adapter_dim=256,
        use_token_bias=True
    )
    
    # Use a small model for testing
    try:
        model, tokenizer = load_model_and_adapter(
            model_name="gpt2",  # Small model for testing
            adapter_config=adapter_config,
            use_lora=False,
            device_map="cpu"
        )
        
        trainable, total = count_trainable_parameters(model)
        print(f"Trainable parameters: {trainable:,}")
        print(f"Total parameters: {total:,}")
        print(f"Trainable ratio: {100 * trainable / total:.2f}%")
        
        # Test forward pass
        text = "Expand the expression: (x+1)(x+2)"
        inputs = tokenizer(text, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        print(f"LM logits shape: {outputs['lm_logits'].shape}")
        print(f"Rule logits shape: {outputs['rule_logits'].shape}")
        
        print("Model loading test passed!")
        
    except Exception as e:
        print(f"Test failed (expected in minimal env): {e}")
