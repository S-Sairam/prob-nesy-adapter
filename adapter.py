"""
LTN (Logic Tensor Network) Adapter Module
Lightweight adapter that takes LLM hidden states and predicts symbolic rules.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class LTNAdapter(nn.Module):
    """
    Lightweight adapter for rule-aware symbolic reasoning.
    
    Takes final hidden states from frozen LLM and outputs:
    1. Rule logits (K rules)
    2. Optional token bias vector (vocab_size)
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_rules: int,
        vocab_size: int,
        adapter_dim: int = 256,
        use_token_bias: bool = True,
        dropout: float = 0.1
    ):
        """
        Args:
            hidden_size: LLM hidden dimension
            num_rules: Number of symbolic rules
            vocab_size: Size of token vocabulary
            adapter_dim: Intermediate dimension for adapter
            use_token_bias: Whether to generate token-level biases
            dropout: Dropout probability
        """
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_rules = num_rules
        self.vocab_size = vocab_size
        self.use_token_bias = use_token_bias
        
        # Rule prediction head
        self.rule_mlp = nn.Sequential(
            nn.Linear(hidden_size, adapter_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(adapter_dim, adapter_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(adapter_dim // 2, num_rules)
        )
        
        # Optional token bias head
        if use_token_bias:
            self.token_bias_mlp = nn.Sequential(
                nn.Linear(hidden_size, adapter_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(adapter_dim, vocab_size)
            )
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.
        
        Args:
            hidden_states: [batch, seq_len, hidden_size]
            attention_mask: [batch, seq_len] optional
            
        Returns:
            rule_logits: [batch, num_rules]
            token_bias: [batch, seq_len, vocab_size] or None
        """
        batch_size, seq_len, hidden_dim = hidden_states.shape
        
        # Pool over sequence dimension (mean pooling with masking)
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_hidden = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = sum_hidden / sum_mask
        else:
            pooled = hidden_states.mean(dim=1)  # [batch, hidden_size]
        
        # Rule prediction
        rule_logits = self.rule_mlp(pooled)  # [batch, num_rules]
        
        # Token-level bias (optional)
        token_bias = None
        if self.use_token_bias:
            # Apply token bias MLP per position
            token_bias = self.token_bias_mlp(hidden_states)  # [batch, seq_len, vocab_size]
        
        return rule_logits, token_bias
    
    def get_num_parameters(self) -> int:
        """Return number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class AdapterConfig:
    """Configuration for LTN Adapter."""
    
    def __init__(
        self,
        hidden_size: int = 4096,
        num_rules: int = 7,
        vocab_size: int = 32000,
        adapter_dim: int = 256,
        use_token_bias: bool = True,
        dropout: float = 0.1
    ):
        self.hidden_size = hidden_size
        self.num_rules = num_rules
        self.vocab_size = vocab_size
        self.adapter_dim = adapter_dim
        self.use_token_bias = use_token_bias
        self.dropout = dropout
    
    def to_dict(self):
        return {
            "hidden_size": self.hidden_size,
            "num_rules": self.num_rules,
            "vocab_size": self.vocab_size,
            "adapter_dim": self.adapter_dim,
            "use_token_bias": self.use_token_bias,
            "dropout": self.dropout
        }
    
    @classmethod
    def from_dict(cls, config_dict):
        return cls(**config_dict)


def test_adapter():
    """Test adapter module."""
    print("Testing LTN Adapter...")
    
    # Configuration
    batch_size = 4
    seq_len = 128
    hidden_size = 768
    num_rules = 7
    vocab_size = 32000
    
    # Create adapter
    adapter = LTNAdapter(
        hidden_size=hidden_size,
        num_rules=num_rules,
        vocab_size=vocab_size,
        adapter_dim=256,
        use_token_bias=True
    )
    
    print(f"Adapter parameters: {adapter.get_num_parameters():,}")
    
    # Test forward pass
    hidden_states = torch.randn(batch_size, seq_len, hidden_size)
    attention_mask = torch.ones(batch_size, seq_len)
    
    rule_logits, token_bias = adapter(hidden_states, attention_mask)
    
    print(f"Rule logits shape: {rule_logits.shape}")  # [4, 7]
    print(f"Token bias shape: {token_bias.shape}")    # [4, 128, 32000]
    
    # Test without token bias
    adapter_no_bias = LTNAdapter(
        hidden_size=hidden_size,
        num_rules=num_rules,
        vocab_size=vocab_size,
        use_token_bias=False
    )
    
    rule_logits, token_bias = adapter_no_bias(hidden_states, attention_mask)
    assert token_bias is None
    print("No token bias test passed!")
    
    print("All tests passed!")


if __name__ == "__main__":
    test_adapter()
