# 🧠 LTN Adapter for Symbolic Reasoning

A complete, production-ready system for training rule-aware Logic Tensor Network (LTN) adapters on top of frozen Large Language Models for symbolic mathematical reasoning.

## 🎯 Overview

This codebase implements a parameter-efficient adapter that learns to:
1. **Predict symbolic transformation rules** (expand, factor, differentiate, etc.)
2. **Generate symbolically correct outputs** verified by SymPy
3. **Maintain consistency** with mathematical axioms and rules

The adapter is lightweight (~1-5M parameters) and can be trained on top of any HuggingFace causal LM while keeping the base model frozen.

---

## 📁 Project Structure

```
ltn-adapter/
├── sympy_synth.py          # Synthetic dataset generator
├── adapter.py              # LTN adapter module
├── model_utils.py          # Model loading and utilities
├── train.py                # Training script
├── eval.py                 # Evaluation script
├── requirements.txt        # Python dependencies
├── COLAB_SETUP.md         # Colab/Kaggle instructions
└── README.md              # This file
```

---

## 🚀 Quick Start

### 1. Installation

```bash
pip install -r requirements.txt
```

### 2. Generate Dataset

```bash
# Training set (20,000 examples)
python sympy_synth.py --n 20000 --out data/train.jsonl --seed 42

# Validation set (2,000 examples)
python sympy_synth.py --n 2000 --out data/val.jsonl --seed 123

# Test set (2,000 examples)
python sympy_synth.py --n 2000 --out data/test.jsonl --seed 456
```

### 3. Train Model

**Option A: Minimal setup (4-bit quantization)**
```bash
python train.py \
    --model_name mistralai/Mistral-7B-v0.1 \
    --train_path data/train.jsonl \
    --val_path data/val.jsonl \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \
    --num_epochs 3 \
    --learning_rate 5e-4 \
    --load_in_4bit \
    --use_amp \
    --output_dir checkpoints
```

**Option B: With LoRA**
```bash
python train.py \
    --model_name mistralai/Mistral-7B-v0.1 \
    --train_path data/train.jsonl \
    --val_path data/val.jsonl \
    --batch_size 4 \
    --gradient_accumulation_steps 4 \
    --num_epochs 3 \
    --learning_rate 5e-4 \
    --use_lora \
    --lora_r 16 \
    --lora_alpha 32 \
    --use_amp \
    --use_token_bias \
    --output_dir checkpoints
```

### 4. Evaluate

```bash
python eval.py \
    --model_name mistralai/Mistral-7B-v0.1 \
    --checkpoint_path checkpoints/best_adapter.pt \
    --test_path data/test.jsonl \
    --batch_size 8 \
    --num_qualitative 10 \
    --output_path results.json
```

---

## 📊 Supported Rules

The system currently supports 7 symbolic transformation rules:

| Rule | Description | Example |
|------|-------------|---------|
| **expand** | Distributive expansion | `(x+1)(x+2)` → `x²+3x+2` |
| **factor** | Polynomial factorization | `x²-1` → `(x-1)(x+1)` |
| **simplify** | Algebraic simplification | `(x²-1)/(x-1)` → `x+1` |
| **distribute** | Distribution over addition | `2(x+3)` → `2x+6` |
| **differentiate_product** | Product rule | `d/dx[x·sin(x)]` → `sin(x)+x·cos(x)` |
| **differentiate_chain** | Chain rule | `d/dx[sin(x²)]` → `2x·cos(x²)` |
| **differentiate_quotient** | Quotient rule | `d/dx[x/sin(x)]` | 

---

## 🏗️ Architecture

### LTN Adapter

```
                    ┌─────────────────┐
                    │  Frozen LLM     │
                    │  (Mistral/Llama)│
                    └────────┬────────┘
                             │
                    Hidden States [B, L, H]
                             │
                    ┌────────▼────────┐
                    │  LTN Adapter    │
                    │  • Rule MLP     │
                    │  • Token Bias   │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │   Outputs       │
                    │ • Rule logits   │
                    │ • LM logits     │
                    └─────────────────┘
```

**Key Features:**
- **Parameter-efficient**: Only 1-5M trainable parameters
- **Plug-and-play**: Works with any HuggingFace causal LM
- **Rule-aware**: Explicitly predicts transformation rules
- **Token-level bias**: Optional vocabulary biasing for better outputs

---

## 🔬 Training Details

### Loss Function

```python
Total Loss = λ₁·LM_Loss + λ₂·Rule_Loss + λ₃·Equiv_Loss
```

Where:
- **LM_Loss**: Standard cross-entropy on target tokens
- **Rule_Loss**: Cross-entropy on rule classification
- **Equiv_Loss**: Symbolic equivalence loss (checked via SymPy)

Default weights: `λ₁=1.0, λ₂=0.5, λ₃=0.3`

### Optimizer & Schedule

- **Optimizer**: AdamW with weight decay 0.01
- **Learning Rate**: 5e-4 (adapter-only) or 1e-4 (with LoRA)
- **Schedule**: Cosine annealing with 10% warmup
- **Gradient Clipping**: Max norm 1.0

---

## 📈 Evaluation Metrics

The evaluation script computes:

1. **Rule Accuracy**: Correct rule prediction (%)
2. **Rule Recall@k**: Top-k rule prediction accuracy
3. **Symbolic Equivalence**: SymPy-verified correctness (%)
4. **Parse Validity**: Syntactically valid expressions (%)
5. **Per-rule breakdown**: Accuracy for each transformation type

### Sample Output

```
==============================================================
EVALUATION RESULTS
==============================================================

Total samples: 2000

Metric                         Value     
----------------------------------------
Rule Accuracy                  0.8450
Rule Recall@1                  0.8450
Rule Recall@3                  0.9320
Rule Recall@5                  0.9710
Symbolic Equivalence           0.7890
Parse Validity                 0.9540

Per-Rule Performance
------------------------------------------------------------
Rule                      Count    Rule Acc     Equiv Acc    
------------------------------------------------------------
expand                    286      0.8741       0.8217
factor                    285      0.8211       0.7544
simplify                  287      0.8467       0.7770
distribute                286      0.8601       0.8112
differentiate_product     286      0.8392       0.7692
differentiate_chain       285      0.8421       0.7754
differentiate_quotient    285      0.8246       0.7509
```

---

## 🎛️ Command-Line Arguments

### `sympy_synth.py`

```bash
--n              # Number of samples (default: 10000)
--out            # Output JSONL path (default: data/synth.jsonl)
--seed           # Random seed (default: 42)
```

### `train.py`

**Model Arguments:**
```bash
--model_name           # HuggingFace model ID
--use_lora            # Enable LoRA fine-tuning
--lora_r              # LoRA rank (default: 16)
--lora_alpha          # LoRA alpha (default: 32)
--load_in_8bit        # Load model in 8-bit
--load_in_4bit        # Load model in 4-bit
```

**Training Arguments:**
```bash
--train_path                    # Training data path
--val_path                      # Validation data path
--batch_size                    # Batch size (default: 4)
--gradient_accumulation_steps   # Gradient accumulation (default: 4)
--num_epochs                    # Number of epochs (default: 3)
--learning_rate                 # Learning rate (default: 5e-4)
--use_amp                       # Enable mixed precision
```

**Loss Weights:**
```bash
--lm_loss_weight       # LM loss weight (default: 1.0)
--rule_loss_weight     # Rule loss weight (default: 0.5)
--equiv_loss_weight    # Equivalence loss weight (default: 0.3)
```

**Adapter Configuration:**
```bash
--adapter_dim         # Adapter hidden dimension (default: 256)
--use_token_bias     # Enable token-level biasing
```

### `eval.py`

```bash
--model_name          # HuggingFace model ID
--checkpoint_path     # Path to adapter checkpoint
--test_path          # Test data path
--batch_size         # Batch size (default: 8)
--num_qualitative    # Number of qualitative examples (default: 10)
--output_path        # JSON output path
```

---

## 💡 Advanced Usage

### Custom Rules

Add new rules to `sympy_synth.py`:

```python
def generate_custom_rule_example(self) -> Dict:
    """Your custom rule logic."""
    expr = ...  # Create expression
    result = ...  # Apply transformation
    
    return {
        "prompt": f"Apply my rule: {expr}",
        "target": str(result),
        "rule_label": "my_custom_rule",
        "intermediate_steps": [...]
    }
```

Then update `RULES` list and `RULE_TO_IDX` in both `sympy_synth.py` and `train.py`.

### Using Different Base Models

```bash
# Small models (1-3B parameters)
--model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0
--model_name microsoft/phi-2

# Medium models (7B parameters)  
--model_name mistralai/Mistral-7B-Instruct-v0.2
--model_name meta-llama/Llama-2-7b-hf
--model_name Qwen/Qwen-7B

# Large models (13B+ parameters)
--model_name mistralai/Mixtral-8x7B-v0.1
--model_name meta-llama/Llama-2-13b-hf
```

### Hyperparameter Tuning

Key hyperparameters to tune:

1. **Loss weights**: Balance between LM, rule, and equivalence losses
2. **Learning rate**: Higher for adapter-only (5e-4), lower with LoRA (1e-4)
3. **Adapter dimension**: Larger = more capacity but slower (128-512)
4. **Batch size**: Maximize based on available memory

---

## 🐛 Troubleshooting

### CUDA Out of Memory

**Solutions:**
1. Reduce batch size: `--batch_size 1`
2. Increase gradient accumulation: `--gradient_accumulation_steps 32`
3. Use quantization: `--load_in_4bit`
4. Reduce adapter dimension: `--adapter_dim 128`

### Poor Convergence

**Solutions:**
1. Increase learning rate: `--learning_rate 1e-3`
2. Generate more data: `--n 50000`
3. Adjust loss weights: `--rule_loss_weight 1.0`
4. Train longer: `--num_epochs 5`

### Slow Training

**Solutions:**
1. Enable AMP: `--use_amp`
2. Increase batch size if memory allows
3. Use faster base model (smaller models)
4. Reduce equivalence checks (expensive)

---

## 📚 Citation

If you use this code, please cite:

```bibtex
@software{ltn_adapter_2024,
  title={LTN Adapter for Symbolic Reasoning},
  author={Your Name},
  year={2024},
  url={https://github.com/your-repo/ltn-adapter}
}
```

---

## 📄 License

MIT License - see LICENSE file for details.

---

## 🤝 Contributing

Contributions welcome! Areas for improvement:

1. **More rules**: Integration, trigonometric identities, logarithms
2. **Better datasets**: Real math problems, competition questions
3. **Multi-step reasoning**: Chain multiple transformations
4. **Proof verification**: Verify step-by-step derivations
5. **Interactive demo**: Gradio/Streamlit interface

---

## 📞 Support

For issues and questions:
- Open an issue on GitHub
- Check `COLAB_SETUP.md` for Colab-specific help
- Review error logs carefully before reporting

---

**Built with ❤️ for advancing symbolic AI reasoning**
