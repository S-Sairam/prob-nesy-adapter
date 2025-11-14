# 🚀 Google Colab / Kaggle Setup Guide

This guide provides step-by-step instructions for running the LTN adapter training pipeline in Google Colab or Kaggle notebooks.

## 📋 Prerequisites

- **Google Colab**: Free tier works, but T4 GPU recommended
- **Kaggle**: P100 or T4 GPU recommended  
- **Estimated Time**: 2-4 hours for full pipeline (depending on dataset size)

---

## 🔧 Setup (Cell 1)

```python
# Check GPU availability
!nvidia-smi

# Install dependencies
!pip install -q torch transformers accelerate peft bitsandbytes sympy tqdm datasets sentencepiece protobuf
```

---

## 📁 Project Setup (Cell 2)

```python
# Create project structure
!mkdir -p data checkpoints

# Download code files (assuming they're in your Drive or repo)
# Option 1: Clone from repository
# !git clone https://github.com/your-repo/ltn-adapter.git
# %cd ltn-adapter

# Option 2: Upload files directly to Colab
# Use Colab's file upload widget or mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Copy files from Drive (adjust path as needed)
# !cp /content/drive/MyDrive/ltn-adapter/*.py .
```

---

## 📊 Generate Synthetic Dataset (Cell 3)

```python
# Generate training data
!python sympy_synth.py --n 20000 --out data/train.jsonl --seed 42

# Generate validation data
!python sympy_synth.py --n 2000 --out data/val.jsonl --seed 123

# Generate test data
!python sympy_synth.py --n 2000 --out data/test.jsonl --seed 456

# Verify dataset
import json

print("Sample training example:")
with open('data/train.jsonl', 'r') as f:
    example = json.loads(f.readline())
    print(json.dumps(example, indent=2))
```

Expected output:
```json
{
  "prompt": "Expand the expression: (2*x + 3)*(3*x - 1)",
  "target": "6*x**2 + 7*x - 3",
  "rule_label": "expand",
  "intermediate_steps": [...]
}
```

---

## 🎯 Training Options

### Option A: Minimal Memory (4-bit quantization)
**Recommended for Colab Free Tier**

```python
# Cell 4: Train with 4-bit quantization (lowest memory)
!python train.py \
    --model_name "mistralai/Mistral-7B-v0.1" \
    --train_path data/train.jsonl \
    --val_path data/val.jsonl \
    --batch_size 1 \
    --gradient_accumulation_steps 16 \
    --num_epochs 2 \
    --learning_rate 5e-4 \
    --load_in_4bit \
    --use_amp \
    --adapter_dim 128 \
    --lm_loss_weight 1.0 \
    --rule_loss_weight 0.5 \
    --equiv_loss_weight 0.3 \
    --output_dir checkpoints \
    --logging_steps 50 \
    --save_epochs 1
```

**Memory usage**: ~6-8 GB VRAM

---

### Option B: Standard Training (8-bit)
**Recommended for Colab Pro or Kaggle**

```python
# Cell 4: Train with 8-bit quantization
!python train.py \
    --model_name "mistralai/Mistral-7B-v0.1" \
    --train_path data/train.jsonl \
    --val_path data/val.jsonl \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \
    --num_epochs 3 \
    --learning_rate 5e-4 \
    --load_in_8bit \
    --use_amp \
    --adapter_dim 256 \
    --lm_loss_weight 1.0 \
    --rule_loss_weight 0.5 \
    --equiv_loss_weight 0.3 \
    --output_dir checkpoints \
    --logging_steps 50 \
    --save_epochs 1
```

**Memory usage**: ~12-15 GB VRAM

---

### Option C: Full Precision with LoRA
**Best quality (requires Colab Pro+ or Kaggle)**

```python
# Cell 4: Train with LoRA
!python train.py \
    --model_name "mistralai/Mistral-7B-v0.1" \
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
    --adapter_dim 256 \
    --use_token_bias \
    --lm_loss_weight 1.0 \
    --rule_loss_weight 0.5 \
    --equiv_loss_weight 0.3 \
    --output_dir checkpoints \
    --logging_steps 50 \
    --save_epochs 1
```

**Memory usage**: ~18-22 GB VRAM

---

## 📈 Monitor Training (Cell 5)

```python
# View training logs
!tail -f checkpoints/training.log  # If logging to file

# Or monitor with TensorBoard (optional)
# %load_ext tensorboard
# %tensorboard --logdir checkpoints
```

---

## 🧪 Evaluation (Cell 6)

```python
# Evaluate best checkpoint
!python eval.py \
    --model_name "mistralai/Mistral-7B-v0.1" \
    --checkpoint_path checkpoints/best_adapter.pt \
    --test_path data/test.jsonl \
    --batch_size 4 \
    --num_qualitative 10 \
    --output_path results.json \
    --load_in_4bit  # Match training quantization
```

---

## 📊 View Results (Cell 7)

```python
import json

# Load and display results
with open('results.json', 'r') as f:
    results = json.load(f)

print("="*60)
print("EVALUATION SUMMARY")
print("="*60)
print(f"Rule Accuracy: {results['rule_accuracy']:.4f}")
print(f"Symbolic Equivalence: {results['symbolic_equivalence']:.4f}")
print(f"Parse Validity: {results['parse_validity']:.4f}")
print(f"\nRule Recall@3: {results['rule_recall@3']:.4f}")

print("\n" + "="*60)
print("PER-RULE PERFORMANCE")
print("="*60)
for rule, metrics in results['per_rule_metrics'].items():
    print(f"{rule:25} | Rule: {metrics['rule_accuracy']:.3f} | Equiv: {metrics['equiv_accuracy']:.3f}")
```

---

## 💾 Save Checkpoints to Drive (Cell 8)

```python
# Copy best checkpoint to Google Drive for persistence
!cp -r checkpoints /content/drive/MyDrive/ltn-adapter-checkpoints
!cp results.json /content/drive/MyDrive/ltn-adapter-checkpoints/

print("✅ Checkpoints saved to Google Drive!")
```

---

## 🔬 Quick Test Generation (Cell 9)

```python
# Test the model on custom inputs
import torch
from transformers import AutoTokenizer
from model_utils import load_model_and_adapter, load_adapter_checkpoint
from adapter import AdapterConfig

# Load model
device = "cuda" if torch.cuda.is_available() else "cpu"
adapter_config = AdapterConfig(num_rules=7, adapter_dim=256)

model, tokenizer = load_model_and_adapter(
    model_name="mistralai/Mistral-7B-v0.1",
    adapter_config=adapter_config,
    load_in_4bit=True,
    device_map=device
)

# Load trained adapter
load_adapter_checkpoint(model, "checkpoints/best_adapter.pt", device=device)
model.eval()

# Test
test_prompt = "Q: Expand the expression: (x+2)(x+3)\nA: "
inputs = tokenizer(test_prompt, return_tensors="pt").to(device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=64)
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("Input:", test_prompt)
print("Output:", result)
```

---

## ⚠️ Common Issues & Solutions

### Issue 1: CUDA Out of Memory
**Solution**: Reduce batch size, increase gradient accumulation, or use 4-bit quantization
```python
--batch_size 1 --gradient_accumulation_steps 32 --load_in_4bit
```

### Issue 2: Slow Training
**Solution**: Enable AMP and increase batch size if memory allows
```python
--use_amp --batch_size 2
```

### Issue 3: Poor Convergence
**Solution**: 
- Increase learning rate for adapter-only training
- Add more training data
- Adjust loss weights
```python
--learning_rate 1e-3 --rule_loss_weight 1.0 --equiv_loss_weight 0.5
```

### Issue 4: Model Loading Errors
**Solution**: Ensure you have accepted the model license on HuggingFace
```python
# Login to HuggingFace
from huggingface_hub import notebook_login
notebook_login()
```

---

## 🎓 Recommended Configurations by GPU

| GPU Type | Batch Size | Grad Accum | Quantization | Expected Time (20k samples) |
|----------|------------|------------|--------------|----------------------------|
| T4 (Colab Free) | 1 | 16 | 4-bit | 3-4 hours |
| T4 (Colab Pro) | 2 | 8 | 8-bit | 2-3 hours |
| P100 (Kaggle) | 4 | 4 | 8-bit | 1.5-2 hours |
| A100 (Colab Pro+) | 8 | 2 | fp16 | 1 hour |

---

## 📚 Model Alternatives

You can swap the base model by changing `--model_name`:

```python
# Smaller models (faster, less memory)
--model_name "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
--model_name "microsoft/phi-2"

# Medium models  
--model_name "mistralai/Mistral-7B-Instruct-v0.2"
--model_name "meta-llama/Llama-2-7b-hf"

# Larger models (Colab Pro+ only)
--model_name "mistralai/Mixtral-8x7B-v0.1"
```

---

## 🎯 Next Steps

1. **Experiment with hyperparameters**: Try different loss weights and adapter dimensions
2. **Scale up data**: Generate 50k-100k examples for better performance
3. **Add more rules**: Extend `sympy_synth.py` with integration, trigonometry, etc.
4. **Fine-tune on real data**: Use math competition problems or textbook exercises
5. **Deploy**: Export the adapter and create an inference API

---

## 📞 Support

If you encounter issues:
1. Check GPU availability: `!nvidia-smi`
2. Verify installations: `!pip list | grep -E "torch|transformers"`
3. Review error logs carefully
4. Try with smaller model first (TinyLlama)

---

**Happy Training! 🚀**
