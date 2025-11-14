#!/bin/bash
# Complete pipeline script for LTN adapter training
# This script runs the full workflow: data generation → training → evaluation

set -e  # Exit on error

echo "============================================"
echo "LTN Adapter Training Pipeline"
echo "============================================"
echo ""

# Configuration
MODEL_NAME=${MODEL_NAME:-"mistralai/Mistral-7B-v0.1"}
N_TRAIN=${N_TRAIN:-20000}
N_VAL=${N_VAL:-2000}
N_TEST=${N_TEST:-2000}
BATCH_SIZE=${BATCH_SIZE:-2}
GRAD_ACCUM=${GRAD_ACCUM:-8}
EPOCHS=${EPOCHS:-3}
LR=${LR:-5e-4}

echo "Configuration:"
echo "  Model: $MODEL_NAME"
echo "  Training samples: $N_TRAIN"
echo "  Validation samples: $N_VAL"
echo "  Test samples: $N_TEST"
echo "  Batch size: $BATCH_SIZE"
echo "  Gradient accumulation: $GRAD_ACCUM"
echo "  Epochs: $EPOCHS"
echo "  Learning rate: $LR"
echo ""

# Create directories
echo "Creating directories..."
mkdir -p data checkpoints logs
echo "✓ Directories created"
echo ""

# Step 1: Generate datasets
echo "============================================"
echo "Step 1: Generating synthetic datasets"
echo "============================================"

echo "Generating training data..."
python sympy_synth.py \
    --n $N_TRAIN \
    --out data/train.jsonl \
    --seed 42

echo ""
echo "Generating validation data..."
python sympy_synth.py \
    --n $N_VAL \
    --out data/val.jsonl \
    --seed 123

echo ""
echo "Generating test data..."
python sympy_synth.py \
    --n $N_TEST \
    --out data/test.jsonl \
    --seed 456

echo ""
echo "✓ Dataset generation complete"
echo ""

# Step 2: Train model
echo "============================================"
echo "Step 2: Training LTN adapter"
echo "============================================"

python train.py \
    --model_name "$MODEL_NAME" \
    --train_path data/train.jsonl \
    --val_path data/val.jsonl \
    --batch_size $BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --num_epochs $EPOCHS \
    --learning_rate $LR \
    --load_in_4bit \
    --use_amp \
    --adapter_dim 256 \
    --lm_loss_weight 1.0 \
    --rule_loss_weight 0.5 \
    --equiv_loss_weight 0.3 \
    --output_dir checkpoints \
    --logging_steps 50 \
    --save_epochs 1 \
    2>&1 | tee logs/training.log

echo ""
echo "✓ Training complete"
echo ""

# Step 3: Evaluate
echo "============================================"
echo "Step 3: Evaluating trained model"
echo "============================================"

python eval.py \
    --model_name "$MODEL_NAME" \
    --checkpoint_path checkpoints/best_adapter.pt \
    --test_path data/test.jsonl \
    --batch_size 8 \
    --num_qualitative 10 \
    --output_path checkpoints/results.json \
    --load_in_4bit \
    2>&1 | tee logs/evaluation.log

echo ""
echo "✓ Evaluation complete"
echo ""

# Summary
echo "============================================"
echo "Pipeline Complete!"
echo "============================================"
echo ""
echo "Outputs:"
echo "  • Training data: data/train.jsonl"
echo "  • Validation data: data/val.jsonl"
echo "  • Test data: data/test.jsonl"
echo "  • Best checkpoint: checkpoints/best_adapter.pt"
echo "  • Results: checkpoints/results.json"
echo "  • Training log: logs/training.log"
echo "  • Evaluation log: logs/evaluation.log"
echo ""
echo "View results:"
echo "  cat checkpoints/results.json | python -m json.tool"
echo ""
echo "Done! 🎉"
