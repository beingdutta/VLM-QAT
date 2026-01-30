# Quick Reference Guide - EfficientQAT for SmolVLM

## 🚀 Ultra Quick Start (3 Commands)

```bash
# 1. Setup (one-time)
conda create -n efficientqat python=3.10 -y
conda activate efficientqat
pip install -r requirements.txt

# 2. Test installation
python test_installation.py

# 3. Train (using interactive menu)
bash quickstart.sh
```

## 📊 Complete Pipeline (Step by Step)

### Step 1: Environment Setup
```bash
conda create -n efficientqat python=3.10
conda activate efficientqat
pip install -r requirements.txt
python test_installation.py  # Verify installation
```

### Step 2: Data Preparation

**Option A: Use the quick script**
```bash
bash quickstart.sh
# Select option 2 (Download AOKVQA dataset)
```

**Option B: Manual download**
```bash
# AOKVQA annotations
mkdir -p datasets/aokvqa && cd datasets/aokvqa
wget https://prior-datasets.s3.us-east-2.amazonaws.com/aokvqa/aokvqa_v1p0_train.json
wget https://prior-datasets.s3.us-east-2.amazonaws.com/aokvqa/aokvqa_v1p0_val.json
cd ../..

# COCO images
mkdir -p datasets/coco && cd datasets/coco
wget http://images.cocodataset.org/zips/train2017.zip && unzip train2017.zip
wget http://images.cocodataset.org/zips/val2017.zip && unzip val2017.zip
cd ../..
```

### Step 3: Training

**Option A: Using quick script (recommended for beginners)**
```bash
bash quickstart.sh
# Select option 3 for 2-bit, 4 for 3-bit, or 5 for 4-bit
```

**Option B: Direct command (recommended for customization)**
```bash
python train_efficientqat.py \
    --model_name HuggingFaceTB/SmolVLM-Instruct \
    --output_dir ./outputs \
    --n_bits 2 \
    --group_size 64 \
    --train_json datasets/aokvqa/aokvqa_v1p0_train.json \
    --train_image_dir datasets/coco/train2017 \
    --val_json datasets/aokvqa/aokvqa_v1p0_val.json \
    --val_image_dir datasets/coco/val2017 \
    --device cuda:0
```

### Step 4: Evaluation

**Quick test (100 samples)**
```bash
bash quickstart.sh
# Select option 7
```

**Full evaluation**
```bash
python evaluate_quantized.py \
    --model_path outputs/run_TIMESTAMP/final_quantized_model \
    --test_json datasets/aokvqa/aokvqa_v1p0_val.json \
    --test_image_dir datasets/coco/val2017 \
    --output_file results.json
```

## 🎯 Most Common Use Cases

### Use Case 1: First Time Training (2-bit)
```bash
python train_efficientqat.py \
    --model_name HuggingFaceTB/SmolVLM-Instruct \
    --n_bits 2 \
    --train_json datasets/aokvqa/aokvqa_v1p0_train.json \
    --train_image_dir datasets/coco/train2017 \
    --output_dir ./outputs
```

### Use Case 2: Continue Training After Block-AP
```bash
# Find your checkpoint
CHECKPOINT=$(ls -t outputs/run_*/block_ap_checkpoint.pt | head -1)

# Continue with E2E-QP only
python train_efficientqat.py \
    --skip_block_ap \
    --block_ap_checkpoint $CHECKPOINT \
    --train_json datasets/aokvqa/aokvqa_v1p0_train.json \
    --train_image_dir datasets/coco/train2017 \
    --n_bits 2 \
    --output_dir ./outputs
```

### Use Case 3: Low Memory Training
```bash
python train_efficientqat.py \
    --n_bits 2 \
    --block_ap_batch_size 1 \
    --block_ap_samples 2048 \
    --e2e_batch_size 4 \
    --e2e_samples 2048 \
    --train_json datasets/aokvqa/aokvqa_v1p0_train.json \
    --train_image_dir datasets/coco/train2017 \
    --output_dir ./outputs
```

### Use Case 4: Compare Different Bit-widths

**Train all three**
```bash
# 2-bit
python train_efficientqat.py --n_bits 2 --output_dir outputs/2bit \
    --train_json datasets/aokvqa/aokvqa_v1p0_train.json \
    --train_image_dir datasets/coco/train2017

# 3-bit
python train_efficientqat.py --n_bits 3 --output_dir outputs/3bit \
    --train_json datasets/aokvqa/aokvqa_v1p0_train.json \
    --train_image_dir datasets/coco/train2017

# 4-bit
python train_efficientqat.py --n_bits 4 --output_dir outputs/4bit \
    --train_json datasets/aokvqa/aokvqa_v1p0_train.json \
    --train_image_dir datasets/coco/train2017
```

**Evaluate all**
```bash
for bits in 2 3 4; do
    python evaluate_quantized.py \
        --model_path outputs/${bits}bit/run_*/final_quantized_model \
        --test_json datasets/aokvqa/aokvqa_v1p0_val.json \
        --test_image_dir datasets/coco/val2017 \
        --output_file results_${bits}bit.json
done
```

## 📈 Expected Timelines

| Hardware | 2-bit Training | 3-bit Training | 4-bit Training |
|----------|----------------|----------------|----------------|
| A100 80GB | ~5-7 hours | ~5-7 hours | ~5-7 hours |
| A100 40GB | ~6-8 hours | ~6-8 hours | ~6-8 hours |
| RTX 4090 | ~8-10 hours | ~8-10 hours | ~8-10 hours |
| RTX 3090 | ~10-12 hours | ~10-12 hours | ~10-12 hours |

**Note**: Times include both Block-AP and E2E-QP phases

## 💾 Storage Requirements

| Component | Size |
|-----------|------|
| AOKVQA annotations | ~100 MB |
| COCO train2017 | ~18 GB |
| COCO val2017 | ~1 GB |
| SmolVLM-2B (FP16) | ~4 GB |
| SmolVLM-2B (2-bit) | ~600 MB |
| Training outputs | ~5-10 GB |

**Recommended**: 50 GB free disk space

## 🔧 Hyperparameter Cheat Sheet

### Learning Rates by Bit-width

| Bits | Block-AP LR (weights) | Block-AP LR (quant) | E2E-QP LR |
|------|----------------------|---------------------|-----------|
| 2    | 2e-5                 | 1e-4                | 2e-5      |
| 3    | 1e-5                 | 1e-4                | 1e-5      |
| 4    | 1e-5                 | 1e-4                | 1e-5      |

### Batch Sizes by GPU Memory

| GPU Memory | Block-AP Batch | E2E-QP Batch |
|------------|----------------|--------------|
| 24 GB      | 1              | 8            |
| 40 GB      | 2              | 16           |
| 80 GB      | 4              | 32           |

### Calibration Samples

| Purpose | Recommended Samples |
|---------|---------------------|
| Quick test | 512-1024 |
| Standard | 4096 |
| Best quality | 8192+ |

## 🐛 Troubleshooting Quick Fixes

### "CUDA out of memory"
```bash
# Reduce batch sizes
--block_ap_batch_size 1 --e2e_batch_size 4
```

### "Model loading failed"
```bash
# Check transformers version
pip install transformers>=4.37.0 --upgrade
```

### "Import error: quantization_primitives"
```bash
# Make sure you're in the right directory
cd /path/to/efficientqat
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### "Poor accuracy after training"
```bash
# Try more samples and lower learning rate
--block_ap_samples 8192 --block_ap_lr_weights 5e-6
```

## 📝 File Structure After Training

```
outputs/
└── run_20240130_120000/
    ├── config.json                    # Training configuration
    ├── block_ap_checkpoint.pt         # After Block-AP phase
    └── final_quantized_model/         # Final model
        ├── config.json
        ├── model.safetensors
        ├── preprocessor_config.json
        └── quantization_metadata.json
```

## 🎓 Next Steps for Research

1. **Baseline**: Train FP16 model first (use LoRA or full fine-tuning)
2. **2-bit QAT**: Train with EfficientQAT
3. **Compare**: Evaluate both on same benchmarks
4. **Ablations**: Try different group sizes (32, 64, 128)
5. **Analysis**: Study vision vs text quantization impact
6. **Write**: Document findings in paper

## 📚 Key Files to Understand

1. **quantization_primitives.py** - Core quantization math (Equations 1-5)
2. **block_ap_trainer.py** - Phase 1 implementation
3. **e2e_qp_trainer.py** - Phase 2 implementation
4. **train_efficientqat.py** - Main orchestration script

## 🔍 Monitoring Training

Watch GPU usage:
```bash
watch -n 1 nvidia-smi
```

Monitor training progress:
```bash
tail -f outputs/run_*/training.log  # If you redirect stdout
```

Check checkpoint:
```bash
ls -lh outputs/run_*/
```

## 💡 Pro Tips

1. **Save time**: Run Block-AP once, then experiment with E2E-QP hyperparams
2. **Save money**: Use smaller `n_samples` for development (512-1024)
3. **Save GPU**: Clear cache between runs: `torch.cuda.empty_cache()`
4. **Compare fairly**: Use same evaluation protocol as baselines
5. **Document**: Keep a log of all hyperparameters tried

## 🎯 Success Criteria

Good signs your training is working:
- ✅ Block-AP loss decreasing each epoch
- ✅ E2E-QP loss stable or decreasing
- ✅ Validation loss not much higher than training
- ✅ Final accuracy within 5-10% of FP16 baseline

Red flags:
- ❌ Loss increasing
- ❌ NaN or infinity in loss
- ❌ Accuracy near random (25% for 4-choice VQA)
- ❌ All predictions identical

## 📧 Getting Help

If stuck, check:
1. This guide
2. README.md for detailed explanations
3. Code comments
4. Test with smaller dataset first (n_samples=100)

Still stuck? Gather:
- Full error message
- Command you ran
- GPU model and memory
- Python and PyTorch versions

Good luck with your research! 🚀
