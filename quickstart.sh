#!/bin/bash

# Quick Start Script for EfficientQAT on SmolVLM
# This script provides easy commands for common use cases

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}EfficientQAT Quick Start Menu${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "Select an option:"
echo "1. Setup environment"
echo "2. Download AOKVQA dataset"
echo "3. Train 2-bit quantized model (full pipeline)"
echo "4. Train 3-bit quantized model"
echo "5. Train 4-bit quantized model"
echo "6. Evaluate quantized model"
echo "7. Quick test (100 samples)"
echo "8. Resume training from Block-AP checkpoint"
echo "9. Exit"
echo ""

read -p "Enter option (1-9): " option

case $option in
    1)
        echo -e "${YELLOW}Setting up environment...${NC}"
        
        # Check if conda is available
        if ! command -v conda &> /dev/null; then
            echo -e "${RED}Conda not found. Please install Miniconda/Anaconda first.${NC}"
            exit 1
        fi
        
        # Create environment
        conda create -n efficientqat python=3.10 -y
        
        # Activate (source needed for script)
        eval "$(conda shell.bash hook)"
        conda activate efficientqat
        
        # Install packages
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
        pip install transformers>=4.37.0 accelerate datasets Pillow tqdm
        pip install bert-score nltk rouge-score sentence-transformers
        
        python -c "import nltk; nltk.download('punkt')"
        
        echo -e "${GREEN}Environment setup complete!${NC}"
        echo -e "${YELLOW}Activate with: conda activate efficientqat${NC}"
        ;;
    
    2)
        echo -e "${YELLOW}Downloading AOKVQA dataset...${NC}"
        
        # Create directories
        mkdir -p datasets/aokvqa
        mkdir -p datasets/coco
        
        # Download AOKVQA annotations
        cd datasets/aokvqa
        wget -q --show-progress https://prior-datasets.s3.us-east-2.amazonaws.com/aokvqa/aokvqa_v1p0_train.json
        wget -q --show-progress https://prior-datasets.s3.us-east-2.amazonaws.com/aokvqa/aokvqa_v1p0_val.json
        cd ../..
        
        # Download COCO images
        echo -e "${YELLOW}Downloading COCO train2017 (18GB, may take a while)...${NC}"
        cd datasets/coco
        wget -q --show-progress http://images.cocodataset.org/zips/train2017.zip
        unzip -q train2017.zip
        rm train2017.zip
        
        echo -e "${YELLOW}Downloading COCO val2017 (1GB)...${NC}"
        wget -q --show-progress http://images.cocodataset.org/zips/val2017.zip
        unzip -q val2017.zip
        rm val2017.zip
        cd ../..
        
        echo -e "${GREEN}Dataset download complete!${NC}"
        ;;
    
    3)
        echo -e "${YELLOW}Training 2-bit quantized SmolVLM...${NC}"
        
        python train_efficientqat.py \
            --model_name HuggingFaceTB/SmolVLM-Instruct \
            --output_dir ./outputs \
            --n_bits 2 \
            --group_size 64 \
            --train_json datasets/aokvqa/aokvqa_v1p0_train.json \
            --train_image_dir datasets/coco/train2017 \
            --val_json datasets/aokvqa/aokvqa_v1p0_val.json \
            --val_image_dir datasets/coco/val2017 \
            --block_ap_samples 4096 \
            --block_ap_batch_size 2 \
            --block_ap_epochs 2 \
            --block_ap_lr_weights 2e-5 \
            --block_ap_lr_quant 1e-4 \
            --e2e_samples 4096 \
            --e2e_batch_size 16 \
            --e2e_epochs 1 \
            --e2e_lr 2e-5 \
            --device cuda:0
        
        echo -e "${GREEN}Training complete!${NC}"
        ;;
    
    4)
        echo -e "${YELLOW}Training 3-bit quantized SmolVLM...${NC}"
        
        python train_efficientqat.py \
            --model_name HuggingFaceTB/SmolVLM-Instruct \
            --output_dir ./outputs \
            --n_bits 3 \
            --group_size 64 \
            --train_json datasets/aokvqa/aokvqa_v1p0_train.json \
            --train_image_dir datasets/coco/train2017 \
            --val_json datasets/aokvqa/aokvqa_v1p0_val.json \
            --val_image_dir datasets/coco/val2017 \
            --block_ap_samples 4096 \
            --block_ap_batch_size 2 \
            --block_ap_epochs 2 \
            --block_ap_lr_weights 1e-5 \
            --block_ap_lr_quant 1e-4 \
            --e2e_samples 4096 \
            --e2e_batch_size 16 \
            --e2e_epochs 1 \
            --e2e_lr 1e-5 \
            --device cuda:0
        
        echo -e "${GREEN}Training complete!${NC}"
        ;;
    
    5)
        echo -e "${YELLOW}Training 4-bit quantized SmolVLM...${NC}"
        
        python train_efficientqat.py \
            --model_name HuggingFaceTB/SmolVLM-Instruct \
            --output_dir ./outputs \
            --n_bits 4 \
            --group_size 64 \
            --train_json datasets/aokvqa/aokvqa_v1p0_train.json \
            --train_image_dir datasets/coco/train2017 \
            --val_json datasets/aokvqa/aokvqa_v1p0_val.json \
            --val_image_dir datasets/coco/val2017 \
            --block_ap_samples 4096 \
            --block_ap_batch_size 2 \
            --block_ap_epochs 2 \
            --block_ap_lr_weights 1e-5 \
            --block_ap_lr_quant 1e-4 \
            --e2e_samples 4096 \
            --e2e_batch_size 16 \
            --e2e_epochs 1 \
            --e2e_lr 1e-5 \
            --device cuda:0
        
        echo -e "${GREEN}Training complete!${NC}"
        ;;
    
    6)
        echo -e "${YELLOW}Evaluating quantized model...${NC}"
        
        # Find latest run directory
        LATEST_RUN=$(ls -td outputs/run_* | head -1)
        
        if [ -z "$LATEST_RUN" ]; then
            echo -e "${RED}No trained model found in outputs/run_*${NC}"
            exit 1
        fi
        
        echo -e "${GREEN}Using model from: $LATEST_RUN${NC}"
        
        python evaluate_quantized.py \
            --model_path $LATEST_RUN/final_quantized_model \
            --test_json datasets/aokvqa/aokvqa_v1p0_val.json \
            --test_image_dir datasets/coco/val2017 \
            --output_file evaluation_results.json \
            --batch_size 8 \
            --max_new_tokens 20 \
            --device cuda:0
        
        echo -e "${GREEN}Evaluation complete! Results saved to evaluation_results.json${NC}"
        ;;
    
    7)
        echo -e "${YELLOW}Quick test on 100 samples...${NC}"
        
        LATEST_RUN=$(ls -td outputs/run_* | head -1)
        
        if [ -z "$LATEST_RUN" ]; then
            echo -e "${RED}No trained model found in outputs/run_*${NC}"
            exit 1
        fi
        
        python evaluate_quantized.py \
            --model_path $LATEST_RUN/final_quantized_model \
            --test_json datasets/aokvqa/aokvqa_v1p0_val.json \
            --test_image_dir datasets/coco/val2017 \
            --n_samples 100 \
            --output_file quick_test.json \
            --device cuda:0
        
        echo -e "${GREEN}Quick test complete!${NC}"
        ;;
    
    8)
        echo -e "${YELLOW}Resuming from Block-AP checkpoint...${NC}"
        
        # Find latest checkpoint
        LATEST_CHECKPOINT=$(ls -t outputs/run_*/block_ap_checkpoint.pt | head -1)
        
        if [ -z "$LATEST_CHECKPOINT" ]; then
            echo -e "${RED}No Block-AP checkpoint found${NC}"
            exit 1
        fi
        
        echo -e "${GREEN}Using checkpoint: $LATEST_CHECKPOINT${NC}"
        
        python train_efficientqat.py \
            --model_name HuggingFaceTB/SmolVLM-Instruct \
            --output_dir ./outputs \
            --n_bits 2 \
            --skip_block_ap \
            --block_ap_checkpoint $LATEST_CHECKPOINT \
            --train_json datasets/aokvqa/aokvqa_v1p0_train.json \
            --train_image_dir datasets/coco/train2017 \
            --val_json datasets/aokvqa/aokvqa_v1p0_val.json \
            --val_image_dir datasets/coco/val2017 \
            --e2e_samples 4096 \
            --e2e_batch_size 16 \
            --e2e_epochs 1 \
            --e2e_lr 2e-5 \
            --device cuda:0
        
        echo -e "${GREEN}Training complete!${NC}"
        ;;
    
    9)
        echo -e "${GREEN}Exiting...${NC}"
        exit 0
        ;;
    
    *)
        echo -e "${RED}Invalid option${NC}"
        exit 1
        ;;
esac

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Operation completed successfully!${NC}"
echo -e "${GREEN}========================================${NC}"
