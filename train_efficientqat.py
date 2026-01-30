"""
Main Training Script for EfficientQAT on SmolVLM
Orchestrates both Block-AP and E2E-QP training phases
"""

import os
import json
import torch
import argparse
from datetime import datetime
from torch.utils.data import DataLoader
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

# Import our custom modules
from block_ap_trainer import BlockAPTrainer
from e2e_qp_trainer import E2EQPTrainer
from data_utils import (
    create_calibration_dataset,
    create_finetuning_dataset,
    collate_fn
)

import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='EfficientQAT Training for SmolVLM')
    
    # Model arguments
    parser.add_argument('--model_name', type=str, 
                       default='HuggingFaceTB/SmolVLM-Instruct',
                       help='Pretrained model name or path')
    parser.add_argument('--output_dir', type=str, 
                       default='./efficientqat_outputs',
                       help='Output directory for checkpoints')
    
    # Quantization arguments
    parser.add_argument('--n_bits', type=int, default=2,
                       choices=[2, 3, 4],
                       help='Number of quantization bits')
    parser.add_argument('--group_size', type=int, default=64,
                       help='Group size for quantization')
    
    # Block-AP arguments
    parser.add_argument('--block_ap_samples', type=int, default=4096,
                       help='Number of calibration samples for Block-AP')
    parser.add_argument('--block_ap_batch_size', type=int, default=2,
                       help='Batch size for Block-AP')
    parser.add_argument('--block_ap_epochs', type=int, default=2,
                       help='Number of epochs for Block-AP')
    parser.add_argument('--block_ap_lr_weights', type=float, default=2e-5,
                       help='Learning rate for weights in Block-AP')
    parser.add_argument('--block_ap_lr_quant', type=float, default=1e-4,
                       help='Learning rate for quant params in Block-AP')
    
    # E2E-QP arguments
    parser.add_argument('--e2e_samples', type=int, default=4096,
                       help='Number of training samples for E2E-QP')
    parser.add_argument('--e2e_batch_size', type=int, default=16,
                       help='Batch size for E2E-QP')
    parser.add_argument('--e2e_epochs', type=int, default=1,
                       help='Number of epochs for E2E-QP')
    parser.add_argument('--e2e_lr', type=float, default=2e-5,
                       help='Learning rate for E2E-QP')
    
    # Data arguments
    parser.add_argument('--dataset', type=str, default='aokvqa',
                       choices=['aokvqa', 'vqav2'],
                       help='Dataset to use')
    parser.add_argument('--train_json', type=str, required=True,
                       help='Path to training JSON file')
    parser.add_argument('--train_image_dir', type=str, required=True,
                       help='Path to training images directory')
    parser.add_argument('--val_json', type=str, default=None,
                       help='Path to validation JSON file')
    parser.add_argument('--val_image_dir', type=str, default=None,
                       help='Path to validation images directory')
    
    # Training control
    parser.add_argument('--skip_block_ap', action='store_true',
                       help='Skip Block-AP and load from checkpoint')
    parser.add_argument('--block_ap_checkpoint', type=str, default=None,
                       help='Path to Block-AP checkpoint to load')
    parser.add_argument('--skip_e2e_qp', action='store_true',
                       help='Skip E2E-QP training')
    
    # Hardware
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='Device to use for training')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(args.output_dir, f'run_{timestamp}')
    os.makedirs(run_dir, exist_ok=True)
    
    # Save config
    with open(os.path.join(run_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    logger.info("="*80)
    logger.info("EfficientQAT Training for SmolVLM")
    logger.info("="*80)
    logger.info(f"Output directory: {run_dir}")
    logger.info(f"Quantization: {args.n_bits}-bit, group_size={args.group_size}")
    logger.info("="*80)
    
    # ========================================================================
    # STEP 1: Load Model and Processor
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 1: Loading Model and Processor")
    logger.info("="*80)
    
    processor = AutoProcessor.from_pretrained(args.model_name)
    
    logger.info(f"Loading model from {args.model_name}")
    model = Idefics3ForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16,
        device_map='cpu'  # Load to CPU first
    )
    logger.info(f"Model loaded successfully")
    logger.info(f"Model size: {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # ========================================================================
    # STEP 2: Block-AP Training (Phase 1)
    # ========================================================================
    if not args.skip_block_ap:
        logger.info("\n" + "="*80)
        logger.info("STEP 2: Block-AP Training (Phase 1)")
        logger.info("="*80)
        
        # Create calibration dataset
        logger.info("Creating calibration dataset...")
        data_config = {
            'train_json': args.train_json,
            'train_image_dir': args.train_image_dir,
        }
        
        calib_dataset = create_calibration_dataset(
            processor=processor,
            n_samples=args.block_ap_samples,
            dataset_name=args.dataset,
            data_config=data_config
        )
        
        calib_loader = DataLoader(
            calib_dataset,
            batch_size=args.block_ap_batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=True
        )
        
        logger.info(f"Calibration dataset: {len(calib_dataset)} samples")
        
        # Initialize Block-AP trainer
        block_ap_trainer = BlockAPTrainer(
            model=model,
            n_bits=args.n_bits,
            group_size=args.group_size,
            n_calibration_samples=args.block_ap_samples,
            batch_size=args.block_ap_batch_size,
            epochs=args.block_ap_epochs,
            lr_weights=args.block_ap_lr_weights,
            lr_quant_params=args.block_ap_lr_quant,
            device=args.device
        )
        
        # Train with Block-AP
        logger.info("Starting Block-AP training...")
        checkpoint = block_ap_trainer.train(calib_loader)
        
        # Save Block-AP checkpoint
        block_ap_path = os.path.join(run_dir, 'block_ap_checkpoint.pt')
        torch.save(checkpoint, block_ap_path)
        logger.info(f"Block-AP checkpoint saved to {block_ap_path}")
        
    else:
        logger.info("\n" + "="*80)
        logger.info("STEP 2: Skipping Block-AP (loading from checkpoint)")
        logger.info("="*80)
        
        if args.block_ap_checkpoint is None:
            raise ValueError("Must provide --block_ap_checkpoint when using --skip_block_ap")
        
        logger.info(f"Loading Block-AP checkpoint from {args.block_ap_checkpoint}")
        checkpoint = torch.load(args.block_ap_checkpoint, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info("Block-AP checkpoint loaded successfully")
    
    # ========================================================================
    # STEP 3: E2E-QP Training (Phase 2)
    # ========================================================================
    if not args.skip_e2e_qp:
        logger.info("\n" + "="*80)
        logger.info("STEP 3: E2E-QP Training (Phase 2)")
        logger.info("="*80)
        
        # Create training dataset
        logger.info("Creating training dataset...")
        
        train_config = {
            'json_path': args.train_json,
            'image_dir': args.train_image_dir,
        }
        
        val_config = None
        if args.val_json is not None and args.val_image_dir is not None:
            val_config = {
                'json_path': args.val_json,
                'image_dir': args.val_image_dir,
            }
        
        train_dataset, val_dataset = create_finetuning_dataset(
            processor=processor,
            train_config=train_config,
            val_config=val_config,
            n_train_samples=args.e2e_samples,
            n_val_samples=512
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.e2e_batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=True
        )
        
        val_loader = None
        if val_dataset is not None:
            val_loader = DataLoader(
                val_dataset,
                batch_size=args.e2e_batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                collate_fn=collate_fn
            )
        
        logger.info(f"Training dataset: {len(train_dataset)} samples")
        if val_dataset:
            logger.info(f"Validation dataset: {len(val_dataset)} samples")
        
        # Initialize E2E-QP trainer
        e2e_trainer = E2EQPTrainer(
            model=model,
            n_bits=args.n_bits,
            train_step_size=True,
            train_zero_point=False,  # Typically freeze zero point
            n_samples=args.e2e_samples,
            batch_size=args.e2e_batch_size,
            epochs=args.e2e_epochs,
            lr=args.e2e_lr,
            device=args.device,
            task_type='vqa'
        )
        
        # Train with E2E-QP
        logger.info("Starting E2E-QP training...")
        results = e2e_trainer.train(train_loader, val_loader)
        
        logger.info(f"E2E-QP Results: {results}")
        
    else:
        logger.info("\n" + "="*80)
        logger.info("STEP 3: Skipping E2E-QP")
        logger.info("="*80)
    
    # ========================================================================
    # STEP 4: Save Final Model
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 4: Saving Final Quantized Model")
    logger.info("="*80)
    
    final_model_path = os.path.join(run_dir, 'final_quantized_model')
    os.makedirs(final_model_path, exist_ok=True)
    
    # Save model
    model.save_pretrained(final_model_path)
    processor.save_pretrained(final_model_path)
    
    logger.info(f"Final model saved to {final_model_path}")
    
    # Save metadata
    metadata = {
        'n_bits': args.n_bits,
        'group_size': args.group_size,
        'original_model': args.model_name,
        'timestamp': timestamp,
    }
    
    with open(os.path.join(final_model_path, 'quantization_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # ========================================================================
    # Training Complete
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("EfficientQAT Training Complete!")
    logger.info("="*80)
    logger.info(f"Output directory: {run_dir}")
    logger.info(f"Final model: {final_model_path}")
    logger.info("="*80)


if __name__ == "__main__":
    main()
