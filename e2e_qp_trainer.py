"""
E2E-QP: End-to-End Training of Quantization Parameters
Phase 2 of EfficientQAT for SmolVLM
"""

import torch
import torch.nn as nn
from torch.optim import Adam
from typing import Optional
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class E2EQPTrainer:
    """
    Implements End-to-End Quantization Parameters (E2E-QP) training phase.
    
    This is Phase 2 of EfficientQAT. After Block-AP, we freeze the quantized weights
    and train only the step sizes (s) end-to-end on the target dataset.
    """
    def __init__(
        self,
        model,
        n_bits: int = 2,
        train_step_size: bool = True,
        train_zero_point: bool = False,
        n_samples: int = 4096,
        batch_size: int = 32,
        epochs: int = 1,
        lr: float = 2e-5,
        device: str = 'cuda',
        task_type: str = 'vqa'  # 'vqa' or 'captioning'
    ):
        self.model = model
        self.n_bits = n_bits
        self.train_step_size = train_step_size
        self.train_zero_point = train_zero_point
        self.n_samples = n_samples
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.device = device
        self.task_type = task_type
        
    def freeze_weights_for_e2e_qp(self):
        """
        Freeze all quantized weights and prepare for E2E-QP training.
        Only step sizes (and optionally zero points) will be trainable.
        """
        logger.info("Freezing quantized weights for E2E-QP...")
        
        from quantization_primitives import QuantizedLinear
        
        total_quant_layers = 0
        total_params_trainable = 0
        
        for name, module in self.model.named_modules():
            if isinstance(module, QuantizedLinear):
                # Freeze and convert weights to quantized integers
                module.freeze_weights()
                total_quant_layers += 1
                
                # Set trainable parameters
                if self.train_step_size:
                    module.step_size.requires_grad = True
                    total_params_trainable += module.step_size.numel()
                else:
                    module.step_size.requires_grad = False
                
                if self.train_zero_point:
                    module.zero_point.requires_grad = True
                    total_params_trainable += module.zero_point.numel()
                else:
                    module.zero_point.requires_grad = False
        
        # Freeze all other parameters
        for name, param in self.model.named_parameters():
            if 'step_size' not in name and 'zero_point' not in name:
                param.requires_grad = False
        
        logger.info(f"Frozen {total_quant_layers} quantized layers")
        logger.info(f"Trainable parameters: {total_params_trainable:,}")
        
        # Calculate memory savings
        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Total params: {total_params:,}, Trainable: {total_params_trainable:,} "
                   f"({100*total_params_trainable/total_params:.2f}%)")
    
    def get_trainable_parameters(self):
        """Get all trainable quantization parameters"""
        trainable_params = []
        
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if 'step_size' in name or 'zero_point' in name:
                    trainable_params.append(param)
        
        return trainable_params
    
    def compute_loss(self, batch, outputs):
        """
        Compute task-specific loss.
        
        Args:
            batch: Input batch with images and text
            outputs: Model outputs
            
        Returns:
            Loss value
        """
        if self.task_type == 'vqa':
            # For VQA: Cross-entropy loss on answer tokens
            labels = batch['labels'].to(self.device)
            
            # Shift labels for language modeling
            shift_logits = outputs.logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            # Compute cross-entropy loss
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
            
        elif self.task_type == 'captioning':
            # Similar to VQA but might have different label structure
            loss = outputs.loss
            
        else:
            # Default: use model's built-in loss
            loss = outputs.loss
        
        return loss
    
    def train(self, train_loader, val_loader: Optional = None):
        """
        Main training loop for E2E-QP.
        
        Args:
            train_loader: DataLoader with training samples
            val_loader: Optional validation loader
        """
        logger.info("Starting E2E-QP training...")
        logger.info(f"Settings: n_bits={self.n_bits}, lr={self.lr}")
        logger.info(f"  train_step_size={self.train_step_size}, "
                   f"train_zero_point={self.train_zero_point}")
        
        # Prepare model for E2E-QP
        self.freeze_weights_for_e2e_qp()
        self.model.to(self.device)
        
        # Setup optimizer (only for quantization parameters)
        trainable_params = self.get_trainable_parameters()
        optimizer = Adam(trainable_params, lr=self.lr)
        
        logger.info(f"Optimizer setup with {len(trainable_params)} parameter groups")
        
        # Training loop
        self.model.train()
        global_step = 0
        
        for epoch in range(self.epochs):
            logger.info(f"\nEpoch {epoch + 1}/{self.epochs}")
            
            epoch_loss = 0.0
            num_batches = 0
            
            progress_bar = tqdm(train_loader, desc=f"Training E2E-QP")
            
            for batch_idx, batch in enumerate(progress_bar):
                # Move batch to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward pass
                optimizer.zero_grad()
                outputs = self.model(**batch)
                
                # Compute loss
                loss = self.compute_loss(batch, outputs)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping (important for stability)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                
                optimizer.step()
                
                # Update statistics
                epoch_loss += loss.item()
                num_batches += 1
                global_step += 1
                
                # Update progress bar
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'avg_loss': f'{epoch_loss/num_batches:.4f}'
                })
                
                # Limit to n_samples
                if batch_idx * self.batch_size >= self.n_samples:
                    break
            
            avg_epoch_loss = epoch_loss / num_batches
            logger.info(f"Epoch {epoch + 1} completed. Avg Loss: {avg_epoch_loss:.4f}")
            
            # Validation (optional)
            if val_loader is not None:
                val_loss = self.evaluate(val_loader)
                logger.info(f"Validation Loss: {val_loss:.4f}")
        
        logger.info("\nE2E-QP training completed!")
        
        return {
            'final_loss': avg_epoch_loss,
            'global_steps': global_step
        }
    
    def evaluate(self, val_loader):
        """
        Evaluate on validation set.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                outputs = self.model(**batch)
                loss = self.compute_loss(batch, outputs)
                
                total_loss += loss.item()
                num_batches += 1
        
        self.model.train()
        return total_loss / num_batches


# Example usage
if __name__ == "__main__":
    print("E2E-QP Trainer - Example Usage:")
    print("  # After Block-AP training")
    print("  trainer = E2EQPTrainer(quantized_model, n_bits=2, lr=2e-5)")
    print("  results = trainer.train(train_loader)")
    print("  ")
    print("  # Save quantized model")
    print("  torch.save(model.state_dict(), 'smolvlm_2bit_efficientqat.pt')")
