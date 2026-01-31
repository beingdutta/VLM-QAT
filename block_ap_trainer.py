"""
Block-AP: Block-wise Training of All Parameters
Implementation for SmolVLM
"""

import torch
import torch.nn as nn
from torch.optim import Adam
from typing import List, Dict, Optional
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BlockAPTrainer:
    """
    Implements Block-wise All Parameters (Block-AP) training phase.
    
    This is Phase 1 of EfficientQAT, training each transformer block sequentially
    with reconstruction loss.
    """
    def __init__(
        self,
        model,
        n_bits: int = 2,
        group_size: int = 64,
        n_calibration_samples: int = 4096,
        batch_size: int = 2,
        epochs: int = 2,
        lr_weights: float = 2e-5,
        lr_quant_params: float = 1e-4,
        device: str = 'cuda'
    ):
        self.model = model
        self.n_bits = n_bits
        self.group_size = group_size
        self.n_calibration_samples = n_calibration_samples
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr_weights = lr_weights
        self.lr_quant_params = lr_quant_params
        self.device = device
        
    def extract_blocks(self):
        """
        Extract blocks from SmolVLM for sequential training.
        
        Returns:
            List of (block_name, block_module, block_type) tuples
        """
        blocks = []
        
        # Vision encoder blocks
        for i, layer in enumerate(self.model.model.vision_model.encoder.layers):
            blocks.append((f'vision_encoder.{i}', layer, 'vision'))
        
        # Connector
        blocks.append(('connector', self.model.model.connector, 'connector'))
        
        # Text decoder blocks
        for i, layer in enumerate(self.model.model.text_model.layers):
            blocks.append((f'text_decoder.{i}', layer, 'text'))
        
        logger.info(f"Extracted {len(blocks)} blocks for training")
        logger.info(f"  Vision blocks: {sum(1 for b in blocks if b[2] == 'vision')}")
        logger.info(f"  Connector blocks: {sum(1 for b in blocks if b[2] == 'connector')}")
        logger.info(f"  Text blocks: {sum(1 for b in blocks if b[2] == 'text')}")
        
        return blocks
    
    def get_block_linear_layers(self, block):
        """Extract all Linear layers from a block"""
        linear_layers = []
        for name, module in block.named_modules():
            if isinstance(module, nn.Linear):
                linear_layers.append((name, module))
        return linear_layers
    

    def replace_linear_with_quantized(self, block, block_type: str):
        """Replace nn.Linear layers with QuantizedLinear in a block."""
        from quantization_primitives import QuantizedLinear
        
        for name, module in block.named_children():
            if isinstance(module, nn.Linear):
                # Find compatible group size
                in_features = module.in_features
                compatible_group_size = self.group_size
                
                if in_features % self.group_size != 0:
                    # Try smaller group sizes
                    for gs in [32, 16, 8, 4, 2, 1]:
                        if in_features % gs == 0:
                            compatible_group_size = gs
                            logger.info(
                                f"Using group_size={gs} for {name} "
                                f"(in_features={in_features})"
                            )
                            break
                    
                    if in_features % compatible_group_size != 0:
                        logger.warning(
                            f"Skipping {name}: cannot find compatible group size"
                        )
                        continue

                # Create quantized version
                quant_layer = QuantizedLinear(
                    in_features=module.in_features,
                    out_features=module.out_features,
                    bias=module.bias is not None,
                    n_bits=self.n_bits,
                    group_size=compatible_group_size,  # ← USE COMPATIBLE SIZE!
                    train_mode='block_ap'
                )
                
                # Copy weights and bias
                quant_layer.weight.data.copy_(module.weight.data)
                if module.bias is not None:
                    quant_layer.bias.data.copy_(module.bias.data)
                
                # Initialize quantization parameters
                quant_layer.initialize_quantization_params()
                
                # Replace
                setattr(block, name, quant_layer)
                
            elif len(list(module.children())) > 0:
                # Recursively replace in nested modules
                self.replace_linear_with_quantized(module, block_type)
        

    def compute_reconstruction_loss(
        self, 
        block, 
        inputs: torch.Tensor, 
        targets: torch.Tensor,
        block_type: str
    ) -> torch.Tensor:
        """
        Compute reconstruction loss for a block.
        
        Args:
            block: The quantized block
            inputs: Input activations to the block
            targets: Target outputs (from FP16 block)
            block_type: Type of block
            
        Returns:
            MSE reconstruction loss
        """
        outputs = self._forward_block(block, inputs, block_type)
        loss = nn.MSELoss()(outputs, targets)
        return loss
    
    def _forward_block(self, block, inputs, block_type: str):
        """Forward pass through a block (handles different block types)"""
        if block_type == 'vision':
            # Vision encoder block
            # Expected signature: (hidden_states) -> (hidden_states,)
            return block(inputs)[0] if isinstance(block(inputs), tuple) else block(inputs)
        
        elif block_type == 'connector':
            # Connector block
            return block(inputs)
        
        elif block_type == 'text':
            # Text decoder block
            # Expected signature: (hidden_states, attention_mask, ...) -> (hidden_states,)
            return block(inputs)[0] if isinstance(block(inputs), tuple) else block(inputs)
        
        else:
            raise ValueError(f"Unknown block type: {block_type}")
    
    def collect_block_inputs_outputs(
        self, 
        block_name: str, 
        block, 
        block_type: str,
        calibration_loader
    ) -> tuple:
        """
        Collect input and output activations for a block using FP16 model.
        
        Args:
            block_name: Name of the block
            block: The block module (FP16)
            block_type: Type of block
            calibration_loader: DataLoader with calibration samples
            
        Returns:
            (inputs_list, outputs_list) - collected activations
        """
        inputs_list = []
        outputs_list = []
        
        # Hook to capture inputs/outputs
        def hook_fn(module, input, output):
            inputs_list.append(input[0].detach().cpu())
            if isinstance(output, tuple):
                outputs_list.append(output[0].detach().cpu())
            else:
                outputs_list.append(output.detach().cpu())
        
        handle = block.register_forward_hook(hook_fn)
        
        # Run calibration samples through model
        self.model.eval()
        with torch.no_grad():
            for batch in tqdm(calibration_loader, desc=f"Collecting {block_name} activations"):
                # Forward pass depends on block position
                if block_type == 'vision':
                    # Get pixel values
                    pixel_values = batch['pixel_values']
                    
                    # Handle different shapes
                    if pixel_values.dim() == 5:
                        # (batch, num_images, channels, height, width)
                        b, n, c, h, w = pixel_values.shape
                        pixel_values = pixel_values.view(b * n, c, h, w)
                    elif pixel_values.dim() == 3:
                        # (channels, height, width)
                        pixel_values = pixel_values.unsqueeze(0)
                    elif pixel_values.dim() != 4:
                        logger.warning(f"Unexpected pixel_values shape: {pixel_values.shape}")
                        continue
                    
                    # Move to device
                    pixel_values = pixel_values.to(self.device)
                    
                    # Handle dtype
                    if hasattr(self.model, 'dtype') and pixel_values.dtype != self.model.dtype:
                        pixel_values = pixel_values.to(dtype=self.model.dtype)
                    
                    # Ensure vision model on device
                    self.model.model.vision_model = self.model.model.vision_model.to(self.device)
        
                    # Forward pass
                    _ = self.model.model.vision_model(pixel_values)
                
                elif block_type == 'connector' or block_type == 'text':
                    # Full forward pass
                    _ = self.model(**{k: v.to(self.device) for k, v in batch.items()})
                
                if len(inputs_list) >= self.n_calibration_samples:
                    break
        
        handle.remove()
        
        logger.info(f"Collected {len(inputs_list)} activation samples for {block_name}")
        return inputs_list, outputs_list
    
    def train_single_block(
        self,
        block_name: str,
        block,
        block_type: str,
        inputs_list: List[torch.Tensor],
        outputs_list: List[torch.Tensor]
    ):
        """
        Train a single block with Block-AP.
        
        Args:
            block_name: Name of the block
            block: Quantized block
            block_type: Type of block
            inputs_list: List of input activations
            outputs_list: List of target output activations
        """
        # Setup optimizer
        weight_params = []
        quant_params = []
        
        for name, param in block.named_parameters():
            if 'step_size' in name or 'zero_point' in name:
                quant_params.append(param)
            else:
                weight_params.append(param)
        
        optimizer = Adam([
            {'params': weight_params, 'lr': self.lr_weights},
            {'params': quant_params, 'lr': self.lr_quant_params}
        ])
        
        block.train()
        
        # Training loop
        for epoch in range(self.epochs):
            total_loss = 0.0
            num_batches = 0
            
            # Create batches
            n_samples = len(inputs_list)
            indices = torch.randperm(n_samples)
            
            for i in range(0, n_samples, self.batch_size):
                batch_indices = indices[i:i+self.batch_size]
                
                # Batch inputs and targets
                inputs_batch = torch.stack([inputs_list[idx] for idx in batch_indices]).to(self.device)
                targets_batch = torch.stack([outputs_list[idx] for idx in batch_indices]).to(self.device)
                
                # Forward pass
                optimizer.zero_grad()
                loss = self.compute_reconstruction_loss(
                    block, inputs_batch, targets_batch, block_type
                )
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / num_batches
            logger.info(f"  Epoch {epoch+1}/{self.epochs}, Loss: {avg_loss:.6f}")
        
        logger.info(f"Finished training {block_name}")
    
    def train(self, calibration_loader):
        """
        Main training loop for Block-AP.
        
        Args:
            calibration_loader: DataLoader with calibration samples
        """
        logger.info("Starting Block-AP training...")
        logger.info(f"Settings: n_bits={self.n_bits}, group_size={self.group_size}")
        logger.info(f"  lr_weights={self.lr_weights}, lr_quant_params={self.lr_quant_params}")
        
        # Extract blocks
        blocks = self.extract_blocks()
        
        # Train each block sequentially
        for block_idx, (block_name, block, block_type) in enumerate(blocks):
            logger.info(f"\n[{block_idx+1}/{len(blocks)}] Training block: {block_name}")
            
            # Step 1: Collect input/output activations from FP16 model
            inputs_list, outputs_list = self.collect_block_inputs_outputs(
                block_name, block, block_type, calibration_loader
            )
            
            # Step 2: Replace Linear layers with QuantizedLinear
            self.replace_linear_with_quantized(block, block_type)
            block.to(self.device)
            
            # Step 3: Train the block
            self.train_single_block(
                block_name, block, block_type, inputs_list, outputs_list
            )
            
            # Step 4: Move back to CPU to save GPU memory
            block.cpu()
            torch.cuda.empty_cache()
        
        logger.info("\nBlock-AP training completed!")
        
        # Save checkpoint
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'n_bits': self.n_bits,
            'group_size': self.group_size,
        }
        
        return checkpoint


# Example usage
if __name__ == "__main__":
    from transformers import AutoModel, AutoProcessor
    from torch.utils.data import DataLoader, Dataset
    
    # Dummy calibration dataset
    class DummyVLMDataset(Dataset):
        def __init__(self, n_samples=100):
            self.n_samples = n_samples
        
        def __len__(self):
            return self.n_samples
        
        def __getitem__(self, idx):
            return {
                'pixel_values': torch.randn(3, 224, 224),
                'input_ids': torch.randint(0, 1000, (128,)),
                'attention_mask': torch.ones(128),
            }
    
    # Load SmolVLM (placeholder - replace with actual model loading)
    print("This is example usage. Replace with actual SmolVLM loading:")
    print("  model = AutoModelForVision2Seq.from_pretrained('HuggingFaceTB/SmolVLM-256M')")
    print("  calibration_data = load_redpajama_samples(4096)")
    print("  calibration_loader = DataLoader(calibration_data, batch_size=2)")
    print("  ")
    print("  trainer = BlockAPTrainer(model, n_bits=2, group_size=64)")
    print("  checkpoint = trainer.train(calibration_loader)")
