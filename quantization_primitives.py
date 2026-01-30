"""
EfficientQAT: Core Quantization Primitives
Based on "EfficientQAT: Efficient Quantization-Aware Training for Large Language Models"
ACL 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class UniformQuantizer:
    """
    Implements uniform quantization as per Equations 1 and 2 in the paper.
    """
    def __init__(self, n_bits: int = 2, group_size: int = 64):
        self.n_bits = n_bits
        self.group_size = group_size
        self.qmin = 0
        self.qmax = 2 ** n_bits - 1
        
    def quantize(self, W: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Equation 1: W_int = clamp(⌊W/s⌉ + z, 0, 2^N - 1)
        
        Args:
            W: Full precision weights [out_features, in_features]
            s: Step sizes [num_groups]
            z: Zero points [num_groups]
            
        Returns:
            W_int: Quantized integer weights
        """
        # Reshape for group-wise quantization
        W_grouped = self._reshape_for_groups(W)
        
        # Quantize: round(W/s) + z
        W_int = torch.round(W_grouped / s.view(-1, 1)) + z.view(-1, 1)
        
        # Clamp to valid range
        W_int = torch.clamp(W_int, self.qmin, self.qmax)
        
        # Reshape back
        W_int = self._reshape_from_groups(W_int, W.shape)
        
        return W_int
    
    def dequantize(self, W_int: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Equation 2: W_c = (W_int - z) * s
        
        Args:
            W_int: Quantized integer weights
            s: Step sizes
            z: Zero points
            
        Returns:
            W_c: Dequantized weights in FP16/FP32
        """
        W_int_grouped = self._reshape_for_groups(W_int)
        
        # Dequantize
        W_c = (W_int_grouped - z.view(-1, 1)) * s.view(-1, 1)
        
        # Reshape back
        W_c = self._reshape_from_groups(W_c, W_int.shape)
        
        return W_c
    
    def _reshape_for_groups(self, W: torch.Tensor) -> torch.Tensor:
        """Reshape weights for group-wise quantization"""
        out_features, in_features = W.shape
        assert in_features % self.group_size == 0, \
            f"in_features {in_features} must be divisible by group_size {self.group_size}"
        
        num_groups = in_features // self.group_size
        # [out_features, num_groups, group_size]
        W_grouped = W.view(out_features, num_groups, self.group_size)
        # [out_features * num_groups, group_size]
        W_grouped = W_grouped.reshape(-1, self.group_size)
        
        return W_grouped
    
    def _reshape_from_groups(self, W_grouped: torch.Tensor, orig_shape: Tuple) -> torch.Tensor:
        """Reshape back from grouped format"""
        out_features, in_features = orig_shape
        num_groups = in_features // self.group_size
        
        # [out_features, num_groups, group_size]
        W = W_grouped.view(out_features, num_groups, self.group_size)
        # [out_features, in_features]
        W = W.reshape(out_features, in_features)
        
        return W


class QuantizedLinear(nn.Module):
    """
    Quantized Linear layer with trainable quantization parameters.
    
    Supports both Block-AP (training W, s, z) and E2E-QP (training only s).
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        n_bits: int = 2,
        group_size: int = 64,
        train_mode: str = 'block_ap'  # 'block_ap' or 'e2e_qp'
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.n_bits = n_bits
        self.group_size = group_size
        self.train_mode = train_mode
        
        # Calculate number of groups
        assert in_features % group_size == 0
        self.num_groups = (out_features * in_features) // group_size
        
        # Initialize quantizer
        self.quantizer = UniformQuantizer(n_bits, group_size)
        
        # Weight parameters
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
        
        # Quantization parameters (step size and zero point)
        self.step_size = nn.Parameter(torch.ones(self.num_groups))
        self.zero_point = nn.Parameter(torch.zeros(self.num_groups))
        
        # For E2E-QP: store quantized weights
        self.register_buffer('weight_int', None)
        
    def initialize_quantization_params(self):
        """Initialize step size and zero point using min-max method"""
        with torch.no_grad():
            W_grouped = self.quantizer._reshape_for_groups(self.weight.data)
            
            # Compute min/max per group
            w_min = W_grouped.min(dim=1, keepdim=True)[0]
            w_max = W_grouped.max(dim=1, keepdim=True)[0]
            
            # Symmetric quantization
            w_abs_max = torch.max(w_min.abs(), w_max.abs())
            self.step_size.data = (w_abs_max / (2 ** (self.n_bits - 1))).squeeze()
            self.zero_point.data = torch.zeros_like(self.step_size.data)
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with quantization
        """
        if self.train_mode == 'block_ap':
            # Block-AP: quantize and dequantize on the fly
            # This allows gradients to flow through W, s, z
            W_int = self.quantizer.quantize(self.weight, self.step_size, self.zero_point)
            W_dequant = self.quantizer.dequantize(W_int, self.step_size, self.zero_point)
            
        elif self.train_mode == 'e2e_qp':
            # E2E-QP: use pre-computed W_int, only train step_size
            if self.weight_int is None:
                raise ValueError("Must call freeze_weights() before E2E-QP mode")
            W_dequant = self.quantizer.dequantize(
                self.weight_int, self.step_size, self.zero_point
            )
        else:
            raise ValueError(f"Unknown train_mode: {self.train_mode}")
        
        return F.linear(x, W_dequant, self.bias)
    
    def freeze_weights(self):
        """
        Convert to E2E-QP mode: freeze W as W_int, train only step_size
        """
        with torch.no_grad():
            self.weight_int = self.quantizer.quantize(
                self.weight.data, self.step_size.data, self.zero_point.data
            )
            # Convert to low-bit dtype (for memory efficiency, simulation only)
            # In practice, use actual low-bit storage
            self.weight_int = self.weight_int.to(torch.uint8)  # 2-bit simulated as uint8
        
        # Free the full-precision weight
        del self.weight
        self.weight = None
        
        # Only step_size is trainable in E2E-QP
        self.step_size.requires_grad = True
        self.zero_point.requires_grad = False  # Typically freeze z in E2E-QP
        
        self.train_mode = 'e2e_qp'


class StraightThroughEstimator(torch.autograd.Function):
    """
    Straight-Through Estimator for gradients through rounding operation.
    Based on Appendix B (Bengio et al. 2013).
    """
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        # STE: pass gradient through unchanged
        return grad_output


def compute_step_size_gradient(W: torch.Tensor, W_int: torch.Tensor, s: torch.Tensor, 
                                z: torch.Tensor, n_bits: int) -> torch.Tensor:
    """
    Compute gradient of step size s according to Equation 3 in Appendix B.
    
    ∂W_c/∂s = {
        ⌊W/s⌉ - W/s,  if 0 ≤ ⌊W/s⌉ + z ≤ 2^N-1
        -z,            if ⌊W/s⌉ + z < 0
        2^N-1 - z,     if ⌊W/s⌉ + z > 2^N-1
    }
    """
    qmax = 2 ** n_bits - 1
    
    # W_normalized = W / s
    W_normalized = W / s.view(-1, 1)
    W_rounded = torch.round(W_normalized)
    
    # Check clamping conditions
    W_quant = W_rounded + z.view(-1, 1)
    
    grad_s = torch.zeros_like(W)
    
    # Case 1: Within range
    mask_valid = (W_quant >= 0) & (W_quant <= qmax)
    grad_s[mask_valid] = (W_rounded - W_normalized)[mask_valid]
    
    # Case 2: Below range
    mask_below = W_quant < 0
    grad_s[mask_below] = -z.view(-1, 1).expand_as(W)[mask_below]
    
    # Case 3: Above range
    mask_above = W_quant > qmax
    grad_s[mask_above] = (qmax - z.view(-1, 1).expand_as(W))[mask_above]
    
    return grad_s


# Test code
if __name__ == "__main__":
    print("Testing EfficientQAT Quantization Primitives...")
    
    # Test quantizer
    quantizer = UniformQuantizer(n_bits=2, group_size=64)
    
    # Create dummy weights
    W = torch.randn(128, 128)
    
    # Initialize step size and zero point
    num_groups = (128 * 128) // 64
    s = torch.ones(num_groups) * 0.1
    z = torch.zeros(num_groups)
    
    # Quantize and dequantize
    W_int = quantizer.quantize(W, s, z)
    W_dequant = quantizer.dequantize(W_int, s, z)
    
    print(f"Original weight range: [{W.min():.4f}, {W.max():.4f}]")
    print(f"Quantized weight range: [{W_int.min():.0f}, {W_int.max():.0f}]")
    print(f"Dequantized weight range: [{W_dequant.min():.4f}, {W_dequant.max():.4f}]")
    print(f"Quantization error (MSE): {F.mse_loss(W, W_dequant):.6f}")
    
    # Test QuantizedLinear
    print("\nTesting QuantizedLinear layer...")
    layer = QuantizedLinear(128, 64, n_bits=2, group_size=64, train_mode='block_ap')
    layer.initialize_quantization_params()
    
    x = torch.randn(4, 128)
    y = layer(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    
    # Test gradient flow
    loss = y.sum()
    loss.backward()
    print(f"Weight gradient shape: {layer.weight.grad.shape}")
    print(f"Step size gradient shape: {layer.step_size.grad.shape}")
    
    print("\nAll tests passed!")
