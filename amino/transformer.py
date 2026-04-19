"""
Transformer Block

The fundamental building block of modern LLMs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import MultiHeadAttention
from .feedforward import FeedForward


class LayerNorm(nn.Module):
    """
    Layer Normalization
    
    Normalizes across the feature dimension (not the batch).
    
    Formula: y = (x - mean) / sqrt(var + eps) * gamma + beta
    
    Where gamma and beta are learnable parameters.
    
    This helps with:
    - Stable training
    - Faster convergence
    - Reduced dependence on initialization
    """
    
    def __init__(self, embed_dim: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(embed_dim))
        self.beta = nn.Parameter(torch.zeros(embed_dim))
        self.eps = eps
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_norm + self.beta


class TransformerBlock(nn.Module):
    """
    Transformer Block
    
    The core building block of GPT and similar models.
    
    Components:
    1. Multi-Head Self-Attention → learns token relationships
    2. Feed-Forward Network → transforms each token independently
    
    Each component has:
    - Pre-normalization (more stable than post-norm)
    - Residual connections (helps gradient flow)
    
    The combination of these two is repeated N times in GPT.
    """
    
    def __init__(self, embed_dim: int, num_heads: int, expansion_factor: int = 4):
        super().__init__()
        
        # Pre-norm architecture (more stable training)
        self.norm1 = LayerNorm(embed_dim)
        self.norm2 = LayerNorm(embed_dim)
        
        # Multi-head self-attention
        self.attention = MultiHeadAttention(embed_dim, num_heads)
        
        # Feed-forward network
        self.feedforward = FeedForward(embed_dim, expansion_factor)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, embed_dim)
            mask: Optional causal mask
        
        Returns:
            Output tensor of shape (batch, seq_len, embed_dim)
        """
        # Pre-norm attention with residual connection
        x = x + self.attention(self.norm1(x), mask)
        
        # Pre-norm feedforward with residual connection
        x = x + self.feedforward(self.norm2(x))
        
        return x
