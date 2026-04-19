"""
Feed-Forward Networks

Position-wise feed-forward network applied after attention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network
    
    Two linear transforms with an activation function:
    FFN(x) = GELU(x @ W1 + b1) @ W2 + b2
    
    The "position-wise" means each token is transformed independently -
    the same transformation is applied to every position.
    
    Why GELU (Gaussian Error Linear Unit)?
    - Smooth, non-monotonic activation
    - Better than ReLU for transformers
    - Used in BERT, GPT, and most modern LLMs
    """
    
    def __init__(self, embed_dim: int, expansion_factor: int = 4):
        super().__init__()
        
        hidden_dim = embed_dim * expansion_factor
        
        # First linear transform (expand)
        self.linear1 = nn.Linear(embed_dim, hidden_dim)
        
        # Second linear transform (contract)
        self.linear2 = nn.Linear(hidden_dim, embed_dim)
        
        # GELU activation (approximation for efficiency)
        # Using gelu = approximate 'precise' gives better results but is slower
        self.activation = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, embed_dim)
        
        Returns:
            Output tensor of shape (batch, seq_len, embed_dim)
        """
        x = self.linear1(x)
        x = self.activation(x)
        x = self.linear2(x)
        return x
