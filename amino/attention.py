"""
Self-Attention Mechanisms

The core of transformers - allows each token to attend to all other tokens.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    """
    Scaled Dot-Product Attention
    
    The fundamental operation:
    1. Project input to Query (Q), Key (K), Value (V)
    2. Compute attention scores: Q @ K^T / sqrt(d_k)
    3. Apply softmax to get attention weights
    4. Weighted sum of values
    
    The "scaled" part prevents vanishing gradients when d_k is large.
    """
    
    def __init__(self, embed_dim: int, head_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.head_dim = head_dim
        
        # Q, K, V projections
        self.W_q = nn.Linear(embed_dim, head_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, head_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, head_dim, bias=False)
        
        # Output projection
        self.W_o = nn.Linear(head_dim, embed_dim, bias=False)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, embed_dim)
            mask: Optional causal mask of shape (seq_len, seq_len)
        
        Returns:
            Output tensor of shape (batch, seq_len, embed_dim)
        """
        batch, seq_len, _ = x.shape
        
        # Project to Q, K, V
        Q = self.W_q(x)  # (batch, seq_len, head_dim)
        K = self.W_k(x)
        V = self.W_v(x)
        
        # Compute attention scores: Q @ K^T / sqrt(d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply causal mask (prevent attending to future)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax to get attention weights
        attn_weights = F.softmax(scores, dim=-1)
        
        # Weighted sum of values
        attn_output = torch.matmul(attn_weights, V)
        
        # Output projection
        return self.W_o(attn_output)


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention
    
    Instead of doing one attention, we do it multiple times in parallel.
    Each "head" can learn different aspects of the relationships:
    - Some heads might learn syntax/grammar
    - Others might learn semantic meaning
    - Others might track coreferences ("he", "she", "it")
    
    The outputs of all heads are concatenated and projected.
    """
    
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        # Single linear projection for all heads at once
        # More efficient than separate projections per head
        self.W_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_o = nn.Linear(embed_dim, embed_dim, bias=False)
        
        self.scale = math.sqrt(self.head_dim)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, embed_dim)
            mask: Optional causal mask
        
        Returns:
            Output tensor of shape (batch, seq_len, embed_dim)
        """
        batch, seq_len, _ = x.shape
        
        # Project to Q, K, V: (batch, seq_len, embed_dim)
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        
        # Reshape for multi-head: (batch, num_heads, seq_len, head_dim)
        Q = Q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores: (batch, num_heads, seq_len, seq_len)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Attention weights
        attn_weights = F.softmax(scores, dim=-1)
        
        # Weighted sum: (batch, num_heads, seq_len, head_dim)
        attn_output = torch.matmul(attn_weights, V)
        
        # Concatenate heads: (batch, seq_len, embed_dim)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch, seq_len, self.embed_dim)
        
        # Final projection
        return self.W_o(attn_output)
