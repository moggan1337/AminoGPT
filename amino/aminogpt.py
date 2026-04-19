"""
AminoGPT - Minimal GPT Implementation

A minimal, educational implementation of a GPT-style language model.
Inspired by Andrej Karpathy's nanoGPT.
"""

import math
import torch
import torch.nn as nn
from typing import Optional

from .transformer import TransformerBlock, LayerNorm


class PositionalEmbedding(nn.Module):
    """
    Positional Embedding
    
    Since self-attention is permutation-invariant (doesn't know token order),
    we need to explicitly encode position.
    
    Options:
    1. Sinusoidal (original transformer) - fixed, generalizes to longer sequences
    2. Learned - learned during training, often works better in practice
    3. RoPE (Rotary) - used in LLaMA, better for long contexts
    4. ALiBi - used inMPT, BLOOM, better extrapolation
    
    We use learned positional embeddings for simplicity.
    """
    
    def __init__(self, context_length: int, embed_dim: int):
        super().__init__()
        self.pe = nn.Embedding(context_length, embed_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len)
        
        Returns:
            Positional embeddings of shape (batch, seq_len, embed_dim)
        """
        batch, seq_len = x.shape
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch, -1)
        return self.pe(positions)


class AminoGPT(nn.Module):
    """
    AminoGPT - Minimal GPT Implementation
    
    The model consists of:
    1. Token Embeddings - map tokens to vectors
    2. Positional Embeddings - encode position information
    3. Transformer Blocks - apply self-attention and feed-forward
    4. Final Layer Norm - stabilize output
    5. Language Model Head - project to vocabulary for next-token prediction
    
    Architecture:
    - No encoder (pure decoder-only, like GPT)
    - Causal attention (can't see future tokens)
    - Pre-norm architecture (more stable training)
    """
    
    def __init__(
        self,
        vocab_size: int,
        context_length: int = 1024,
        embed_dim: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        expansion_factor: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.embed_dim = embed_dim
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Positional embedding
        self.position_embedding = PositionalEmbedding(context_length, embed_dim)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, expansion_factor)
            for _ in range(num_layers)
        ])
        
        # Final layer norm
        self.norm = LayerNorm(embed_dim)
        
        # Language model head (tied to token embeddings)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        
        # Tie weights between embedding and lm_head (common practice)
        self.lm_head.weight = self.token_embedding.weight
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights following standard practice."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    @staticmethod
    def create_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Create a causal mask for self-attention.
        
        This ensures each token can only attend to previous tokens,
        not future ones. Essential for autoregressive generation.
        
        Args:
            seq_len: Sequence length
            device: Device to create mask on
        
        Returns:
            Mask of shape (seq_len, seq_len) where 1 means "can attend"
        """
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask
    
    def forward(
        self, 
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None
    ) -> dict:
        """
        Forward pass through the model.
        
        Args:
            input_ids: Token IDs of shape (batch, seq_len)
            targets: Optional target token IDs of shape (batch, seq_len)
        
        Returns:
            Dictionary with logits and optional loss
        """
        batch, seq_len = input_ids.shape
        
        # Ensure sequence length doesn't exceed context length
        assert seq_len <= self.context_length, \
            f"Sequence length {seq_len} exceeds context length {self.context_length}"
        
        # Create causal mask
        mask = self.create_causal_mask(seq_len, input_ids.device)
        
        # Token embeddings
        x = self.token_embedding(input_ids)
        
        # Add positional embeddings
        x = x + self.position_embedding(input_ids)
        
        x = self.dropout(x)
        
        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x, mask)
        
        # Final layer norm
        x = self.norm(x)
        
        # Get logits for next token prediction
        logits = self.lm_head(x)
        
        result = {"logits": logits}
        
        # Compute loss if targets provided
        if targets is not None:
            # Shift logits and targets for next-token prediction
            # Logits: (batch, seq_len, vocab_size) -> (batch * (seq_len-1), vocab_size)
            # Targets: (batch, seq_len) -> (batch * (seq_len-1),)
            loss = nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.vocab_size),
                targets[:, 1:].reshape(-1)
            )
            result["loss"] = loss
        
        return result
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None
    ) -> torch.Tensor:
        """
        Generate tokens autoregressively.
        
        Args:
            input_ids: Starting token IDs of shape (batch, seq_len)
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: If set, only sample from top k tokens
        
        Returns:
            Generated token IDs including original input
        """
        self.eval()
        
        for _ in range(max_new_tokens):
            # Crop context if needed
            input_ids_crop = input_ids[:, -self.context_length:]
            
            # Get logits
            logits = self.forward(input_ids_crop)["logits"]
            
            # Focus on last token
            logits = logits[:, -1, :] / temperature
            
            # Apply top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            # Sample from distribution
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)
        
        return input_ids
    
    def save(self, path: str):
        """Save model weights."""
        torch.save(self.state_dict(), path)
    
    @classmethod
    def load(cls, path: str, **kwargs) -> 'AminoGPT':
        """Load model weights."""
        model = cls(**kwargs)
        model.load_state_dict(torch.load(path))
        return model


def create_small_model() -> AminoGPT:
    """Create a small model for quick experiments."""
    return AminoGPT(
        vocab_size=50257,    # GPT-2 vocab size
        context_length=256,  # Shorter context
        embed_dim=256,       # Smaller embeddings
        num_layers=4,         # Fewer layers
        num_heads=4,           # Fewer heads
        expansion_factor=4
    )


def create_gpt2_small() -> AminoGPT:
    """Create a GPT-2 small sized model."""
    return AminoGPT(
        vocab_size=50257,
        context_length=1024,
        embed_dim=768,
        num_layers=12,
        num_heads=12,
        expansion_factor=4
    )


def create_gpt2_medium() -> AminoGPT:
    """Create a GPT-2 medium sized model."""
    return AminoGPT(
        vocab_size=50257,
        context_length=1024,
        embed_dim=1024,
        num_layers=24,
        num_heads=16,
        expansion_factor=4
    )
