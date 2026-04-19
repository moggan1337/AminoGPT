"""
AminoGPT - Minimal GPT Implementation from Scratch

A minimal, educational implementation of GPT inspired by Andrej Karpathy's nanoGPT.
"""

from .aminogpt import AminoGPT
from .attention import SelfAttention, MultiHeadAttention
from .feedforward import FeedForward
from .transformer import TransformerBlock
from .trainer import Trainer
from .generate import generate, SimpleTokenizer, SimpleWordTokenizer

__version__ = "0.1.0"
__all__ = [
    "AminoGPT",
    "SelfAttention",
    "MultiHeadAttention",
    "FeedForward",
    "TransformerBlock",
    "Trainer",
    "generate",
    "SimpleTokenizer",
    "SimpleWordTokenizer"
]
