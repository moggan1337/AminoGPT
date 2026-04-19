"""
Text Generation Utilities

Simple utilities for text generation with AminoGPT.
"""

import torch
from typing import Optional
from .aminogpt import AminoGPT


def generate(
    model: AminoGPT,
    prompt: str,
    tokenizer,  # Any tokenizer with encode/decode methods
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: Optional[int] = 50,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> str:
    """
    Generate text from a prompt.
    
    Args:
        model: AminoGPT model
        prompt: Input text prompt
        tokenizer: Tokenizer with encode() and decode() methods
        max_new_tokens: Number of tokens to generate
        temperature: Sampling temperature
        top_k: Top-k filtering parameter
        device: Device to run on
    
    Returns:
        Generated text string
    """
    model.eval()
    
    # Encode prompt
    input_ids = torch.tensor(tokenizer.encode(prompt), dtype=torch.long)
    input_ids = input_ids.unsqueeze(0).to(device)  # Add batch dimension
    
    # Generate
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k
        )
    
    # Decode
    output_text = tokenizer.decode(output_ids[0].cpu().numpy())
    
    return output_text


class SimpleTokenizer:
    """
    Simple character-level tokenizer.
    
    For educational purposes - not production quality.
    """
    
    def __init__(self, vocab: str = None):
        if vocab is None:
            # Default: all printable ASCII characters
            vocab = ''.join(chr(i) for i in range(32, 127))
        
        self.vocab = vocab
        self.stoi = {ch: i for i, ch in enumerate(vocab)}
        self.itos = {i: ch for i, ch in enumerate(vocab)}
    
    def encode(self, text: str) -> list:
        return [self.stoi[ch] for ch in text if ch in self.stoi]
    
    def decode(self, ids: list) -> str:
        return ''.join(self.itos[i] for i in ids if i in self.itos)
    
    @property
    def vocab_size(self) -> int:
        return len(self.vocab)


class SimpleWordTokenizer:
    """
    Simple word-level tokenizer.
    """
    
    def __init__(self, vocab: list = None):
        if vocab is None:
            vocab = ["<unk>", "<pad>", "<bos>", "<eos>"]
        
        self.vocab = vocab
        self.stoi = {word: i for i, word in enumerate(vocab)}
        self.itos = {i: word for i, word in enumerate(vocab)}
    
    def train(self, texts: list, min_freq: int = 1):
        """Build vocabulary from texts."""
        from collections import Counter
        word_counts = Counter()
        for text in texts:
            word_counts.update(text.split())
        
        # Add special tokens
        vocab = ["<unk>", "<pad>", "<bos>", "<eos>"]
        
        # Add frequent words
        vocab.extend([w for w, c in word_counts.items() if c >= min_freq])
        
        self.vocab = vocab
        self.stoi = {word: i for i, word in enumerate(vocab)}
        self.itos = {i: word for i, word in enumerate(vocab)}
    
    def encode(self, text: str) -> list:
        return [self.stoi.get(w, 0) for w in text.split()]
    
    def decode(self, ids: list) -> str:
        return ' '.join(self.itos.get(i, "<unk>") for i in ids)
    
    @property
    def vocab_size(self) -> int:
        return len(self.vocab)
