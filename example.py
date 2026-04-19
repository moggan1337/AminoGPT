#!/usr/bin/env python3
"""
Example: Minimal AminoGPT Usage

This script demonstrates:
1. Creating a small model
2. Running a forward pass
3. Generating text
"""

import torch
from amino import AminoGPT, SimpleTokenizer, generate


def main():
    print("🧬 AminoGPT - Minimal GPT Example")
    print("=" * 50)
    
    # Create a tiny model for demonstration
    print("\n1. Creating tiny model...")
    model = AminoGPT(
        vocab_size=128,      # Small vocab (ASCII)
        context_length=64,   # Short context
        embed_dim=128,       # Small embeddings
        num_layers=2,       # Just 2 layers
        num_heads=4,         # 4 attention heads
        expansion_factor=4
    )
    
    print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Dummy input
    print("\n2. Running forward pass...")
    x = torch.randint(0, 128, (2, 32))  # batch=2, seq=32
    outputs = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output logits shape: {outputs['logits'].shape}")
    print(f"   Loss: {outputs.get('loss', 'Not computed (no targets)')}")
    
    # Create tokenizer
    print("\n3. Creating character-level tokenizer...")
    tokenizer = SimpleTokenizer()
    print(f"   Vocabulary size: {tokenizer.vocab_size}")
    
    # Generate
    print("\n4. Generating text...")
    prompt = "Hello, World!"
    print(f"   Prompt: '{prompt}'")
    
    with torch.no_grad():
        # Encode prompt
        input_ids = torch.tensor(tokenizer.encode(prompt)).unsqueeze(0)
        
        # Generate
        output_ids = model.generate(
            input_ids,
            max_new_tokens=50,
            temperature=0.8,
            top_k=40
        )
        
        # Decode
        output_text = tokenizer.decode(output_ids[0].tolist())
        print(f"   Generated: '{output_text}'")
    
    print("\n✅ Example complete!")
    print("\nTo train on real data, see:")
    print("   python -m amino.train --data your_data.txt")


if __name__ == "__main__":
    main()
