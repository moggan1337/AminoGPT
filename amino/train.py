#!/usr/bin/env python3
"""
Training script for AminoGPT.

Usage:
    python -m amino.train --data your_text_file.txt
"""

import argparse
import torch
from torch.utils.data import Dataset, DataLoader
from amino import AminoGPT, Trainer, SimpleWordTokenizer


class TextDataset(Dataset):
    """Simple text dataset for training."""
    
    def __init__(self, text: str, tokenizer: SimpleWordTokenizer, seq_length: int = 128):
        self.tokenizer = tokenizer
        self.seq_length = seq_length
        
        # Encode entire text
        self.ids = tokenizer.encode(text)
        
        # Calculate number of sequences
        self.num_sequences = max(0, len(self.ids) - seq_length)
    
    def __len__(self):
        return self.num_sequences
    
    def __getitem__(self, idx):
        input_ids = torch.tensor(self.ids[idx:idx + self.seq_length])
        labels = torch.tensor(self.ids[idx + 1:idx + self.seq_length + 1])
        
        return {"input_ids": input_ids, "labels": labels}


def main():
    parser = argparse.ArgumentParser(description="Train AminoGPT")
    parser.add_argument("--data", type=str, required=True, help="Path to text file")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--context-length", type=int, default=256, help="Context length")
    args = parser.parse_args()
    
    print("🧬 AminoGPT Training")
    print("=" * 50)
    
    # Load data
    print(f"\n📂 Loading data from {args.data}...")
    with open(args.data, "r") as f:
        text = f.read()
    print(f"   Loaded {len(text):,} characters")
    
    # Tokenize
    print("\n🔤 Tokenizing...")
    tokenizer = SimpleWordTokenizer()
    tokenizer.train([text])
    print(f"   Vocabulary size: {tokenizer.vocab_size:,}")
    
    # Create dataset
    print("\n📊 Creating dataset...")
    dataset = TextDataset(text, tokenizer, args.context_length)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    print(f"   {len(dataset):,} sequences")
    
    # Create model
    print("\n🏗️ Creating model...")
    model = AminoGPT(
        vocab_size=tokenizer.vocab_size,
        context_length=args.context_length,
        embed_dim=384,
        num_layers=6,
        num_heads=6,
        expansion_factor=4
    )
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {num_params:,}")
    
    # Train
    print("\n🏋️ Training...")
    trainer = Trainer(
        model,
        train_dataloader=dataloader,
        lr=args.lr,
        max_steps=len(dataloader) * args.epochs
    )
    trainer.train()
    
    # Save
    print("\n💾 Saving model...")
    model.save("amino-gpt-trained.pt")
    print("   Saved to amino-gpt-trained.pt")


if __name__ == "__main__":
    main()
