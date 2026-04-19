"""
Trainer for AminoGPT

Simple training loop with monitoring.
"""

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Optional
from .aminogpt import AminoGPT


class Trainer:
    """
    Simple trainer for AminoGPT.
    
    Provides:
    - Training loop with gradient updates
    - Learning rate scheduling (optional)
    - Progress tracking
    - Checkpointing
    """
    
    def __init__(
        self,
        model: AminoGPT,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        lr: float = 1e-4,
        warmup_steps: int = 500,
        max_steps: int = 10000,
        gradient_clip: float = 1.0,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.lr = lr
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.gradient_clip = gradient_clip
        self.device = device
        
        # Move model to device
        self.model.to(device)
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=0.1
        )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=0.1,
            total_iters=warmup_steps
        )
    
    def train(self):
        """Run the training loop."""
        self.model.train()
        
        progress = tqdm(total=self.max_steps, desc="Training")
        
        step = 0
        total_loss = 0
        
        while step < self.max_steps:
            for batch in self.train_dataloader:
                if step >= self.max_steps:
                    break
                
                # Move batch to device
                input_ids = batch["input_ids"].to(self.device)
                targets = batch["labels"].to(self.device) if "labels" in batch else None
                
                # Forward pass
                outputs = self.model(input_ids, targets)
                loss = outputs["loss"]
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                
                # Optimizer step
                self.optimizer.step()
                self.scheduler.step()
                
                # Update metrics
                total_loss += loss.item()
                step += 1
                
                # Progress update
                progress.update(1)
                progress.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "lr": f"{self.scheduler.get_last_lr()[0]:.2e}"
                })
                
                # Validation
                if self.val_dataloader and step % 1000 == 0:
                    val_loss = self.evaluate()
                    self.model.train()
                    print(f"Step {step}: Val Loss = {val_loss:.4f}")
        
        progress.close()
        print(f"Training complete. Average loss: {total_loss / step:.4f}")
    
    @torch.no_grad()
    def evaluate(self) -> float:
        """Run validation and return average loss."""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        for batch in self.val_dataloader:
            input_ids = batch["input_ids"].to(self.device)
            targets = batch["labels"].to(self.device) if "labels" in batch else None
            
            outputs = self.model(input_ids, targets)
            total_loss += outputs["loss"].item()
            num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0
