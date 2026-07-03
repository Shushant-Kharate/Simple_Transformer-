import os
import torch
import torch.nn as nn
from tqdm import tqdm
from pathlib import Path
from torch.utils.data import Subset, DataLoader

from src.training.loss import compute_loss
from src.training.checkpoint import save_checkpoint
from src.training.root_logger import RootMetricsLogger
from src.model.masks import (
    create_padding_mask,
    create_decoder_mask,
)

class Trainer:
    """
    Trainer class to manage Transformer sequence-to-sequence model training,
    validation, metrics logging via CERN ROOT, and checkpointing.
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader,
        val_loader: DataLoader,
        pad_id: int,
        device: torch.device,
        checkpoint_dir: str = "checkpoints"
    ):
        """
        Initialize Trainer.
        
        Args:
            model: Seq2SeqTransformer model
            optimizer: Optimizer (e.g. AdamW)
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            pad_id: Padding token ID
            device: Device to train on
            checkpoint_dir: Directory to save checkpoints to
        """
        self.model = model
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.pad_id = pad_id
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        
        # Initialize CERN ROOT metrics logger
        self.logger = RootMetricsLogger()
        
    def train_epoch(self) -> float:
        """
        Train the model for one epoch.
        
        Returns:
            Average training loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        
        for batch in tqdm(self.train_loader, desc="Training Batches", leave=False):
            # Move to device
            src = batch["src"].to(self.device)
            tgt = batch["tgt"].to(self.device)
            
            # Slicing for Teacher Forcing
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            # Create masks
            src_mask = create_padding_mask(src, self.pad_id).to(self.device)
            tgt_mask = create_decoder_mask(tgt_input, self.pad_id).to(self.device)
            
            # Forward pass
            out = self.model(
                src,
                tgt_input,
                src_mask,
                tgt_mask
            )
            logits = out["logits"]
            
            # Compute loss
            loss = compute_loss(
                logits,
                tgt_output,
                self.pad_id
            )
            
            # Backward pass & optimization
            self.optimizer.zero_grad()
            loss.backward()
            
            # Clip gradient norm to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            
        return total_loss / len(self.train_loader)
        
    def validate(self) -> float:
        """
        Validate the model for one epoch.
        
        Returns:
            Average validation loss for the epoch
        """
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation Batches", leave=False):
                # Move to device
                src = batch["src"].to(self.device)
                tgt = batch["tgt"].to(self.device)
                
                # Slicing for Teacher Forcing
                tgt_input = tgt[:, :-1]
                tgt_output = tgt[:, 1:]
                
                # Create masks
                src_mask = create_padding_mask(src, self.pad_id).to(self.device)
                tgt_mask = create_decoder_mask(tgt_input, self.pad_id).to(self.device)
                
                # Forward pass
                out = self.model(
                    src,
                    tgt_input,
                    src_mask,
                    tgt_mask
                )
                logits = out["logits"]
                
                # Compute loss
                loss = compute_loss(
                    logits,
                    tgt_output,
                    self.pad_id
                )
                
                total_loss += loss.item()
                
        return total_loss / len(self.val_loader)
        
    def fit(self, epochs: int) -> None:
        """
        Run the training and validation loop for multiple epochs.
        
        Args:
            epochs: Number of epochs to train
        """
        for epoch in range(epochs):
            # Train and validate
            train_loss = self.train_epoch()
            val_loss = self.validate()
            
            # Get current learning rate
            lr = self.optimizer.param_groups[0]["lr"]
            
            # Log epoch metrics to ROOT TTree
            self.logger.log_epoch(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                lr=lr
            )
            
            # Save checkpoint
            save_checkpoint(
                model=self.model,
                optimizer=self.optimizer,
                epoch=epoch,
                loss=val_loss,
                filepath=f"{self.checkpoint_dir}/epoch_{epoch}.pt"
            )
            
            print(
                f"Epoch {epoch} | "
                f"Train {train_loss:.4f} | "
                f"Val {val_loss:.4f}"
            )
            
        # Close the ROOT file cleanly
        self.logger.close()


if __name__ == "__main__":
    # Verification script
    print("=" * 60)
    print("TRAINER INFRASTRUCTURE VERIFICATION")
    print("=" * 60)
    
    from src.data.dataset import SentenceReconstructionDataset, collate_fn
    from src.model.transformer import Seq2SeqTransformer
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load dataset & create tiny 10-sample dataloaders
    print("\n1. Preparing 10-sample dataset...")
    dataset = SentenceReconstructionDataset(
        jsonl_path="data/processed/train.jsonl",
        tokenizer_path="data/tokenizer/bpe_tokenizer.json"
    )
    
    # Take a subset of 10 samples
    tiny_dataset = Subset(dataset, range(10))
    
    train_loader = DataLoader(
        tiny_dataset,
        batch_size=2,
        collate_fn=collate_fn,
        shuffle=False
    )
    
    val_loader = DataLoader(
        tiny_dataset,
        batch_size=2,
        collate_fn=collate_fn,
        shuffle=False
    )
    
    # 2. Instantiate small model & optimizer
    print("2. Instantiating Seq2SeqTransformer & AdamW...")
    model = Seq2SeqTransformer(
        vocab_size=8000,
        d_model=64,
        num_layers=2,
        num_heads=4,
        d_ff=256
    ).to(device)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3
    )
    
    # 3. Create Trainer & Fit for 2 epochs
    checkpoint_dir = "checkpoints_test_trainer"
    print(f"3. Running training loop (epochs=2, checkpoint_dir={checkpoint_dir})...")
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        pad_id=dataset.pad_id,
        device=device,
        checkpoint_dir=checkpoint_dir
    )
    
    trainer.fit(epochs=2)
    
    # 4. Assert verification checks
    print("\n4. Performing assertions on outputs...")
    
    # Check metrics.root exists
    root_filepath = "logs/metrics.root"
    assert os.path.exists(root_filepath), f"{root_filepath} was not created!"
    print("   logs/metrics.root exists.")
    
    # Check checkpoints exist
    cp0 = f"{checkpoint_dir}/epoch_0.pt"
    cp1 = f"{checkpoint_dir}/epoch_1.pt"
    assert os.path.exists(cp0), f"Checkpoint {cp0} was not created!"
    assert os.path.exists(cp1), f"Checkpoint {cp1} was not created!"
    print("   Checkpoints checkpoints_test_trainer/epoch_0.pt and epoch_1.pt exist.")
    
    # 5. Clean up temporary test files/directories
    print("\n5. Cleaning up temporary verification files...")
    if os.path.exists(root_filepath):
        os.remove(root_filepath)
        print("   Deleted logs/metrics.root.")
        
    for cp in [cp0, cp1]:
        if os.path.exists(cp):
            os.remove(cp)
    if os.path.exists(checkpoint_dir):
        os.rmdir(checkpoint_dir)
        print("   Cleaned up checkpoints_test_trainer directory.")
        
    print("\n" + "=" * 60)
    print("TRAINER INFRASTRUCTURE VERIFICATION COMPLETE")
    print("=" * 60)
