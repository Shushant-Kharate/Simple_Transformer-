import os
import sys
import yaml
import torch
from pathlib import Path
from torch.utils.data import Subset, DataLoader

# Windows Python 3.8+ DLL search path fix for ROOT
if os.name == 'nt' and hasattr(os, 'add_dll_directory'):
    os.add_dll_directory(r"C:\root\bin")

# Append ROOT python paths to the end of sys.path to avoid shadowing standard library modules
if r"C:\root\bin" not in sys.path:
    sys.path.append(r"C:\root\bin")
if r"C:\root\bin\cppyy" not in sys.path:
    sys.path.append(r"C:\root\bin\cppyy")

from src.data.dataset import SentenceReconstructionDataset, collate_fn
from src.model.transformer import Seq2SeqTransformer
from src.training.trainer import Trainer
from src.evaluation.evaluate import evaluate
from src.inference.greedy_decode import greedy_decode, decode_to_text

def load_config(config_path: str = "configs/train_config.yaml") -> dict:
    """Load config from a YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def main():
    print("=" * 60)
    print("TRANSFORMER TRAINING PIPELINE")
    print("=" * 60)
    
    # 1. Load configuration
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/train_config.yaml"
    config = load_config(config_path)
    print("\n1. Loaded configuration:")
    for k, v in config.items():
        print(f"   {k}: {v}")
        
    # Resolve device
    device_name = config.get("device", "cuda")
    device = torch.device("cuda" if device_name == "cuda" and torch.cuda.is_available() else "cpu")
    print(f"\n   Running on device: {device}")
    
    # 2. Load tokenizer & dataset
    print("\n2. Loading datasets and tokenizer...")
    train_dataset = SentenceReconstructionDataset(
        jsonl_path=config["train_file"],
        tokenizer_path=config["tokenizer_path"]
    )
    val_dataset = SentenceReconstructionDataset(
        jsonl_path=config["val_file"],
        tokenizer_path=config["tokenizer_path"]
    )
    
    pad_id = train_dataset.pad_id
    tokenizer = train_dataset.tokenizer
    
    # Slice train dataset to configured size
    subset_size = config.get("train_subset_size", 100000)
    subset_size = min(subset_size, len(train_dataset))
    print(f"   Total training pairs available: {len(train_dataset):,}")
    print(f"   Creating subset of size: {subset_size:,}")
    
    train_subset = Subset(train_dataset, range(subset_size))
    
    # Create DataLoaders
    batch_size = config.get("batch_size", 32)
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
    
    # 3. Instantiate model
    print("\n3. Building Seq2SeqTransformer model...")
    model = Seq2SeqTransformer(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        d_ff=config["d_ff"],
        dropout=config["dropout"]
    ).to(device)
    
    # Print parameter count
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Total parameters: {total_params:,}")
    
    # 4. Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )
    
    # 5. Trainer
    print("\n4. Initializing trainer and metrics logging...")
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        pad_id=pad_id,
        device=device,
        checkpoint_dir=config["checkpoint_dir"]
    )
    
    # Set custom metrics path if configured
    if "metrics_filepath" in config:
        import ROOT
        # Ensure parent directories exist
        Path(config["metrics_filepath"]).parent.mkdir(parents=True, exist_ok=True)
        # Recreate metrics file at start
        trainer.logger.file.Close()
        trainer.logger.file = ROOT.TFile(config["metrics_filepath"], "RECREATE")
        trainer.logger.tree = ROOT.TTree("epoch_metrics", "Training Metrics")
        trainer.logger.tree.Branch("epoch", trainer.logger.epoch, "epoch/I")
        trainer.logger.tree.Branch("train_loss", trainer.logger.train_loss, "train_loss/F")
        trainer.logger.tree.Branch("val_loss", trainer.logger.val_loss, "val_loss/F")
        trainer.logger.tree.Branch("lr", trainer.logger.lr, "lr/F")
        
    # 6. Fit loop
    epochs = config.get("epochs", 5)
    print(f"\n5. Starting training loop for {epochs} epochs...")
    trainer.fit(epochs=epochs)
    print("   Training finished successfully.")
    
    # 7. Final Evaluation
    print("\n6. Running final evaluation on validation set...")
    val_metrics = evaluate(
        model=model,
        dataloader=val_loader,
        pad_id=pad_id,
        device=device,
        root_filepath=config.get("metrics_filepath", "logs/metrics.root")
    )
    print("\n   Validation Metrics:")
    for k, v in val_metrics.items():
        print(f"   - {k}: {v:.4f}")
        
    # 8. Visual Inference Verification
    print("\n7. Running sample decoding tests...")
    model.eval()
    
    print("\n--- SAMPLE DECODING TEST ---")
    samples_tested = 0
    # Take 5 sentences from validation set
    for i in range(min(5, len(val_dataset))):
        sample = val_dataset[i]
        src_ids = sample["src_ids"]
        tgt_ids = sample["tgt_ids"]
        
        # Greedy decode
        pred_ids = greedy_decode(
            model=model,
            src=src_ids,
            tokenizer=tokenizer,
            max_len=50,
            device=device
        )
        
        shuffled = decode_to_text(src_ids, tokenizer)
        original = decode_to_text(tgt_ids, tokenizer)
        reconstructed = decode_to_text(pred_ids, tokenizer)
        
        print(f"\nSample {i+1}:")
        print(f"  Input Shuffled  : {shuffled}")
        print(f"  Target Original : {original}")
        print(f"  Reconstructed   : {reconstructed}")
        
    print("\n" + "=" * 60)
    print("TRAINING PIPELINE RUN COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()
