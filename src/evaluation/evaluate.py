import os
import sys
import torch
from tqdm import tqdm
from pathlib import Path
from torch.utils.data import Subset, DataLoader

from src.training.loss import compute_loss
from src.model.masks import (
    create_padding_mask,
    create_decoder_mask,
)

# Windows Python 3.8+ DLL search path fix for ROOT
if os.name == 'nt' and hasattr(os, 'add_dll_directory'):
    os.add_dll_directory(r"C:\root\bin")

# Append ROOT python paths to the end of sys.path to avoid shadowing standard library modules
if r"C:\root\bin" not in sys.path:
    sys.path.append(r"C:\root\bin")
if r"C:\root\bin\cppyy" not in sys.path:
    sys.path.append(r"C:\root\bin\cppyy")

import ROOT

def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    pad_id: int,
    device: torch.device,
    root_filepath: str = "logs/metrics.root"
) -> dict:
    """
    Evaluate the model on a dataloader.
    Computes average loss, token accuracy (ignoring PAD), and exact match accuracy (ignoring PAD differences).
    Logs the evaluation results to a TTree named 'eval_results' in the specified ROOT file.
    
    Args:
        model: Seq2SeqTransformer model
        dataloader: Evaluation DataLoader
        pad_id: Padding token ID
        device: Device to run evaluation on
        root_filepath: Path to the output ROOT file to write/update evaluation metrics
        
    Returns:
        Dict containing loss, token_accuracy, and exact_match
    """
    model.eval()
    
    total_loss = 0.0
    correct_tokens = 0
    total_tokens = 0
    exact_matches = 0
    total_sentences = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluation Batches", leave=False):
            # Move to device
            src = batch["src"].to(device)
            tgt = batch["tgt"].to(device)
            
            # Slices for Teacher Forcing
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            # Create masks
            src_mask = create_padding_mask(src, pad_id).to(device)
            tgt_mask = create_decoder_mask(tgt_input, pad_id).to(device)
            
            # Forward pass
            out = model(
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
                pad_id
            )
            total_loss += loss.item()
            
            # Predictions
            predictions = logits.argmax(dim=-1)
            
            # Token accuracy (ignoring PAD)
            mask = (tgt_output != pad_id)
            correct_tokens += ((predictions == tgt_output) & mask).sum().item()
            total_tokens += mask.sum().item()
            
            # Exact Match accuracy (ignoring PAD differences)
            sentence_correct = ((predictions == tgt_output) | (~mask)).all(dim=1)
            exact_matches += sentence_correct.sum().item()
            total_sentences += tgt.size(0)
            
    # Calculate average metrics
    avg_loss = total_loss / len(dataloader) if len(dataloader) > 0 else 0.0
    token_accuracy = correct_tokens / total_tokens if total_tokens > 0 else 0.0
    exact_match = exact_matches / total_sentences if total_sentences > 0 else 0.0
    
    metrics = {
        "loss": avg_loss,
        "token_accuracy": token_accuracy,
        "exact_match": exact_match
    }
    
    # ROOT Logging
    if root_filepath:
        path = Path(root_filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Open in UPDATE mode if file exists to append the tree; otherwise RECREATE
        mode = "UPDATE" if path.exists() else "RECREATE"
        file = ROOT.TFile(str(path), mode)
        
        tree = ROOT.TTree("eval_results", "Evaluation Results")
        
        from array import array
        loss_buf = array("f", [0.0])
        acc_buf = array("f", [0.0])
        em_buf = array("f", [0.0])
        
        tree.Branch("loss", loss_buf, "loss/F")
        tree.Branch("token_accuracy", acc_buf, "token_accuracy/F")
        tree.Branch("exact_match", em_buf, "exact_match/F")
        
        # Fill buffer
        loss_buf[0] = float(avg_loss)
        acc_buf[0] = float(token_accuracy)
        em_buf[0] = float(exact_match)
        
        tree.Fill()
        file.cd()
        tree.Write("", ROOT.TObject.kOverwrite)
        file.Close()
        print(f"Evaluation metrics logged to TTree 'eval_results' in {root_filepath}")
        
    return metrics


if __name__ == "__main__":
    # Verification script
    print("=" * 60)
    print("EVALUATION PIPELINE VERIFICATION")
    print("=" * 60)
    
    from src.data.dataset import SentenceReconstructionDataset, collate_fn
    from src.model.transformer import Seq2SeqTransformer
    from src.training.trainer import Trainer
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Prepare 10-sample dataset & loader
    print("\n1. Preparing 10-sample dataset...")
    dataset = SentenceReconstructionDataset(
        jsonl_path="data/processed/train.jsonl",
        tokenizer_path="data/tokenizer/bpe_tokenizer.json"
    )
    tiny_dataset = Subset(dataset, range(10))
    
    loader = DataLoader(
        tiny_dataset,
        batch_size=2,
        collate_fn=collate_fn,
        shuffle=False
    )
    
    # 2. Instantiate small model & optimizer
    print("2. Instantiating Seq2SeqTransformer...")
    model = Seq2SeqTransformer(
        vocab_size=8000,
        d_model=64,
        num_layers=2,
        num_heads=4,
        d_ff=256
    ).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    # 3. Train model for 2 epochs using Trainer (creates metrics.root with epoch_metrics tree)
    root_filepath = "logs/test_eval_metrics.root"
    checkpoint_dir = "checkpoints_test_eval"
    
    # Remove existing files just in case
    if os.path.exists(root_filepath):
        os.remove(root_filepath)
        
    print(f"3. Running training (2 epochs, output={root_filepath})...")
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_loader=loader,
        val_loader=loader,
        pad_id=dataset.pad_id,
        device=device,
        checkpoint_dir=checkpoint_dir
    )
    # Temporarily override logger path
    trainer.logger.filepath = Path(root_filepath)
    trainer.logger.file.Close() # Close the Recreate file from constructor
    trainer.logger.file = ROOT.TFile(root_filepath, "RECREATE") # Recreate at new path
    trainer.logger.tree = ROOT.TTree("epoch_metrics", "Training Metrics")
    trainer.logger.tree.Branch("epoch", trainer.logger.epoch, "epoch/I")
    trainer.logger.tree.Branch("train_loss", trainer.logger.train_loss, "train_loss/F")
    trainer.logger.tree.Branch("val_loss", trainer.logger.val_loss, "val_loss/F")
    trainer.logger.tree.Branch("lr", trainer.logger.lr, "lr/F")
    
    trainer.fit(epochs=2)
    
    # 4. Evaluate (should update/append eval_results tree to root_filepath)
    print("\n4. Running evaluation...")
    metrics = evaluate(
        model=model,
        dataloader=loader,
        pad_id=dataset.pad_id,
        device=device,
        root_filepath=root_filepath
    )
    
    print("\n5. Output metrics:")
    print(metrics)
    
    assert "loss" in metrics
    assert "token_accuracy" in metrics
    assert "exact_match" in metrics
    print("   Loss, token accuracy, and exact match keys verified.")
    
    # 6. Verify ROOT file contains BOTH trees
    print("\n6. Verifying ROOT file structure...")
    f = ROOT.TFile(root_filepath)
    
    # Check epoch_metrics tree
    t1 = f.Get("epoch_metrics")
    print(f"   TTree 'epoch_metrics' entries: {t1.GetEntries() if t1 else None}")
    assert t1 and t1.GetEntries() == 2, "epoch_metrics tree should contain 2 entries!"
    
    # Check eval_results tree
    t2 = f.Get("eval_results")
    print(f"   TTree 'eval_results' entries: {t2.GetEntries() if t2 else None}")
    assert t2 and t2.GetEntries() == 1, "eval_results tree should contain 1 entry!"
    
    f.Close()
    print("   ROOT multi-tree update verified successfully!")
    
    # 7. Cleanup
    print("\n7. Cleaning up temporary verification files...")
    if os.path.exists(root_filepath):
        os.remove(root_filepath)
    for epoch in range(2):
        cp = f"{checkpoint_dir}/epoch_{epoch}.pt"
        if os.path.exists(cp):
            os.remove(cp)
    if os.path.exists(checkpoint_dir):
        os.rmdir(checkpoint_dir)
        
    print("\n" + "=" * 60)
    print("EVALUATION PIPELINE VERIFICATION COMPLETE")
    print("=" * 60)
