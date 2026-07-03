import os
import torch
from pathlib import Path

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    filepath: str
) -> None:
    """
    Save model and optimizer state to a checkpoint file.
    
    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        epoch: Current epoch number
        loss: Current loss value
        filepath: Destination path for the checkpoint file
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }
    
    torch.save(checkpoint, path)
    print(f"Checkpoint saved: {filepath}")


def load_checkpoint(
    filepath: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer = None,
    device: str = "cpu"
) -> dict:
    """
    Load model and optimizer state from a checkpoint file.
    
    Args:
        filepath: Path to the checkpoint file
        model: PyTorch model to restore weights to
        optimizer: Optional PyTorch optimizer to restore state to
        device: Device to map the loaded tensors to (default: "cpu")
        
    Returns:
        Dict containing restored metadata ('epoch' and 'loss')
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"{filepath} not found.")
        
    checkpoint = torch.load(path, map_location=device)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
    return {
        "epoch": checkpoint["epoch"],
        "loss": checkpoint["loss"],
    }


if __name__ == "__main__":
    # Verification script
    print("=" * 60)
    print("CHECKPOINT SYSTEM VERIFICATION")
    print("=" * 60)
    
    from src.model.transformer import Seq2SeqTransformer
    
    # 1. Create a small test model and optimizer
    print("\n1. Instantiating original model and optimizer...")
    model = Seq2SeqTransformer(
        vocab_size=100,
        d_model=64,
        num_layers=2,
        num_heads=4,
        d_ff=256
    )
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3
    )
    
    # Run a dummy backward pass to populate optimizer state
    dummy_input = torch.randint(0, 100, (2, 5))
    out = model(dummy_input, dummy_input)
    loss_val = out["logits"].mean()
    loss_val.backward()
    optimizer.step()
    
    # 2. Save checkpoint
    checkpoint_path = "checkpoints/test.pt"
    print(f"2. Saving checkpoint to {checkpoint_path}...")
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=5,
        loss=0.123,
        filepath=checkpoint_path
    )
    
    # 3. Create a fresh model and optimizer
    print("\n3. Instantiating fresh model and optimizer...")
    new_model = Seq2SeqTransformer(
        vocab_size=100,
        d_model=64,
        num_layers=2,
        num_heads=4,
        d_ff=256
    )
    
    new_optimizer = torch.optim.AdamW(
        new_model.parameters(),
        lr=1e-3
    )
    
    # Verify they are currently different (weights initialized randomly)
    weights_match_before = all(
        torch.equal(p1, p2) for p1, p2 in zip(model.parameters(), new_model.parameters())
    )
    print(f"   Do weights match before load? {weights_match_before} (Expected: False)")
    assert not weights_match_before, "Fresh weights should not match yet."
    
    # 4. Load checkpoint
    print(f"4. Loading checkpoint from {checkpoint_path}...")
    info = load_checkpoint(
        filepath=checkpoint_path,
        model=new_model,
        optimizer=new_optimizer
    )
    print("   Checkpoint loaded.")
    
    # 5. Verify restored metadata
    print(f"5. Metadata recovered: {info}")
    assert info["epoch"] == 5, f"Expected epoch 5, got {info['epoch']}"
    assert abs(info["loss"] - 0.123) < 1e-6, f"Expected loss 0.123, got {info['loss']}"
    
    # 6. Verify model weights match exactly
    weights_match_after = all(
        torch.equal(p1, p2) for p1, p2 in zip(model.parameters(), new_model.parameters())
    )
    print(f"6. Do model parameters match after loading? {weights_match_after}")
    assert weights_match_after, "Model parameters must match after loading!"
    print("   Model parameters match.")
    
    # 7. Verify optimizer state keys match exactly
    opt_states_match = optimizer.state_dict().keys() == new_optimizer.state_dict().keys()
    print(f"7. Do optimizer state keys match? {opt_states_match}")
    assert opt_states_match, "Optimizer states must be restored!"
    print("   Optimizer state restored.")
    
    # 8. Clean up
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"\n8. Cleaned up temporary checkpoint: {checkpoint_path}")
        
    print("\n" + "=" * 60)
    print("CHECKPOINT SYSTEM VERIFICATION COMPLETE")
    print("=" * 60)
