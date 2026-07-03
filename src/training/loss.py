import torch
import torch.nn as nn

class LabelSmoothedCrossEntropyLoss(nn.Module):
    """
    Cross Entropy Loss with optional label smoothing and padding index masking.
    """
    def __init__(self, pad_id: int, label_smoothing: float = 0.1):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=pad_id,
            label_smoothing=label_smoothing
        )
        
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            logits: Logits tensor of shape (B, T, V)
            targets: Target token IDs of shape (B, T)
            
        Returns:
            Scalar loss tensor
        """
        # Reshape logits to (B * T, V) and targets to (B * T)
        return self.criterion(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1)
        )


def compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_id: int,
    label_smoothing: float = 0.0
) -> torch.Tensor:
    """
    Helper function to compute cross-entropy loss.
    
    Args:
        logits: Logits tensor of shape (B, T, V)
        targets: Target token IDs of shape (B, T)
        pad_id: Token ID of padding tokens to be ignored
        label_smoothing: Label smoothing factor (0.0 to 1.0)
        
    Returns:
        Scalar loss tensor
    """
    criterion = nn.CrossEntropyLoss(
        ignore_index=pad_id,
        label_smoothing=label_smoothing
    )
    return criterion(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1)
    )


if __name__ == "__main__":
    # Verification script
    print("=" * 60)
    print("LOSS FUNCTION VERIFICATION")
    print("=" * 60)
    
    # Batch size = 2, sequence length = 3, vocab size = 5
    logits = torch.randn(2, 3, 5)
    
    # 0 is the PAD token ID
    targets = torch.tensor([
        [1, 2, 0],  # Contains 1 pad token
        [3, 4, 1]   # No pad tokens
    ])
    
    # 1. Compute standard Cross-Entropy Loss
    loss_val = compute_loss(logits, targets, pad_id=0, label_smoothing=0.0)
    print(f"Standard Loss (label_smoothing=0.0): {loss_val.item():.4f}")
    assert loss_val.shape == ()
    assert not torch.isnan(loss_val)
    
    # 2. Compute Label Smoothed Cross-Entropy Loss
    loss_val_smooth = compute_loss(logits, targets, pad_id=0, label_smoothing=0.1)
    print(f"Label Smoothed Loss (label_smoothing=0.1): {loss_val_smooth.item():.4f}")
    assert loss_val_smooth.shape == ()
    assert not torch.isnan(loss_val_smooth)
    
    # Verify values are different (due to smoothing)
    assert loss_val.item() != loss_val_smooth.item()
    print("Loss calculation and shapes successfully verified!")
    
    print("\n" + "=" * 60)
    print("LOSS FUNCTION VERIFICATION COMPLETE")
    print("=" * 60)
