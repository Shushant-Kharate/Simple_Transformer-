import torch
import torch.nn as nn

class PositionwiseFeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network from the original Transformer paper.
    Consists of two linear transformations with a ReLU activation and dropout in between.
    """
    
    def __init__(
        self,
        d_model: int,
        d_ff: int = 1024,
        dropout: float = 0.1
    ):
        """
        Initialize the feed-forward network.
        
        Args:
            d_model: Input/output dimension of the model
            d_ff: Hidden dimension of the feed-forward network
            dropout: Dropout probability
        """
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, S, D)
            
        Returns:
            Output tensor of shape (B, S, D)
        """
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x


if __name__ == "__main__":
    # Verification script
    x = torch.randn(2, 10, 256)
    
    ffn = PositionwiseFeedForward(
        d_model=256,
        d_ff=1024
    )
    
    out = ffn(x)
    
    print(out.shape)
    assert out.shape == (2, 10, 256)
    
    total = sum(
        p.numel()
        for p in ffn.parameters()
    )
    print(total)
