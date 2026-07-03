import math
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding from the original Transformer paper.
    Injects information about the relative or absolute position of the tokens in the sequence.
    """
    
    def __init__(
        self,
        d_model: int,
        dropout: float = 0.1,
        max_len: int = 5000
    ):
        """
        Initialize positional encoding.
        
        Args:
            d_model: embedding dimension
            dropout: dropout probability
            max_len: maximum sequence length
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # Compute division term using log space for numerical stability
        # div_term = 1 / (10000 ** (2i / d_model))
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        # Apply sine to even indices and cosine to odd indices
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Reshape to (1, max_len, d_model) for broadcasting over batch size
        pe = pe.unsqueeze(0)
        
        # Register pe as buffer so it is moved to GPU/checkpointed but not trained
        self.register_buffer("pe", pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, S, D)
            
        Returns:
            Tensor of shape (B, S, D) after adding positional encoding and applying dropout.
        """
        # x.size(1) is the sequence length S of the current batch
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


if __name__ == "__main__":
    # Verification script
    x = torch.zeros(2, 10, 256)
    
    pe = PositionalEncoding(
        d_model=256
    )
    
    out = pe(x)
    
    print(out.shape)
    print(torch.equal(out[:,0,:], out[:,1,:]))
