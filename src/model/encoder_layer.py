import torch
import torch.nn as nn

from src.model.attention import MultiHeadAttention
from src.model.feed_forward import PositionwiseFeedForward

class EncoderLayer(nn.Module):
    """
    An Encoder Layer of the Transformer model.
    Consists of Multi-Head Self-Attention followed by a Position-wise Feed-Forward Network,
    with residual connections, dropout, and layer normalization.
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int = 1024,
        dropout: float = 0.1
    ):
        """
        Initialize the Encoder Layer.
        
        Args:
            d_model: Dimension of the model
            num_heads: Number of attention heads
            d_ff: Hidden dimension of the feed-forward network
            dropout: Dropout probability
        """
        super().__init__()
        self.self_attn = MultiHeadAttention(
            d_model,
            num_heads,
            dropout
        )
        self.ffn = PositionwiseFeedForward(
            d_model,
            d_ff,
            dropout
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
    def forward(
        self,
        x: torch.Tensor,
        src_mask: torch.Tensor = None
    ) -> tuple:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, S, D)
            src_mask: Optional attention mask of shape (B, 1, 1, S) or compatible
            
        Returns:
            Tuple of (output tensor, attention weights)
        """
        # Step 1 & 2: Self-Attention + Residual + LayerNorm
        attn_output, attn_weights = self.self_attn(
            x,
            x,
            x,
            src_mask
        )
        x = self.norm1(
            x + self.dropout1(attn_output)
        )
        
        # Step 3 & 4: Feed Forward + Residual + LayerNorm
        ffn_output = self.ffn(x)
        x = self.norm2(
            x + self.dropout2(ffn_output)
        )
        
        return x, attn_weights


if __name__ == "__main__":
    # Verification script
    print("=" * 60)
    print("ENCODER LAYER VERIFICATION")
    print("=" * 60)
    
    x = torch.randn(2, 10, 256)
    
    layer = EncoderLayer(
        d_model=256,
        num_heads=8,
        d_ff=1024
    )
    
    out, attn = layer(x)
    print(f"Output shape: {out.shape}")
    print(f"Attention weights shape: {attn.shape}")
    
    assert out.shape == (2, 10, 256)
    assert attn.shape == (2, 8, 10, 10)
    print("Basic shape assertions passed!")
    
    # Test with padding mask
    print("\nTesting with padding mask...")
    from src.model.masks import create_padding_mask
    
    tokens = torch.tensor([
        [1, 5, 6, 2, 0, 0],
        [1, 8, 9, 7, 2, 0]
    ])
    
    mask = create_padding_mask(
        tokens,
        pad_id=0
    )
    
    x2 = torch.randn(2, 6, 256)
    
    out2, attn2 = layer(
        x2,
        mask
    )
    print(f"Masked output shape: {out2.shape}")
    print(f"Masked attention weights shape: {attn2.shape}")
    
    assert out2.shape == (2, 6, 256)
    assert attn2.shape == (2, 8, 6, 6)
    print("Padding mask test assertions passed!")
    
    print("\n" + "=" * 60)
    print("ENCODER LAYER VERIFICATION COMPLETE")
    print("=" * 60)
