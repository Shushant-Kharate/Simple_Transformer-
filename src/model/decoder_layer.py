import torch
import torch.nn as nn

from src.model.attention import MultiHeadAttention
from src.model.feed_forward import PositionwiseFeedForward

class DecoderLayer(nn.Module):
    """
    A Decoder Layer of the Transformer model.
    Consists of Masked Multi-Head Self-Attention, followed by Multi-Head Cross-Attention
    (over the encoder's output), and a Position-wise Feed-Forward Network.
    Includes residual connections, dropout, and layer normalization blocks.
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int = 1024,
        dropout: float = 0.1
    ):
        """
        Initialize the Decoder Layer.
        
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
        self.cross_attn = MultiHeadAttention(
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
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        
    def forward(
        self,
        x: torch.Tensor,
        enc_output: torch.Tensor,
        tgt_mask: torch.Tensor = None,
        src_mask: torch.Tensor = None
    ) -> tuple:
        """
        Forward pass.
        
        Args:
            x: Decoder input tensor of shape (B, T, D)
            enc_output: Encoder output tensor of shape (B, S, D)
            tgt_mask: Attention mask for decoder self-attention (B, 1, T, T)
            src_mask: Attention mask for cross-attention (B, 1, 1, S) or compatible
            
        Returns:
            Tuple of (output tensor, self-attention weights, cross-attention weights)
        """
        # Step 1: Masked Self Attention + Residual + LayerNorm
        self_attn_output, self_attn_weights = self.self_attn(
            x,
            x,
            x,
            tgt_mask
        )
        x = self.norm1(
            x + self.dropout1(self_attn_output)
        )
        
        # Step 2: Cross Attention + Residual + LayerNorm
        # Query comes from decoder (x), Keys/Values from encoder (enc_output)
        cross_attn_output, cross_attn_weights = self.cross_attn(
            x,
            enc_output,
            enc_output,
            src_mask
        )
        x = self.norm2(
            x + self.dropout2(cross_attn_output)
        )
        
        # Step 3: Feed Forward + Residual + LayerNorm
        ffn_output = self.ffn(x)
        x = self.norm3(
            x + self.dropout3(ffn_output)
        )
        
        return x, self_attn_weights, cross_attn_weights


if __name__ == "__main__":
    # Verification script
    print("=" * 60)
    print("DECODER LAYER VERIFICATION")
    print("=" * 60)
    
    x = torch.randn(2, 8, 256)
    enc = torch.randn(2, 10, 256)
    
    layer = DecoderLayer(
        d_model=256,
        num_heads=8,
        d_ff=1024
    )
    
    out, self_attn, cross_attn = layer(
        x,
        enc
    )
    
    print(f"Output shape: {out.shape}")
    print(f"Self-attention weights shape: {self_attn.shape}")
    print(f"Cross-attention weights shape: {cross_attn.shape}")
    
    assert out.shape == (2, 8, 256)
    assert self_attn.shape == (2, 8, 8, 8)
    assert cross_attn.shape == (2, 8, 8, 10)
    print("Basic shape assertions passed!")
    
    # Mask Test
    print("\nTesting with masks...")
    from src.model.masks import (
        create_padding_mask,
        create_decoder_mask
    )
    
    tgt = torch.tensor([
        [1, 5, 6, 2, 0, 0, 0, 0],
        [1, 8, 9, 7, 2, 0, 0, 0]
    ])
    
    src = torch.tensor([
        [1, 4, 5, 2, 0, 0, 0, 0, 0, 0],
        [1, 6, 7, 8, 2, 0, 0, 0, 0, 0]
    ])
    
    tgt_mask = create_decoder_mask(
        tgt,
        pad_id=0
    )
    
    src_mask = create_padding_mask(
        src,
        pad_id=0
    )
    
    out_masked, self_attn_masked, cross_attn_masked = layer(
        x,
        enc,
        tgt_mask,
        src_mask
    )
    
    print(f"Masked output shape: {out_masked.shape}")
    print(f"Masked self-attention shape: {self_attn_masked.shape}")
    print(f"Masked cross-attention shape: {cross_attn_masked.shape}")
    
    assert out_masked.shape == (2, 8, 256)
    assert self_attn_masked.shape == (2, 8, 8, 8)
    assert cross_attn_masked.shape == (2, 8, 8, 10)
    print("All masked assertions passed!")
    
    print("\n" + "=" * 60)
    print("DECODER LAYER VERIFICATION COMPLETE")
    print("=" * 60)
