import math
import torch
import torch.nn as nn

from src.model.decoder_layer import DecoderLayer
from src.model.positional_encoding import PositionalEncoding

class Decoder(nn.Module):
    """
    Decoder stack of the Transformer model.
    Embeds target tokens, adds sinusoidal positional encoding, and passes the sequence 
    through a stack of DecoderLayers using masked self-attention and cross-attention.
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_len: int = 512
    ):
        """
        Initialize the Decoder.
        
        Args:
            vocab_size: Size of the vocabulary
            d_model: Dimension of the model embeddings and layers
            num_layers: Number of decoder layers to stack
            num_heads: Number of attention heads
            d_ff: Hidden dimension of the feed-forward networks
            dropout: Dropout probability
            max_len: Maximum sequence length for positional encoding
        """
        super().__init__()
        self.d_model = d_model
        
        # Token embedding layer
        self.embedding = nn.Embedding(
            vocab_size,
            d_model
        )
        
        # Positional encoding layer
        self.positional_encoding = PositionalEncoding(
            d_model,
            dropout,
            max_len
        )
        
        # Stack of decoder layers
        self.layers = nn.ModuleList(
            [
                DecoderLayer(
                    d_model,
                    num_heads,
                    d_ff,
                    dropout
                )
                for _ in range(num_layers)
            ]
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        tgt: torch.Tensor,
        enc_output: torch.Tensor,
        tgt_mask: torch.Tensor = None,
        src_mask: torch.Tensor = None
    ) -> tuple:
        """
        Forward pass.
        
        Args:
            tgt: Target tokens of shape (B, T)
            enc_output: Encoder output representation of shape (B, S, D)
            tgt_mask: Attention mask for decoder self-attention (B, 1, T, T)
            src_mask: Attention mask for cross-attention (B, 1, 1, S) or compatible
            
        Returns:
            Tuple of:
            - Decoder outputs of shape (B, T, D)
            - List of self-attention weights from each layer
            - List of cross-attention weights from each layer
        """
        # Step 1: Token embedding
        x = self.embedding(tgt)
        
        # Step 2: Scale embeddings by sqrt(d_model)
        x = x * math.sqrt(self.d_model)
        
        # Step 3: Positional encoding (includes dropout internally)
        x = self.positional_encoding(x)
        
        # Step 4: Pass through stacked decoder layers
        self_attention_weights = []
        cross_attention_weights = []
        
        for layer in self.layers:
            x, self_attn, cross_attn = layer(
                x,
                enc_output,
                tgt_mask,
                src_mask
            )
            self_attention_weights.append(self_attn)
            cross_attention_weights.append(cross_attn)
            
        return x, self_attention_weights, cross_attention_weights


if __name__ == "__main__":
    # Verification script
    print("=" * 60)
    print("DECODER STACK VERIFICATION")
    print("=" * 60)
    
    tgt = torch.randint(
        0,
        8000,
        (2, 8)
    )
    
    enc = torch.randn(
        2,
        10,
        256
    )
    
    decoder = Decoder(
        vocab_size=8000,
        d_model=256,
        num_layers=4,
        num_heads=8
    )
    
    out, self_attn, cross_attn = decoder(
        tgt,
        enc
    )
    
    print(f"Output shape: {out.shape}")
    print(f"Number of self-attention layers: {len(self_attn)}")
    print(f"Number of cross-attention layers: {len(cross_attn)}")
    print(f"Layer 0 self-attention weights shape: {self_attn[0].shape}")
    print(f"Layer 0 cross-attention weights shape: {cross_attn[0].shape}")
    
    assert out.shape == (2, 8, 256)
    assert len(self_attn) == 4
    assert len(cross_attn) == 4
    assert self_attn[0].shape == (2, 8, 8, 8)
    assert cross_attn[0].shape == (2, 8, 8, 10)
    print("Basic shape assertions passed!")
    
    # Optional mask test
    print("\nTesting with masks...")
    from src.model.masks import (
        create_padding_mask,
        create_decoder_mask
    )
    
    src = torch.tensor([
        [1, 5, 6, 2, 0, 0, 0, 0, 0, 0],
        [1, 8, 9, 7, 2, 0, 0, 0, 0, 0]
    ])
    
    tgt_tensor = torch.tensor([
        [1, 5, 6, 2, 0, 0, 0, 0],
        [1, 8, 9, 7, 2, 0, 0, 0]
    ])
    
    src_mask = create_padding_mask(
        src,
        pad_id=0
    )
    
    tgt_mask = create_decoder_mask(
        tgt_tensor,
        pad_id=0
    )
    
    out_masked, _, _ = decoder(
        tgt_tensor,
        enc,
        tgt_mask,
        src_mask
    )
    print(f"Masked output shape: {out_masked.shape}")
    assert out_masked.shape == (2, 8, 256)
    print("Masking test assertions passed!")
    
    print("\n" + "=" * 60)
    print("DECODER STACK VERIFICATION COMPLETE")
    print("=" * 60)
