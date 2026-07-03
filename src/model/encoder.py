import math
import torch
import torch.nn as nn

from src.model.encoder_layer import EncoderLayer
from src.model.positional_encoding import PositionalEncoding

class Encoder(nn.Module):
    """
    Encoder stack of the Transformer model.
    Embeds input tokens, adds sinusoidal positional encoding, and passes the sequence 
    through a stack of EncoderLayers.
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
        Initialize the Encoder.
        
        Args:
            vocab_size: Size of the vocabulary
            d_model: Dimension of the model embeddings and layers
            num_layers: Number of encoder layers to stack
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
        
        # Stack of encoder layers
        self.layers = nn.ModuleList(
            [
                EncoderLayer(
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
        src: torch.Tensor,
        src_mask: torch.Tensor = None
    ) -> tuple:
        """
        Forward pass.
        
        Args:
            src: Input tokens of shape (B, S)
            src_mask: Optional attention mask of shape (B, 1, 1, S) or compatible
            
        Returns:
            Tuple of (encoder outputs of shape (B, S, D), list of attention weights from each layer)
        """
        # Step 1: Token embedding
        x = self.embedding(src)
        
        # Step 2: Scale embeddings by sqrt(d_model)
        x = x * math.sqrt(self.d_model)
        
        # Step 3: Positional encoding (includes dropout internally)
        x = self.positional_encoding(x)
        
        # Step 4: Pass through stacked encoder layers
        attention_weights = []
        for layer in self.layers:
            x, attn = layer(x, src_mask)
            attention_weights.append(attn)
            
        return x, attention_weights


if __name__ == "__main__":
    # Verification script
    print("=" * 60)
    print("ENCODER STACK VERIFICATION")
    print("=" * 60)
    
    src = torch.randint(
        0,
        8000,
        (2, 10)
    )
    
    encoder = Encoder(
        vocab_size=8000,
        d_model=256,
        num_layers=4,
        num_heads=8
    )
    
    out, attn = encoder(src)
    
    print(f"Output shape: {out.shape}")
    print(f"Number of layers: {len(attn)}")
    print(f"Layer 0 attention weights shape: {attn[0].shape}")
    
    assert out.shape == (2, 10, 256)
    assert len(attn) == 4
    assert attn[0].shape == (2, 8, 10, 10)
    print("Basic shape assertions passed!")
    
    # Optional padding mask test
    print("\nTesting with padding mask...")
    from src.model.masks import create_padding_mask
    
    src_tensor = torch.tensor([
        [1, 5, 6, 2, 0, 0],
        [1, 8, 9, 7, 2, 0]
    ])
    
    mask = create_padding_mask(
        src_tensor,
        pad_id=0
    )
    
    out_masked, attn_masked = encoder(
        src_tensor,
        mask
    )
    print(f"Masked output shape: {out_masked.shape}")
    print(f"Masked layer 0 attention weights shape: {attn_masked[0].shape}")
    
    assert out_masked.shape == (2, 6, 256)
    assert attn_masked[0].shape == (2, 8, 6, 6)
    print("Padding mask test assertions passed!")
    
    print("\n" + "=" * 60)
    print("ENCODER STACK VERIFICATION COMPLETE")
    print("=" * 60)
