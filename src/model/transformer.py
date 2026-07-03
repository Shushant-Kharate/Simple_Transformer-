import torch
import torch.nn as nn

from src.model.encoder import Encoder
from src.model.decoder import Decoder

class Seq2SeqTransformer(nn.Module):
    """
    Full Encoder-Decoder Transformer model for sequence-to-sequence tasks.
    Combines the Encoder stack, the Decoder stack, and a final linear generator layer.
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
        Initialize the Seq2Seq Transformer.
        
        Args:
            vocab_size: Size of the vocabulary
            d_model: Dimension of the model representations
            num_layers: Number of layers in encoder and decoder stacks
            num_heads: Number of attention heads
            d_ff: Hidden dimension of feed-forward networks
            dropout: Dropout probability
            max_len: Maximum sequence length
        """
        super().__init__()
        
        self.encoder = Encoder(
            vocab_size=vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
            max_len=max_len
        )
        
        self.decoder = Decoder(
            vocab_size=vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
            max_len=max_len
        )
        
        # Generator maps the decoder output to vocabulary logits
        self.generator = nn.Linear(d_model, vocab_size)
        
    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None
    ) -> tuple:
        """
        Forward pass.
        
        Args:
            src: Source sequence tokens of shape (B, S)
            tgt: Target sequence tokens of shape (B, T)
            src_mask: Attention mask for source sequence (B, 1, 1, S) or compatible
            tgt_mask: Combined padding/causal mask for target sequence (B, 1, T, T)
            
        Returns:
            Tuple of:
            - Logits of shape (B, T, vocab_size)
            - Encoder self-attention weights list
            - Decoder self-attention weights list
            - Decoder cross-attention weights list
        """
        # 1. Encoder forward pass
        enc_output, enc_attn = self.encoder(src, src_mask)
        
        # 2. Decoder forward pass
        dec_output, dec_self_attn, dec_cross_attn = self.decoder(
            tgt,
            enc_output,
            tgt_mask,
            src_mask
        )
        
        # 3. Project to vocabulary logits
        logits = self.generator(dec_output)
        
        return logits, enc_attn, dec_self_attn, dec_cross_attn


if __name__ == "__main__":
    # Simple verification script
    print("=" * 60)
    print("TRANSFORMER ASSEMBLY VERIFICATION")
    print("=" * 60)
    
    src = torch.randint(0, 8000, (2, 10))
    tgt = torch.randint(0, 8000, (2, 8))
    
    model = Seq2SeqTransformer(
        vocab_size=8000,
        d_model=256,
        num_layers=4,
        num_heads=8
    )
    
    logits, enc_attn, dec_self_attn, dec_cross_attn = model(src, tgt)
    
    print(f"Logits shape: {logits.shape}")
    print(f"Encoder attention layers: {len(enc_attn)}")
    print(f"Decoder self-attention layers: {len(dec_self_attn)}")
    print(f"Decoder cross-attention layers: {len(dec_cross_attn)}")
    
    assert logits.shape == (2, 8, 8000)
    assert len(enc_attn) == 4
    assert len(dec_self_attn) == 4
    assert len(dec_cross_attn) == 4
    print("Transformer shape assertions passed!")
    
    print("\n" + "=" * 60)
    print("TRANSFORMER ASSEMBLY VERIFICATION COMPLETE")
    print("=" * 60)
