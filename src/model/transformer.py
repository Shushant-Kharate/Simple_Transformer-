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
        
        # Output projection maps the decoder output to vocabulary logits
        self.output_projection = nn.Linear(d_model, vocab_size)
        
    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None
    ) -> dict:
        """
        Forward pass.
        
        Args:
            src: Source sequence tokens of shape (B, S)
            tgt: Target sequence tokens of shape (B, T)
            src_mask: Attention mask for source sequence (B, 1, 1, S) or compatible
            tgt_mask: Combined padding/causal mask for target sequence (B, 1, T, T)
            
        Returns:
            Dict containing:
            - logits: Logits of shape (B, T, vocab_size)
            - encoder_attention: List of encoder self-attention weights
            - decoder_self_attention: List of decoder self-attention weights
            - decoder_cross_attention: List of decoder cross-attention weights
        """
        # 1. Encoder forward pass
        enc_output, encoder_attention = self.encoder(src, src_mask)
        
        # 2. Decoder forward pass
        dec_output, decoder_self_attention, decoder_cross_attention = self.decoder(
            tgt,
            enc_output,
            tgt_mask,
            src_mask
        )
        
        # 3. Project to vocabulary logits
        logits = self.output_projection(dec_output)
        
        return {
            "logits": logits,
            "encoder_attention": encoder_attention,
            "decoder_self_attention": decoder_self_attention,
            "decoder_cross_attention": decoder_cross_attention,
        }


if __name__ == "__main__":
    # Verification script
    print("=" * 60)
    print("TRANSFORMER ASSEMBLY VERIFICATION")
    print("=" * 60)
    
    src = torch.randint(
        0,
        8000,
        (2, 10)
    )
    
    tgt = torch.randint(
        0,
        8000,
        (2, 8)
    )
    
    model = Seq2SeqTransformer(
        vocab_size=8000,
        d_model=256,
        num_layers=4,
        num_heads=8,
    )
    
    out = model(
        src,
        tgt
    )
    
    print(out["logits"].shape)
    print(len(out["encoder_attention"]))
    print(len(out["decoder_self_attention"]))
    print(len(out["decoder_cross_attention"]))
    
    assert out["logits"].shape == (
        2,
        8,
        8000
    )
    
    assert len(
        out["encoder_attention"]
    ) == 4
    
    assert len(
        out["decoder_self_attention"]
    ) == 4
    
    assert len(
        out["decoder_cross_attention"]
    ) == 4
    
    total = sum(
        p.numel()
        for p in model.parameters()
    )
    
    print(
        f"Parameters: {total:,}"
    )
    
    print("\n" + "=" * 60)
    print("TRANSFORMER ASSEMBLY VERIFICATION COMPLETE")
    print("=" * 60)
