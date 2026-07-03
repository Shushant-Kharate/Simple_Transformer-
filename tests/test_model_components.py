import torch
from src.model.positional_encoding import PositionalEncoding
from src.model.attention import MultiHeadAttention
from src.model.feed_forward import PositionwiseFeedForward
from src.model.masks import create_padding_mask

# 1. Verify Positional Encoding
x_pe = torch.zeros(2, 10, 256)
pe = PositionalEncoding(
    d_model=256,
    dropout=0.0
)
out_pe = pe(x_pe)
assert out_pe.shape == (2, 10, 256)
assert not torch.equal(
    out_pe[:, 0, :],
    out_pe[:, 1, :]
)

# 2. Verify Multi-Head Attention
x_attn = torch.randn(2, 10, 256)
mha = MultiHeadAttention(
    d_model=256,
    num_heads=8
)
out_attn, attn_w = mha(x_attn, x_attn, x_attn)
assert out_attn.shape == (2, 10, 256)
assert attn_w.shape == (2, 8, 10, 10)

# 3. Verify Feed Forward
ffn = PositionwiseFeedForward(
    d_model=256,
    d_ff=1024
)
out_ffn = ffn(x_attn)
assert out_ffn.shape == (2, 10, 256)

# 4. Verify Padding Mask
seq = torch.tensor([
    [1, 5, 6, 2, 0, 0],
    [1, 8, 9, 7, 2, 0]
])
mask = create_padding_mask(
    seq,
    pad_id=0
)
assert mask.shape == (2, 1, 1, 6)
assert mask.dtype == torch.bool

print("PASS: Components")
