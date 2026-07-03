import torch
from src.model.encoder_layer import EncoderLayer
from src.model.decoder_layer import DecoderLayer
from src.model.encoder import Encoder
from src.model.decoder import Decoder

# 1. Verify Encoder Layer
layer_enc = EncoderLayer(
    d_model=256,
    num_heads=8
)
x = torch.randn(2, 10, 256)
out_el, attn_el = layer_enc(x)
assert out_el.shape == (2, 10, 256)
assert attn_el.shape == (2, 8, 10, 10)

# 2. Verify Decoder Layer
layer_dec = DecoderLayer(
    d_model=256,
    num_heads=8
)
dec = torch.randn(2, 8, 256)
enc = torch.randn(2, 10, 256)
out_dl, self_attn_dl, cross_attn_dl = layer_dec(
    dec,
    enc
)
assert out_dl.shape == (2, 8, 256)
assert self_attn_dl.shape == (2, 8, 8, 8)
assert cross_attn_dl.shape == (2, 8, 8, 10)

# 3. Verify Encoder Stack
encoder = Encoder(
    vocab_size=8000
)
src = torch.randint(
    0,
    8000,
    (2, 10)
)
out_e, attn_e = encoder(src)
assert out_e.shape == (2, 10, 256)
assert len(attn_e) == 4

# 4. Verify Decoder Stack
decoder = Decoder(
    vocab_size=8000
)
tgt = torch.randint(
    0,
    8000,
    (2, 8)
)
enc_out = torch.randn(
    2,
    10,
    256
)
out_d, s, c = decoder(
    tgt,
    enc_out
)
assert out_d.shape == (2, 8, 256)
assert len(s) == 4
assert len(c) == 4

# 5. Verify Gradient Flow
x_grad = torch.randn(2, 10, 256, requires_grad=True)
layer_grad = EncoderLayer(256, 8)
out_grad, _ = layer_grad(x_grad)
loss = out_grad.mean()
loss.backward()
assert x_grad.grad is not None
assert torch.isnan(x_grad.grad).sum() == 0
print("PASS: Gradient Flow")

# 6. Verify Variable Sequence Lengths
src_short = torch.randint(0, 8000, (2, 3))
out_short, _ = encoder(src_short)
assert out_short.shape == (2, 3, 256)
print("PASS: Short Sequence")

src_long = torch.randint(0, 8000, (2, 100))
out_long, _ = encoder(src_long)
assert out_long.shape == (2, 100, 256)
print("PASS: Long Sequence")

print("PASS: Integration")
