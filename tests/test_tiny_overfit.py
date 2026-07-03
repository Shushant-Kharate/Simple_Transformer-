import torch
import torch.nn as nn
import torch.optim as optim
from src.model.transformer import Seq2SeqTransformer
from src.model.masks import create_padding_mask, create_decoder_mask

def test_overfit():
    print("=" * 60)
    print("RUNNING TINY OVERFIT TEST")
    print("=" * 60)
    
    # 2 examples, vocab size is 100
    # Let's say: 1 = <SOS>, 2 = <EOS>, 0 = <PAD>
    src = torch.tensor([
        [1, 5, 6, 2],
        [1, 7, 8, 2]
    ])
    
    tgt = torch.tensor([
        [1, 5, 6, 2],
        [1, 7, 8, 2]
    ])
    
    # Inputs to decoder (all tokens except last <EOS>)
    dec_input = tgt[:, :-1]
    # Expected targets/labels for decoder (shifted left by 1)
    labels = tgt[:, 1:]
    
    # Create masks
    src_mask = create_padding_mask(src, pad_id=0)
    tgt_mask = create_decoder_mask(dec_input, pad_id=0)
    
    # Initialize tiny model
    model = Seq2SeqTransformer(
        vocab_size=100,
        d_model=64,
        num_layers=2,
        num_heads=4,
        d_ff=256,
        dropout=0.0
    )
    
    # CrossEntropyLoss ignoring padding token 0
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    
    model.train()
    
    # Train for 150 steps
    losses = []
    for step in range(150):
        optimizer.zero_grad()
        
        # Forward pass
        out_dict = model(
            src,
            dec_input,
            src_mask,
            tgt_mask
        )
        logits = out_dict["logits"]
        
        # Shape transformations for Loss function
        # logits: (B, T-1, vocab_size) -> (B*(T-1), vocab_size)
        # labels: (B, T-1) -> B*(T-1)
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1)
        )
        
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if (step + 1) % 25 == 0 or step == 0:
            print(f"   Step {step+1:3d} | Loss: {loss.item():.4f}")
            
    # Check that final loss is very close to 0 (at least below 0.1)
    final_loss = losses[-1]
    print(f"\nFinal Loss: {final_loss:.4f}")
    assert final_loss < 0.1, f"Model failed to overfit tiny dataset. Final loss: {final_loss}"
    print("PASS: Tiny Overfit Test")
    print("=" * 60)

if __name__ == "__main__":
    test_overfit()
