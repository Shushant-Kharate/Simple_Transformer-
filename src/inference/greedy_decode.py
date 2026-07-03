import torch
from tokenizers import Tokenizer

from src.model.masks import (
    create_padding_mask,
    create_decoder_mask,
)

def greedy_decode(
    model: torch.nn.Module,
    src: torch.Tensor,
    tokenizer: Tokenizer,
    max_len: int = 50,
    device: str = "cpu"
) -> torch.Tensor:
    """
    Generate output sequence using greedy decoding.
    
    Args:
        model: Seq2SeqTransformer model
        src: Source sequence tensor of shape (1, S) or (S,)
        tokenizer: Tokenizer object
        max_len: Maximum length of the generated sequence
        device: Device to run the model on
        
    Returns:
        One-dimensional tensor containing generated token IDs
    """
    model.eval()
    
    # Ensure src has batch dimension (1, S)
    if src.dim() == 1:
        src = src.unsqueeze(0)
    src = src.to(device)
    
    with torch.no_grad():
        pad_id = tokenizer.token_to_id("<PAD>")
        src_mask = create_padding_mask(src, pad_id).to(device)
        
        # 1. Encode once
        encoder_output, _ = model.encoder(src, src_mask)
        
        # 2. Initialize target sequence with <SOS>
        sos_id = tokenizer.token_to_id("<SOS>")
        eos_id = tokenizer.token_to_id("<EOS>")
        
        generated = torch.tensor([[sos_id]], device=device, dtype=torch.long)
        
        # 3. Autoregressive decoding loop
        for _ in range(max_len):
            tgt_mask = create_decoder_mask(generated, pad_id).to(device)
            
            # Run decoder
            decoder_output, _, _ = model.decoder(
                generated,
                encoder_output,
                tgt_mask,
                src_mask
            )
            
            # Project to vocabulary logits
            logits = model.output_projection(decoder_output)
            
            # Select argmax for the last token position
            next_token = torch.argmax(logits[:, -1, :], dim=-1)
            
            # Append next token
            generated = torch.cat(
                [generated, next_token.unsqueeze(1)],
                dim=1
            )
            
            # Stop if <EOS> is generated
            if next_token.item() == eos_id:
                break
                
    return generated.squeeze(0)


def decode_to_text(
    token_ids: torch.Tensor,
    tokenizer: Tokenizer
) -> str:
    """
    Convert a sequence of token IDs back to a text string, removing special tokens.
    
    Args:
        token_ids: Tensor or list of token IDs
        tokenizer: Tokenizer object
        
    Returns:
        Clean decoded text string
    """
    if isinstance(token_ids, torch.Tensor):
        if token_ids.dim() > 1:
            token_ids = token_ids.squeeze()
        if token_ids.dim() == 0:
            token_ids = [token_ids.item()]
        else:
            token_ids = token_ids.tolist()
            
    # Flatten nested lists if present
    if isinstance(token_ids, list) and len(token_ids) > 0 and isinstance(token_ids[0], list):
        token_ids = [item for sublist in token_ids for item in sublist]
        
    sos_id = tokenizer.token_to_id("<SOS>")
    eos_id = tokenizer.token_to_id("<EOS>")
    pad_id = tokenizer.token_to_id("<PAD>")
    
    # Filter out special tokens
    filtered_ids = [tid for tid in token_ids if tid not in (sos_id, eos_id, pad_id)]
    
    # Decode to text
    return tokenizer.decode(filtered_ids)


if __name__ == "__main__":
    # Verification script
    print("=" * 60)
    print("GREEDY DECODING VERIFICATION")
    print("=" * 60)
    
    from src.data.dataset import SentenceReconstructionDataset
    from src.model.transformer import Seq2SeqTransformer
    from src.training.loss import compute_loss
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # 1. Load dataset and tokenizer
    print("\n1. Loading dataset...")
    dataset = SentenceReconstructionDataset(
        jsonl_path="data/processed/train.jsonl",
        tokenizer_path="data/tokenizer/bpe_tokenizer.json"
    )
    tokenizer = dataset.tokenizer
    
    # Get a single sample for overfitting
    sample = dataset[0]
    src = sample["src_ids"].unsqueeze(0).to(device)  # (1, S)
    tgt = sample["tgt_ids"].unsqueeze(0).to(device)  # (1, T)
    
    target_text = decode_to_text(tgt, tokenizer)
    print(f"   Target text: '{target_text}'")
    
    # Slices for Teacher Forcing during training
    tgt_input = tgt[:, :-1]
    tgt_output = tgt[:, 1:]
    
    # 2. Create small model and optimizer
    print("\n2. Instantiating model and optimizer...")
    model = Seq2SeqTransformer(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=64,
        num_layers=2,
        num_heads=4,
        d_ff=256
    ).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    # 3. Train (overfit) on this single sentence for 200 steps
    print("3. Overfitting on the single sentence (200 steps)...")
    model.train()
    
    pad_id = dataset.pad_id
    src_mask = create_padding_mask(src, pad_id).to(device)
    tgt_mask = create_decoder_mask(tgt_input, pad_id).to(device)
    
    for step in range(200):
        optimizer.zero_grad()
        out = model(src, tgt_input, src_mask, tgt_mask)
        loss = compute_loss(out["logits"], tgt_output, pad_id)
        loss.backward()
        optimizer.step()
        
        if (step + 1) % 50 == 0:
            print(f"   Step {step + 1:3d} | Loss: {loss.item():.4f}")
            
    # 4. Perform Greedy Decoding
    print("\n4. Performing greedy decoding...")
    generated_ids = greedy_decode(
        model=model,
        src=src,
        tokenizer=tokenizer,
        max_len=50,
        device=device
    )
    
    predicted_text = decode_to_text(generated_ids, tokenizer)
    print(f"   Decoded prediction: '{predicted_text}'")
    
    # 5. Verify match
    print("\n5. Checking matching condition...")
    print(f"   Match status: {predicted_text == target_text}")
    assert predicted_text == target_text, "Decoder did not overfit correctly to target text!"
    print("   Greedy decoding verification passed!")
    
    print("\n" + "=" * 60)
    print("GREEDY DECODING VERIFICATION COMPLETE")
    print("=" * 60)
