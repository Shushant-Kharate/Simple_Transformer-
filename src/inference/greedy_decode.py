import math
import torch
from tokenizers import Tokenizer

from src.model.masks import (
    create_padding_mask,
    create_decoder_mask,
)


def _violates_no_repeat_ngram(
    generated_ids,
    candidate_token,
    ngram_size,
):
    """
    Returns True if adding candidate_token would create
    an n-gram that already exists.
    """
    if ngram_size <= 0:
        return False

    if len(generated_ids) < ngram_size - 1:
        return False

    prefix = (
        generated_ids[-(ngram_size - 1):]
        if ngram_size > 1
        else []
    )

    new_ngram = tuple(prefix + [candidate_token])

    for i in range(
        len(generated_ids) - ngram_size + 1
    ):
        existing_ngram = tuple(
            generated_ids[i:i + ngram_size]
        )

        if existing_ngram == new_ngram:
            return True

    return False


def greedy_decode(
    model: torch.nn.Module,
    src: torch.Tensor,
    tokenizer: Tokenizer,
    max_len: int = 50,
    device: str = "cpu",
    min_len: int = None,
    min_len_ratio: float = 0.6,
    no_repeat_ngram_size: int = 3,
):
    """
    Improved greedy decoding for sentence reconstruction.

    Features:
    ----------
    1. Minimum-length constraint
    2. No-repeat n-gram blocking
    3. Single encoder pass
    """

    model.eval()

    if src.dim() == 1:
        src = src.unsqueeze(0)

    src = src.to(device)

    pad_id = tokenizer.token_to_id("<PAD>")
    sos_id = tokenizer.token_to_id("<SOS>")
    eos_id = tokenizer.token_to_id("<EOS>")

    with torch.no_grad():

        # ----------------------------------------
        # Source mask
        # ----------------------------------------
        src_mask = create_padding_mask(
            src,
            pad_id,
        ).to(device)

        # ----------------------------------------
        # Derive minimum length
        # ----------------------------------------
        if min_len is None:
            src_len = int(
                (src[0] != pad_id)
                .sum()
                .item()
            )

            # remove SOS/EOS
            src_words = max(src_len - 2, 1)

            min_len = max(
                1,
                math.ceil(
                    src_words * min_len_ratio
                ),
            )

        # ----------------------------------------
        # Encode once
        # ----------------------------------------
        encoder_output = model.encoder(
            src,
            src_mask,
        )

        # Some implementations return:
        # encoder_output, attention_weights
        if isinstance(encoder_output, tuple):
            encoder_output = encoder_output[0]

        # ----------------------------------------
        # Start generation
        # ----------------------------------------
        generated = torch.tensor(
            [[sos_id]],
            dtype=torch.long,
            device=device,
        )

        # ----------------------------------------
        # Autoregressive loop
        # ----------------------------------------
        for step in range(max_len):

            tgt_mask = create_decoder_mask(
                generated,
                pad_id,
            ).to(device)

            decoder_output = model.decoder(
                generated,
                encoder_output,
                tgt_mask,
                src_mask,
            )

            if isinstance(
                decoder_output,
                tuple,
            ):
                decoder_output = decoder_output[0]

            # ----------------------------------------
            # Projection to vocabulary
            # ----------------------------------------
            if hasattr(
                model,
                "output_projection",
            ):
                logits = model.output_projection(
                    decoder_output
                )[:, -1, :]

            elif hasattr(model, "generator"):
                logits = model.generator(
                    decoder_output
                )[:, -1, :]

            else:
                raise AttributeError(
                    "Model does not have "
                    "'output_projection' "
                    "or 'generator'."
                )

            # ----------------------------------------
            # Prevent early EOS
            # ----------------------------------------
            if step < min_len:
                logits[:, eos_id] = float("-inf")

            # ----------------------------------------
            # No-repeat n-gram blocking
            # ----------------------------------------
            if no_repeat_ngram_size > 0:

                current_ids = (
                    generated[0]
                    .tolist()
                )

                top_k = min(
                    20,
                    logits.size(-1),
                )

                candidates = torch.topk(
                    logits,
                    top_k,
                    dim=-1,
                ).indices[0].tolist()

                next_token = None

                for token_id in candidates:
                    if not _violates_no_repeat_ngram(
                        current_ids,
                        token_id,
                        no_repeat_ngram_size,
                    ):
                        next_token = token_id
                        break

                if next_token is None:
                    next_token = torch.argmax(
                        logits,
                        dim=-1,
                    ).item()

            else:
                next_token = torch.argmax(
                    logits,
                    dim=-1,
                ).item()

            # ----------------------------------------
            # Append token
            # ----------------------------------------
            next_token = torch.tensor(
                [[next_token]],
                device=device,
            )

            generated = torch.cat(
                [
                    generated,
                    next_token,
                ],
                dim=1,
            )

            # ----------------------------------------
            # Stop at EOS
            # ----------------------------------------
            if next_token.item() == eos_id:
                break

    return generated.squeeze(0)


def decode_to_text(
    token_ids,
    tokenizer: Tokenizer,
):
    """
    Convert token ids into clean text.
    """

    if isinstance(
        token_ids,
        torch.Tensor,
    ):
        token_ids = (
            token_ids
            .detach()
            .cpu()
            .view(-1)
            .tolist()
        )

    sos_id = tokenizer.token_to_id("<SOS>")
    eos_id = tokenizer.token_to_id("<EOS>")
    pad_id = tokenizer.token_to_id("<PAD>")

    filtered_ids = [
        t
        for t in token_ids
        if t not in (
            sos_id,
            eos_id,
            pad_id,
        )
    ]

    text = tokenizer.decode(
        filtered_ids,
        skip_special_tokens=True,
    )

    text = " ".join(text.split())

    return text.strip()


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
