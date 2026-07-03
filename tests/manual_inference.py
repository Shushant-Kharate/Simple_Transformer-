import os
import sys
import torch
from pathlib import Path

# Windows Python 3.8+ DLL search path fix for ROOT
if os.name == 'nt' and hasattr(os, 'add_dll_directory'):
    os.add_dll_directory(r"C:\root\bin")

# Append ROOT python paths to the end of sys.path to avoid shadowing standard library modules
if r"C:\root\bin" not in sys.path:
    sys.path.append(r"C:\root\bin")
if r"C:\root\bin\cppyy" not in sys.path:
    sys.path.append(r"C:\root\bin\cppyy")

from src.model.transformer import Seq2SeqTransformer
from src.training.checkpoint import load_checkpoint
from src.inference.greedy_decode import greedy_decode, decode_to_text
from tokenizers import Tokenizer

def run_test(model, tokenizer, sentence: str, device: str) -> None:
    # Tokenize sentence
    sos_id = tokenizer.token_to_id("<SOS>")
    eos_id = tokenizer.token_to_id("<EOS>")
    
    encoding = tokenizer.encode(sentence)
    src_ids = [sos_id] + encoding.ids + [eos_id]
    src_tensor = torch.tensor(src_ids, dtype=torch.long).unsqueeze(0).to(device)
    
    # Run greedy decode
    pred_ids = greedy_decode(
        model=model,
        src=src_tensor,
        tokenizer=tokenizer,
        max_len=50,
        device=device
    )
    
    reconstructed = decode_to_text(pred_ids, tokenizer)
    print(f"Input Shuffled  : '{sentence}'")
    print(f"Reconstructed   : '{reconstructed}'")
    print("-" * 50)

def main():
    print("=" * 60)
    print("MODEL MANUAL INFERENCE TEST")
    print("=" * 60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load tokenizer
    tokenizer_path = "data/tokenizer/bpe_tokenizer.json"
    tokenizer = Tokenizer.from_file(tokenizer_path)
    
    # Instantiate the same model structure
    model = Seq2SeqTransformer(
        vocab_size=8000,
        d_model=256,
        num_layers=4,
        num_heads=8,
        d_ff=1024,
        dropout=0.1
    ).to(device)
    
    # Load checkpoint 4 (best epoch)
    checkpoint_path = "checkpoints/epoch_4.pt"
    print(f"Loading checkpoint from: {checkpoint_path}...")
    load_checkpoint(checkpoint_path, model, device=device)
    model.eval()
    print("Checkpoint loaded successfully.\n")
    
    # Custom test cases
    test_cases = [
        "park children the in playing are",
        "reading she is book a",
        "the cat on mat sat the",
        "football friends playing are my"
    ]
    
    for case in test_cases:
        run_test(model, tokenizer, case, device)
        
    print("=" * 60)

if __name__ == "__main__":
    main()
