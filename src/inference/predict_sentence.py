import os
import sys
import torch
import re
from pathlib import Path

# Windows Python 3.8+ DLL search path fix for ROOT
if os.name == 'nt' and hasattr(os, 'add_dll_directory'):
    os.add_dll_directory(r"C:\root\bin")

# Append ROOT python paths to the end of sys.path to avoid shadowing standard library modules
if r"C:\root\bin" not in sys.path:
    sys.path.append(r"C:\root\bin")
if r"C:\root\bin\cppyy" not in sys.path:
    sys.path.append(r"C:\root\bin\cppyy")

from src.inference.load_model import load_trained_model
from src.inference.greedy_decode import greedy_decode, decode_to_text

# Global variables to cache model components for fast consecutive calls
_MODEL = None
_TOKENIZER = None
_DEVICE = None

def get_prediction_components():
    """Load model, tokenizer, and device once and cache them."""
    global _MODEL, _TOKENIZER, _DEVICE
    if _MODEL is None:
        _MODEL, _TOKENIZER, _DEVICE = load_trained_model()
    return _MODEL, _TOKENIZER, _DEVICE

def clean_output_sentence(text: str) -> str:
    """Format and clean up raw reconstructed text for deployment output."""
    # Strip whitespace
    text = text.strip()
    
    # Capitalize first letter
    if len(text) > 0:
        text = text[0].upper() + text[1:]
        
    # Standardize space around punctuation
    text = re.sub(r"\s+([.,!?;:])", r"\1", text) # no space before punctuation
    text = re.sub(r"([\"'])\s+(.*?)\s+([\"'])", r"\1\2\3", text) # close quote spaces
    
    # Ensure there's a period at the end if not present
    if len(text) > 0 and text[-1] not in ".!?":
        text += "."
        
    return text

def predict_sentence(shuffled_sentence: str) -> str:
    """Reconstruct a shuffled sentence using the trained Transformer model."""
    model, tokenizer, device = get_prediction_components()
    
    # Tokenize input
    sos_id = tokenizer.token_to_id("<SOS>")
    eos_id = tokenizer.token_to_id("<EOS>")
    encoding = tokenizer.encode(shuffled_sentence)
    
    # Add special tokens
    src_ids = [sos_id] + encoding.ids + [eos_id]
    src_tensor = torch.tensor(src_ids, dtype=torch.long).unsqueeze(0).to(device)
    
    # Greedy decoding
    pred_ids = greedy_decode(
        model=model,
        src=src_tensor,
        tokenizer=tokenizer,
        max_len=50,
        device=device
    )
    
    # Convert token IDs to text
    raw_text = decode_to_text(pred_ids, tokenizer)
    
    # Clean and format output
    cleaned_text = clean_output_sentence(raw_text)
    return cleaned_text

if __name__ == "__main__":
    print("=" * 60)
    print("TRANSFORMER INFERENCE RUNNER")
    print("=" * 60)
    
    # Check if a sentence was passed via CLI
    if len(sys.argv) > 1:
        shuffled = " ".join(sys.argv[1:])
        print(f"Input Shuffled: '{shuffled}'")
        try:
            reconstructed = predict_sentence(shuffled)
            print(f"Reconstructed : '{reconstructed}'")
        except Exception as e:
            print(f"Prediction failed: {e}")
    else:
        # Prompt mode
        print("No input provided via command line. Running demo cases:")
        demo_cases = [
            "reading she is book a",
            "park children the in playing are",
            "football friends playing are my",
            "the cat on mat sat the"
        ]
        for s in demo_cases:
            try:
                out = predict_sentence(s)
                print(f"\nShuffled      : '{s}'")
                print(f"Reconstructed : '{out}'")
            except Exception as e:
                print(f"Prediction failed for '{s}': {e}")
                
    print("=" * 60)
