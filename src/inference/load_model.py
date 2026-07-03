import os
import sys
import yaml
import torch
from pathlib import Path
from tokenizers import Tokenizer

# Windows Python 3.8+ DLL search path fix for ROOT
if os.name == 'nt' and hasattr(os, 'add_dll_directory'):
    os.add_dll_directory(r"C:\root\bin")

# Append ROOT python paths to the end of sys.path to avoid shadowing standard library modules
if r"C:\root\bin" not in sys.path:
    sys.path.append(r"C:\root\bin")
if r"C:\root\bin\cppyy" not in sys.path:
    sys.path.append(r"C:\root\bin\cppyy")

from src.model.transformer import Seq2SeqTransformer
from src.inference.greedy_decode import greedy_decode, decode_to_text

def load_trained_model(deployment_dir: str = "deployment"):
    """Load model, tokenizer, and device from the deployment directory."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Paths
    config_path = Path(deployment_dir) / "config.yaml"
    tokenizer_path = Path(deployment_dir) / "tokenizer.json"
    model_path = Path(deployment_dir) / "final_model.pt"
    
    # Load config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    # Load tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    
    # Build model
    model = Seq2SeqTransformer(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        d_ff=config["d_ff"],
        dropout=config.get("dropout", 0.1)
    ).to(device)
    
    # Load weights
    checkpoint = torch.load(str(model_path), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    return model, tokenizer, device

if __name__ == "__main__":
    print("=" * 60)
    print("VERIFYING MODEL LOADING & INFERENCE")
    print("=" * 60)
    
    try:
        model, tokenizer, device = load_trained_model()
        print("Model Loaded successfully!")
        print(f"Device: {device}")
        print(f"Vocab Size: {tokenizer.get_vocab_size()}")
        
        # Test sentence reconstruction
        sentence = "reading she is book a"
        print(f"\nTest sentence: '{sentence}'")
        
        sos_id = tokenizer.token_to_id("<SOS>")
        eos_id = tokenizer.token_to_id("<EOS>")
        encoding = tokenizer.encode(sentence)
        src_ids = [sos_id] + encoding.ids + [eos_id]
        
        src_tensor = torch.tensor(src_ids, dtype=torch.long).unsqueeze(0).to(device)
        
        pred_ids = greedy_decode(
            model=model,
            src=src_tensor,
            tokenizer=tokenizer,
            max_len=50,
            device=device
        )
        
        reconstructed = decode_to_text(pred_ids, tokenizer)
        print(f"Reconstructed: '{reconstructed}'")
        
    except Exception as e:
        print(f"Failed to load or test model: {e}")
        print("Note: This is expected if the 'deployment/' files have not been copied yet.")
    
    print("=" * 60)
