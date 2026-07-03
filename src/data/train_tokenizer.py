from pathlib import Path
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer
import sys

# Portable path resolution - works on Windows and Linux
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CLEANED_DIR = DATA_DIR / "cleaned"
TOKENIZER_DIR = DATA_DIR / "tokenizer"

# Special tokens
SPECIAL_TOKENS = [
    "<PAD>",
    "<SOS>",
    "<EOS>",
    "<UNK>",
]

# Tokenizer configuration
VOCAB_SIZE = 8000


def train_tokenizer() -> Tokenizer:
    """
    Train a BPE tokenizer on cleaned sentences.
    
    Returns:
        Tokenizer: Trained BPE tokenizer
    """
    print("=" * 60)
    print("TOKENIZER TRAINING")
    print("=" * 60)
    
    # Verify input file exists
    train_file = CLEANED_DIR / "train.txt"
    if not train_file.exists():
        raise FileNotFoundError(f"Training data not found: {train_file}")
    
    print(f"\n📄 Training data: {train_file}")
    print(f"📁 Project root: {PROJECT_ROOT}")
    
    # Create tokenizer with BPE model
    tokenizer = Tokenizer(BPE(unk_token="<UNK>"))
    
    # Set pre-tokenizer (split on whitespace)
    tokenizer.pre_tokenizer = Whitespace()
    
    # Create trainer
    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,  # Minimum frequency for a token to be included
    )
    
    # Train on the cleaned sentences
    print(f"\n⚙️  Training BPE tokenizer...")
    print(f"   Vocab size: {VOCAB_SIZE}")
    print(f"   Special tokens: {SPECIAL_TOKENS}")
    
    tokenizer.train(
        files=[str(train_file)],
        trainer=trainer
    )
    
    print(f"✅ Training complete!")
    
    return tokenizer


def verify_tokenizer(tokenizer: Tokenizer) -> None:
    """
    Verify tokenizer functionality and special token IDs.
    
    Args:
        tokenizer: Trained tokenizer to verify
    """
    print("\n" + "=" * 60)
    print("TOKENIZER VERIFICATION")
    print("=" * 60)
    
    # Check vocab size
    vocab_size = tokenizer.get_vocab_size()
    print(f"\n📊 Vocabulary size: {vocab_size}")
    
    # Check special tokens
    print(f"\n🏷️  Special token IDs:")
    for token in SPECIAL_TOKENS:
        token_id = tokenizer.token_to_id(token)
        print(f"   {token:8s} → {token_id}")
    
    # Test encoding
    test_sentence = "the cat sat on the mat"
    encoded = tokenizer.encode(test_sentence)
    print(f"\n🔤 Test encoding: '{test_sentence}'")
    print(f"   Token IDs: {encoded.ids}")
    print(f"   Tokens: {encoded.tokens}")
    
    # Verify all special tokens have the expected IDs
    pad_id = tokenizer.token_to_id("<PAD>")
    sos_id = tokenizer.token_to_id("<SOS>")
    eos_id = tokenizer.token_to_id("<EOS>")
    unk_id = tokenizer.token_to_id("<UNK>")
    
    expected_ids = {0: pad_id, 1: sos_id, 2: eos_id, 3: unk_id}
    all_correct = all(expected_ids[i] == i for i in range(4))
    
    if all_correct:
        print(f"\n✅ All special token IDs are correct!")
    else:
        print(f"\n⚠️  Warning: Special token IDs may not be as expected")
        print(f"   Expected: PAD=0, SOS=1, EOS=2, UNK=3")


def save_tokenizer(tokenizer: Tokenizer) -> Path:
    """
    Save tokenizer to file.
    
    Args:
        tokenizer: Trained tokenizer to save
        
    Returns:
        Path: Path to saved tokenizer file
    """
    # Create tokenizer directory if it doesn't exist
    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    
    output_path = TOKENIZER_DIR / "bpe_tokenizer.json"
    
    print(f"\n💾 Saving tokenizer to: {output_path}")
    tokenizer.save(str(output_path))
    
    print(f"✅ Tokenizer saved successfully!")
    
    return output_path


def main():
    """Main entry point for tokenizer training."""
    try:
        # Train tokenizer
        tokenizer = train_tokenizer()
        
        # Verify tokenizer
        verify_tokenizer(tokenizer)
        
        # Save tokenizer
        save_tokenizer(tokenizer)
        
        print("\n" + "=" * 60)
        print("✅ TOKENIZER TRAINING COMPLETE")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
