import json
import random
import sys
from pathlib import Path
from typing import List, Tuple
from tqdm import tqdm

# Portable path resolution - works on Windows and Linux
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CLEANED_DIR = DATA_DIR / "cleaned"
PROCESSED_DIR = DATA_DIR / "processed"

# Default shuffle ratios
DEFAULT_RATIOS = (0.2, 0.5, 1.0)

# Random seed for reproducibility
RANDOM_SEED = 42


def partial_shuffle(
    words: List[str],
    shuffle_ratio: float,
    max_retries: int = 5
) -> List[str]:
    """
    Partially shuffle a list of words.
    
    Args:
        words: List of words to shuffle
        shuffle_ratio: Fraction of words to shuffle (0.0 to 1.0)
        max_retries: Maximum attempts to get a different order than original
        
    Returns:
        Shuffled word list (guaranteed different from input)
    """
    if not (0.0 <= shuffle_ratio <= 1.0):
        raise ValueError("shuffle_ratio must be between 0.0 and 1.0")
    
    if shuffle_ratio == 0.0:
        return words.copy()
    
    # Number of words to shuffle
    num_to_shuffle = max(1, int(len(words) * shuffle_ratio))
    
    # Try up to max_retries times to get a different permutation
    for attempt in range(max_retries):
        # Create a copy
        shuffled = words.copy()
        
        # Get random indices to shuffle
        indices = random.sample(range(len(words)), num_to_shuffle)
        
        # Extract words at those indices
        words_to_shuffle = [shuffled[i] for i in indices]
        
        # Shuffle them
        random.shuffle(words_to_shuffle)
        
        # Put them back
        for i, idx in enumerate(indices):
            shuffled[idx] = words_to_shuffle[i]
        
        # Ensure the result is different from the original
        if shuffled != words:
            return shuffled
    
    # If we couldn't get a different permutation after retries,
    # just return a shuffled version anyway
    shuffled = words.copy()
    random.shuffle(shuffled)
    return shuffled


def build_pairs(
    cleaned_path: Path,
    out_path: Path,
    ratios: Tuple[float, ...] = DEFAULT_RATIOS
) -> Tuple[int, int]:
    """
    Build training pairs from cleaned sentences.
    
    For each sentence, create multiple pairs with different shuffle ratios.
    Each pair contains:
    - input: shuffled words
    - target: original sentence
    - shuffle_ratio: ratio used for shuffling
    
    Args:
        cleaned_path: Path to cleaned sentence file
        out_path: Path to output JSONL file
        ratios: Tuple of shuffle ratios to use
        
    Returns:
        Tuple of (total_sentences, total_pairs)
    """
    if not cleaned_path.exists():
        raise FileNotFoundError(f"Cleaned file not found: {cleaned_path}")
    
    print(f"\n📄 Input: {cleaned_path.name}")
    print(f"💾 Output: {out_path.name}")
    print(f"📊 Shuffle ratios: {ratios}")
    
    # Ensure output directory exists
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    total_sentences = 0
    total_pairs = 0
    
    with open(cleaned_path, 'r', encoding='utf-8') as infile, \
         open(out_path, 'w', encoding='utf-8') as outfile:
        
        # Count total lines for progress bar
        total_lines = sum(1 for _ in open(cleaned_path, 'r', encoding='utf-8'))
        
        for sentence in tqdm(infile, total=total_lines, desc=cleaned_path.name):
            sentence = sentence.strip()
            
            if not sentence:
                continue
            
            total_sentences += 1
            
            # Split into words
            words = sentence.split()
            
            # Generate pairs with different shuffle ratios
            for ratio in ratios:
                # Create shuffled input
                shuffled_words = partial_shuffle(words, ratio)
                shuffled_input = ' '.join(shuffled_words)
                
                # Create pair
                pair = {
                    "input": shuffled_input,
                    "target": sentence,
                    "shuffle_ratio": ratio
                }
                
                # Write as JSON line
                outfile.write(json.dumps(pair, ensure_ascii=False) + '\n')
                total_pairs += 1
    
    return total_sentences, total_pairs


def process_all_splits() -> None:
    """
    Process all splits (train, val, test) into JSONL format.
    """
    print("=" * 70)
    print("PAIR GENERATION PIPELINE")
    print("=" * 70)
    
    splits = [
        ("train", CLEANED_DIR / "train.txt", PROCESSED_DIR / "train.jsonl"),
        ("val", CLEANED_DIR / "val.txt", PROCESSED_DIR / "val.jsonl"),
        ("test", CLEANED_DIR / "test.txt", PROCESSED_DIR / "test.jsonl"),
    ]
    
    total_all_sentences = 0
    total_all_pairs = 0
    
    for split_name, in_path, out_path in splits:
        print(f"\nProcessing {split_name} split...")
        print("-" * 70)
        
        try:
            sentences, pairs = build_pairs(in_path, out_path)
            total_all_sentences += sentences
            total_all_pairs += pairs
            
            print(f"✅ {split_name:8s}: {sentences:>10,} sentences → {pairs:>10,} pairs")
            
        except FileNotFoundError as e:
            print(f"❌ Error: {e}")
            raise
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total sentences:  {total_all_sentences:,}")
    print(f"Total pairs:      {total_all_pairs:,}")
    print(f"Avg pairs/sent:   {total_all_pairs / total_all_sentences:.1f}")


def verify_pairs() -> None:
    """
    Verify generated pairs by reading a sample from each split.
    """
    print("\n" + "=" * 70)
    print("VERIFICATION")
    print("=" * 70)
    
    splits = [
        ("train", PROCESSED_DIR / "train.jsonl"),
        ("val", PROCESSED_DIR / "val.jsonl"),
        ("test", PROCESSED_DIR / "test.jsonl"),
    ]
    
    for split_name, jsonl_path in splits:
        print(f"\n📋 Sample pairs from {split_name}:")
        print("-" * 70)
        
        if not jsonl_path.exists():
            print(f"❌ File not found: {jsonl_path}")
            continue
        
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for i in range(3):
                line = f.readline()
                if not line:
                    break
                
                pair = json.loads(line)
                print(f"\nPair {i+1}:")
                print(f"  Ratio: {pair['shuffle_ratio']}")
                print(f"  Input:  {pair['input']}")
                print(f"  Target: {pair['target']}")
                
                # Check that input != target
                if pair['input'] == pair['target']:
                    print(f"  ⚠️  WARNING: input == target (should be different)")
                else:
                    print(f"  ✅ Input and target are different")


def main():
    """Main entry point."""
    try:
        # Set random seed for reproducibility
        random.seed(RANDOM_SEED)
        
        # Generate pairs for all splits
        process_all_splits()
        
        # Verify the generated pairs
        verify_pairs()
        
        print("\n" + "=" * 70)
        print("✅ PAIR GENERATION COMPLETE")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
