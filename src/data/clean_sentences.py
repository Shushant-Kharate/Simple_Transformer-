import re
import unicodedata
import nltk
from pathlib import Path
from tqdm import tqdm

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')


def normalize_text(text: str) -> str:
    """
    Normalize text by:
    1. Unicode normalization (NFKC)
    2. Remove citation markers [1], [12], [123], etc.
    3. Remove Wikipedia section headers (=, ==, ===)
    4. Collapse multiple spaces
    5. Strip leading/trailing whitespace
    """
    # Unicode normalization
    text = unicodedata.normalize("NFKC", text)
    
    # Remove citation markers [1], [12], [123], etc.
    text = re.sub(r'\[\d+\]', '', text)
    
    # Remove Wikipedia section headers (=, ==, ===, etc.)
    text = re.sub(r'^=+\s*.*?\s*=+$', '', text, flags=re.MULTILINE)
    
    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text


def is_valid_sentence(sentence: str) -> bool:
    """
    Check if a sentence is valid based on:
    1. Word count: 5 <= words <= 30
    2. ASCII encoding after normalization
    3. Not empty or pure punctuation
    4. No extremely long tokens (> 40 chars)
    """
    # Strip whitespace
    sentence = sentence.strip()
    
    # Reject empty
    if not sentence:
        return False
    
    # Split into words
    words = sentence.split()
    
    # Check word count
    if not (5 <= len(words) <= 30):
        return False
    
    # Check for pure punctuation
    if all(not char.isalnum() for char in sentence):
        return False
    
    # Check ASCII encoding
    try:
        sentence.encode("ascii")
    except UnicodeEncodeError:
        return False
    
    # Reject sentences with extremely long tokens (likely garbage)
    if max(len(word) for word in words) > 40:
        return False
    
    return True


def extract_sentences(raw_text: str) -> list[str]:
    """
    Extract clean sentences from raw text:
    1. Use nltk.sent_tokenize
    2. Normalize each sentence
    3. Filter with is_valid_sentence
    4. Deduplicate while preserving order
    """
    # Tokenize into sentences
    sentences = nltk.sent_tokenize(raw_text)
    
    # Normalize and filter
    clean_sentences = []
    seen = set()
    
    for sentence in sentences:
        # Normalize
        normalized = normalize_text(sentence)
        
        # Validate
        if is_valid_sentence(normalized):
            # Deduplicate while preserving order
            if normalized not in seen:
                clean_sentences.append(normalized)
                seen.add(normalized)
    
    return clean_sentences


def process_file(input_path: str, output_path: str) -> None:
    """
    Process a single file:
    1. Read raw text
    2. Extract clean sentences
    3. Write output (one sentence per line)
    4. Print statistics
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    
    print(f"\nProcessing: {input_path.name}")
    print("-" * 50)
    
    # Read raw text
    with open(input_path, 'r', encoding='utf-8') as f:
        raw_text = f.read()
    
    # Count raw sentences (before processing)
    raw_sentences = nltk.sent_tokenize(raw_text)
    raw_count = len(raw_sentences)
    
    # Extract clean sentences
    clean_sentences = extract_sentences(raw_text)
    clean_count = len(clean_sentences)
    removed_count = raw_count - clean_count
    
    # Write output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for sentence in clean_sentences:
            f.write(sentence + '\n')
    
    # Print statistics
    print(f"Raw sentences:   {raw_count:,}")
    print(f"Clean sentences: {clean_count:,}")
    print(f"Removed:         {removed_count:,} ({100 * removed_count / raw_count:.1f}%)")
    print(f"Output:          {output_path}")


def main():
    """
    Process all splits: train, val, test
    """
    splits = [
        ("train", "data/raw/wikitext-103/train.raw.txt", "data/cleaned/train.txt"),
        ("val", "data/raw/wikitext-103/val.raw.txt", "data/cleaned/val.txt"),
        ("test", "data/raw/wikitext-103/test.raw.txt", "data/cleaned/test.txt"),
    ]
    
    print("=" * 50)
    print("SENTENCE CLEANING PIPELINE")
    print("=" * 50)
    
    for split_name, input_path, output_path in splits:
        process_file(input_path, output_path)
    
    print("\n" + "=" * 50)
    print("CLEANING COMPLETE")
    print("=" * 50)


if __name__ == "__main__":
    main()
