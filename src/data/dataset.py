import json
import torch
from pathlib import Path
from typing import Dict, List, Optional
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer

# Portable path resolution - works on Windows and Linux
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
TOKENIZER_DIR = DATA_DIR / "tokenizer"


class SentenceReconstructionDataset(Dataset):
    """
    Lazy-loading dataset for sentence reconstruction.
    
    Reads JSONL files line-by-line without loading all examples into memory.
    Uses file offsets for efficient random access.
    
    Each example:
    - input: shuffled words
    - target: original sentence
    - shuffle_ratio: ratio used for shuffling (0.2, 0.5, or 1.0)
    """
    
    def __init__(
        self,
        jsonl_path: str,
        tokenizer_path: str,
        max_seq_len: int = 512
    ):
        """
        Initialize dataset.
        
        Args:
            jsonl_path: Path to JSONL file
            tokenizer_path: Path to tokenizer JSON
            max_seq_len: Maximum sequence length (for safety)
        """
        self.jsonl_path = Path(jsonl_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.max_seq_len = max_seq_len
        
        # Load tokenizer
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        
        # Get special token IDs
        self.sos_id = self.tokenizer.token_to_id("<SOS>")
        self.eos_id = self.tokenizer.token_to_id("<EOS>")
        self.pad_id = self.tokenizer.token_to_id("<PAD>")
        self.unk_id = self.tokenizer.token_to_id("<UNK>")
        
        if not self.jsonl_path.exists():
            raise FileNotFoundError(f"JSONL file not found: {self.jsonl_path}")
        
        # Build file offsets for lazy loading
        self.offsets = self._build_offsets()
    
    def _build_offsets(self) -> List[int]:
        """
        Build list of byte offsets for each line in JSONL file.
        
        Returns:
            List of file offsets (bytes)
        """
        offsets = []
        with open(self.jsonl_path, 'rb') as f:
            offset = 0
            for line in f:
                offsets.append(offset)
                offset += len(line)
        return offsets
    
    def __len__(self) -> int:
        """Return number of examples."""
        return len(self.offsets)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get example at index.
        
        Args:
            idx: Example index
            
        Returns:
            Dict with:
            - src_ids: tokenized shuffled sentence
            - tgt_ids: tokenized original sentence
            - shuffle_ratio: ratio used
        """
        # Seek to offset and read line
        with open(self.jsonl_path, 'r', encoding='utf-8') as f:
            f.seek(self.offsets[idx])
            line = f.readline()
        
        # Parse JSON
        pair = json.loads(line)
        
        # Get input (shuffled) and target (original)
        input_text = pair["input"]
        target_text = pair["target"]
        shuffle_ratio = pair["shuffle_ratio"]
        
        # Tokenize input
        src_encoding = self.tokenizer.encode(input_text)
        src_ids = [self.sos_id] + src_encoding.ids + [self.eos_id]
        
        # Tokenize target
        tgt_encoding = self.tokenizer.encode(target_text)
        tgt_ids = [self.sos_id] + tgt_encoding.ids + [self.eos_id]
        
        # Convert to tensors
        src_tensor = torch.tensor(src_ids, dtype=torch.long)
        tgt_tensor = torch.tensor(tgt_ids, dtype=torch.long)
        
        return {
            "src_ids": src_tensor,
            "tgt_ids": tgt_tensor,
            "shuffle_ratio": float(shuffle_ratio),
        }


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Collate batch with dynamic padding.
    
    Args:
        batch: List of examples from dataset
        
    Returns:
        Dict with padded tensors:
        - src: [batch_size, max_src_len]
        - tgt: [batch_size, max_tgt_len]
        - src_mask: [batch_size, 1, max_src_len] (for attention)
        - tgt_mask: [batch_size, 1, max_tgt_len] (for attention)
        - shuffle_ratio: [batch_size]
    """
    # Get pad ID from first example (all examples have same tokenizer)
    pad_id = batch[0]["src_ids"].new_zeros(1).item()
    # Actually get it from the encoding if available, default to 0
    pad_id = 0  # PAD token ID is always 0 in BPE
    
    # Find max lengths in batch
    max_src_len = max(len(ex["src_ids"]) for ex in batch)
    max_tgt_len = max(len(ex["tgt_ids"]) for ex in batch)
    
    # Pad sequences
    batch_size = len(batch)
    src_padded = torch.full((batch_size, max_src_len), pad_id, dtype=torch.long)
    tgt_padded = torch.full((batch_size, max_tgt_len), pad_id, dtype=torch.long)
    
    # Copy data
    for i, ex in enumerate(batch):
        src_len = len(ex["src_ids"])
        tgt_len = len(ex["tgt_ids"])
        src_padded[i, :src_len] = ex["src_ids"]
        tgt_padded[i, :tgt_len] = ex["tgt_ids"]
    
    # Create masks (1 for real tokens, 0 for padding)
    src_mask = (src_padded != pad_id).unsqueeze(1).float()  # [batch, 1, max_src_len]
    tgt_mask = (tgt_padded != pad_id).unsqueeze(1).float()  # [batch, 1, max_tgt_len]
    
    # Gather shuffle ratios
    shuffle_ratios = torch.tensor(
        [ex["shuffle_ratio"] for ex in batch],
        dtype=torch.float
    )
    
    return {
        "src": src_padded,
        "tgt": tgt_padded,
        "src_mask": src_mask,
        "tgt_mask": tgt_mask,
        "shuffle_ratio": shuffle_ratios,
    }


def create_dataloaders(
    batch_size: int = 32,
    num_workers: int = 0,
    train_file: Optional[str] = None,
    val_file: Optional[str] = None,
    test_file: Optional[str] = None,
) -> tuple:
    """
    Create DataLoaders for train, val, and test splits.
    
    Args:
        batch_size: Batch size
        num_workers: Number of workers for data loading
        train_file: Path to train JSONL (default: data/processed/train.jsonl)
        val_file: Path to val JSONL (default: data/processed/val.jsonl)
        test_file: Path to test JSONL (default: data/processed/test.jsonl)
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Use defaults if not provided
    if train_file is None:
        train_file = str(PROCESSED_DIR / "train.jsonl")
    if val_file is None:
        val_file = str(PROCESSED_DIR / "val.jsonl")
    if test_file is None:
        test_file = str(PROCESSED_DIR / "test.jsonl")
    
    # Get tokenizer path
    tokenizer_file = str(TOKENIZER_DIR / "bpe_tokenizer.json")
    
    # Create datasets
    print("Creating datasets...")
    train_dataset = SentenceReconstructionDataset(train_file, tokenizer_file)
    val_dataset = SentenceReconstructionDataset(val_file, tokenizer_file)
    test_dataset = SentenceReconstructionDataset(test_file, tokenizer_file)
    
    print(f"Train: {len(train_dataset):,} examples")
    print(f"Val:   {len(val_dataset):,} examples")
    print(f"Test:  {len(test_dataset):,} examples")
    
    # Create loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    """Verification script."""
    print("=" * 70)
    print("DATASET VERIFICATION")
    print("=" * 70)
    
    # Create dataset
    print("\n1. Creating dataset...")
    dataset = SentenceReconstructionDataset(
        str(PROCESSED_DIR / "train.jsonl"),
        str(TOKENIZER_DIR / "bpe_tokenizer.json")
    )
    print(f"   Dataset size: {len(dataset):,}")
    
    # Get single example
    print("\n2. Getting single example...")
    example = dataset[0]
    print(f"   Source IDs shape: {example['src_ids'].shape}")
    print(f"   Target IDs shape: {example['tgt_ids'].shape}")
    print(f"   Shuffle ratio: {example['shuffle_ratio']}")
    print(f"   Source sample: {example['src_ids'][:10]}")
    print(f"   Target sample: {example['tgt_ids'][:10]}")
    
    # Create DataLoader
    print("\n3. Creating DataLoader...")
    loader = DataLoader(
        dataset,
        batch_size=4,
        collate_fn=collate_fn,
    )
    
    # Get batch
    print("\n4. Getting batch...")
    batch = next(iter(loader))
    print(f"   Batch source shape: {batch['src'].shape}")
    print(f"   Batch target shape: {batch['tgt'].shape}")
    print(f"   Batch src mask shape: {batch['src_mask'].shape}")
    print(f"   Batch tgt mask shape: {batch['tgt_mask'].shape}")
    print(f"   Shuffle ratios: {batch['shuffle_ratio']}")
    
    print("\n" + "=" * 70)
    print("✅ DATASET VERIFICATION COMPLETE")
    print("=" * 70)
