from tokenizers import Tokenizer
from src.data.dataset import SentenceReconstructionDataset

# 1. Verify Tokenizer loads
tok = Tokenizer.from_file(
    "data/tokenizer/bpe_tokenizer.json"
)
assert tok.get_vocab_size() == 8000

# 2. Verify Dataset loads
dataset = SentenceReconstructionDataset(
    "data/processed/train.jsonl",
    "data/tokenizer/bpe_tokenizer.json"
)
assert len(dataset) > 0

# 3. Verify First sample keys
sample = dataset[0]
assert "src_ids" in sample
assert "tgt_ids" in sample
assert "shuffle_ratio" in sample

# 4. Verify Tensor lengths
assert len(sample["src_ids"]) > 0
assert len(sample["tgt_ids"]) > 0

print("PASS: Data pipeline")
