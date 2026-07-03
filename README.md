# Sentence Reconstruction Transformer

A Transformer built completely from scratch that reconstructs original sentences from shuffled words.

## Requirements

- Python 3.8+
- PyTorch
- ROOT (CERN) - Required for training and evaluation logging
- See `requirements.txt` for Python dependencies

## Metrics Logging

Metrics are stored in `logs/metrics.root` using ROOT TTrees:

- **epoch_metrics**: Training metrics per epoch (train_loss, val_loss, lr)
- **eval_results**: Evaluation metrics (BLEU, exact match, token accuracy)

## Installation

### Python Dependencies

```bash
pip install -r requirements.txt
```

### ROOT Framework

ROOT is required for metric logging. Install from: https://root.cern.ch

Verify installation:

```bash
python -c "import ROOT; print(ROOT.gROOT.GetVersion())"
```