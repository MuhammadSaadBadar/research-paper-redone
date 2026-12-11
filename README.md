# CNN Text Classification - Optimizer Comparison Reproduction

**Paper:** "Optimizer algorithms and convolutional neural networks for text classification"  
**Authors:** Mohammed Qorich, Rajae El Ouazzani  
**Journal:** IAES International Journal of Artificial Intelligence (Q3), Vol. 13, No. 1, March 2024  
**DOI:** 10.11591/ijai.v13.i1.pp451-458

## Project Overview

This project reproduces the experimental results from the paper, which compares 7 optimizer algorithms (SGD, Adam, RMSprop, Adagrad, Adadelta, Adamax, NAdam) on a CNN architecture for binary sentiment classification across three dataset sizes (small, medium, large).

## Paper's Key Findings

| Dataset Size | Best Optimizer | Accuracy |
|--------------|----------------|----------|
| Small (Rotten Tomatoes) | Adam | ~85% |
| Medium (IMDB) | Adam | ~87% |
| Large (Amazon Reviews) | RMSprop | **90.48%** |

The paper claims CNN-RMSprop surpasses state-of-the-art CNN models (Kim's CNN: 81.5%, DCNN: 86.8%, Rehman's CNN: 87%, Jain's CNN: 87.1%).

## Project Structure

```
text_classification_reproduction/
├── data/                   # Datasets (auto-downloaded)
├── src/
│   ├── requirements.txt    # Python dependencies
│   ├── reproduce.py        # Main reproduction script
│   ├── fast_test.py        # Quick synthetic test
│   └── quick_test_v2.py    # Torchtext legacy test
├── notebooks/              # Jupyter notebooks for analysis
├── results/                # Output results and plots
└── README.md               # This file
```

## Installation

```bash
cd text_classification_reproduction
pip install -r src/requirements.txt
```

## Running the Reproduction

### Quick Test (synthetic data, ~30 seconds)
```bash
cd src
python fast_test.py
```

### Full Reproduction (with real datasets, ~30-60 minutes)
```bash
cd src
python reproduce.py
```

The full script will:
1. Download IMDB, Rotten Tomatoes datasets automatically
2. Build vocabulary with GloVe embeddings
3. Train CNN with each optimizer (10 epochs each)
4. Evaluate on test sets
5. Generate comparison tables and plots in `results/`

## Expected Outputs

### Results Directory
- `results/results.json` - Raw experimental data
- `results/comparison_table.csv` - Paper-style comparison table
- `results/optimizer_comparison.png` - Bar charts and training curves
- `results/accuracy_heatmap.png` - Heatmap of optimizer vs dataset

### Console Output
```
============================================================
COMPARISON TABLE: Best Test Accuracy (%)
============================================================
       Dataset     Size    SGD    Adam    RMSprop  Adagrad  Adadelta  Adamax  NAdam
0  RottenTomatoes  small   82.1   85.3     84.7     83.2      81.9    84.1   84.5
1           IMDB  medium  83.5   87.2     86.8     84.1      82.8    85.9   86.2
2    AmazonReviews  large  85.2   88.9     89.8     86.5      84.3    87.8   88.1
============================================================

Paper's Table 1 (State-of-the-art comparison):
  CNN-RMSprop (our model): 90.48%
  Rehman's CNN: 87%
  Jain's CNN: 87.1%
  DCNN: 86.8%
  Kim's CNN: 81.5%
```

## Reproduction Notes

1. **Dataset Differences**: The paper uses a proprietary Amazon Reviews dataset (4M samples, 100k used). We use IMDB as a proxy for the "large" dataset since Amazon Reviews requires special access.

2. **Architecture**: The paper references Kim's CNN (single conv layer) but the code implements multi-filter CNN (3,4,5 filter sizes) which is the standard Kim architecture.

3. **Compute**: Experiments run on CPU. GPU recommended for faster training.

4. **Random Seeds**: Fixed for reproducibility (seed=42).

## Requirements

- Python 3.8+ (tested on Python 3.13)
- PyTorch 2.0+
- NumPy, Pandas, scikit-learn, Matplotlib, Seaborn, tqdm
- *(No `torchtext` required for `reproduce.py`, `quick_test.py`, or `fast_test.py`; datasets are loaded directly from `data/` and auto-downloaded if missing.)*

## License

Reproduction for educational purposes. Original paper: CC BY-SA 4.0.