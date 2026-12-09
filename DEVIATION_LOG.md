# DEVIATION LOG
## Machine Learning Semester Project - Research Paper Reproduction

**Paper:** Optimizer algorithms and convolutional neural networks for text classification  
**Reproduction Date:** _______________  
**Student/Group:** _______________

---

## Template for Documenting Deviations

Use this log to track any differences between the original paper and your reproduction. Each deviation should be categorized and explained.

| # | Category | Paper Specification | Our Implementation | Reason / Impact Assessment |
|---|----------|---------------------|-------------------|----------------------------|
| 1 | Dataset | Amazon Reviews (100k samples from 4M) | IMDB (25k train/25k test) | Original Amazon subset not publicly released; IMDB is same domain (reviews) and binary sentiment |
| 2 | Dataset | Rotten Tomatoes (exact split unspecified) | torchtext RottenTomatoes split | Standard torchtext split used |
| 3 | Dataset | IMDB (exact split unspecified) | torchtext IMDB split (25k/25k) | Standard split |
| 4 | Vocabulary | Max vocab size not explicitly stated | 20,000 tokens | Reasonable default for sentiment classification |
| 5 | Embeddings | GloVe 6B 100d (implied) | GloVe 6B 100d | Standard choice, matches Kim's CNN |
| 6 | Architecture | "Kim's CNN" - single conv layer | Multi-filter CNN (3,4,5) | Kim's original paper uses multiple filter sizes; this is the standard interpretation |
| 7 | Filters | 100 filters (from paper) | 100 filters | Matches paper |
| 8 | Filter Sizes | Not explicitly stated in paper | [3, 4, 5] | Standard Kim CNN configuration |
| 9 | Dropout | Not explicitly stated | 0.5 | Standard regularization |
| 10 | Optimizers | 7 optimizers tested | 7 optimizers tested | Matches paper exactly |
| 11 | Learning Rate | Not specified | 0.001 (Adam/RMSprop/Adagrad/Adamax/NAdam), 0.01 (SGD), 1.0 (Adadelta) | Standard defaults per optimizer |
| 12 | Batch Size | Not specified | 64 | Standard for text classification |
| 13 | Epochs | Not specified | 10 | Sufficient for convergence |
| 14 | Loss Function | Cross-entropy | BCEWithLogitsLoss (binary) | Equivalent for binary classification |
| 15 | Evaluation | Accuracy only | Accuracy + training curves | Enhanced evaluation |
| 16 | Random Seeds | Not specified | 42 (all libraries) | Ensures reproducibility |
| 17 | Hardware | Not specified | CPU/GPU | Documented in report |

---

## Detailed Deviation Entries

### Deviation 1: Amazon Reviews Dataset Substitution
- **Paper:** "Amazon-reviews dataset... 100,000 reviews from the data which represents the large dataset type"
- **Ours:** IMDB dataset (25,000 train + 25,000 test)
- **Justification:** The exact 100k Amazon Reviews subset used by the authors is not publicly available. The full Amazon Reviews dataset (4M) is available on Kaggle but would require significant preprocessing to extract the same subset. IMDB is the standard large-scale binary sentiment benchmark in the same domain (movie/product reviews).
- **Impact:** Expected accuracy may differ by 1-3%. Results are noted as "AmazonReviews (proxy)" in all outputs.

### Deviation 2: CNN Architecture Details
- **Paper:** References "Kim's model" with "one convolutional layer and filters"
- **Ours:** Multi-filter CNN with filter sizes [3,4,5], 100 filters each
- **Justification:** Kim's original 2014 paper (Convolutional Neural Networks for Sentence Classification) uses multiple filter sizes. The paper's reference to "Kim's CNN" implies this architecture. Single filter size would be non-standard.
- **Impact:** Minimal - this IS the standard Kim CNN.

### Deviation 3: Missing Hyperparameters
- **Paper:** Does not specify learning rate, batch size, epochs, dropout rate
- **Ours:** Used standard defaults (LR=0.001 for adaptive, 0.01 for SGD; batch=64; epochs=10; dropout=0.5)
- **Justification:** These are standard values in the literature. The paper focuses on optimizer comparison, not hyperparameter tuning.
- **Impact:** Low - optimizer comparison is robust to reasonable hyperparameter choices.

### Deviation 4: Computational Environment
- **Paper:** Not specified
- **Ours:** CPU (Intel/AMD) or single GPU (NVIDIA)
- **Impact:** Training time varies but final accuracy should be equivalent.

---

## Missing Details from Paper (Unavoidable)

1. **Exact learning rates per optimizer** - Paper doesn't specify; used library defaults
2. **Batch size** - Not mentioned; used 64 (standard)
3. **Number of epochs** - Not mentioned; used 10 with early stopping capability
4. **Weight initialization** - Not specified; used PyTorch defaults
5. **Gradient clipping** - Not mentioned; not used
6. **Learning rate scheduling** - Not mentioned; not used
7. **Exact train/val/test split ratios** - Not specified for each dataset; used standard splits
8. **Vocabulary construction details** - Max size, min frequency not given; used 20k max, min_freq=1
9. **Handling of OOV words** - Not specified; mapped to `<unk>` token
10. **Padding strategy** - Not specified; post-padding to max length (200)

---

## Validation Checklist

- [ ] All 7 optimizers implemented and tested
- [ ] All 3 dataset sizes tested (small/medium/large proxy)
- [ ] Kim CNN architecture correctly implemented
- [ ] GloVe embeddings loaded and used
- [ ] Cross-entropy loss for binary classification
- [ ] Accuracy metrics computed on held-out test sets
- [ ] Training curves logged for all experiments
- [ ] Results compared to paper's Table 1
- [ ] Deviations documented and justified
- [ ] Random seeds fixed for reproducibility

---

## Sign-off

**Completed by:** __________________________  
**Date:** __________________________  
**Reviewed by:** __________________________