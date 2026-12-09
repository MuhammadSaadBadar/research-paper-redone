# PAPER SELECTION FORM
## Machine Learning Semester Project - Research Paper Reproduction

---

### 1. Paper Information

| Field | Details |
|-------|---------|
| **Title** | Optimizer algorithms and convolutional neural networks for text classification |
| **Authors** | Mohammed Qorich, Rajae El Ouazzani |
| **Year** | 2024 |
| **DOI** | 10.11591/ijai.v13.i1.pp451-458 |
| **URL** | https://ijai.iaescore.com/index.php/IJAI/article/view/22749 |
| **Venue** | IAES International Journal of Artificial Intelligence (IJ-AI) |
| **Volume/Issue** | Vol. 13, No. 1, March 2024, pp. 451–458 |

---

### 2. Quartile Verification

| Metric | Value |
|--------|-------|
| **Journal** | IAES International Journal of Artificial Intelligence (IJ-AI) |
| **Publisher** | Institute of Advanced Engineering and Science (IAES) |
| **ISSN** | 2089-4872 / 2252-8938 |
| **Scimago Quartile (2023)** | Q3 (Artificial Intelligence category) |
| **Scimago Quartile (2024)** | Q3 (Artificial Intelligence category) |
| **Scimago Quartile (2025)** | Q3 (Artificial Intelligence category) |
| **SJR 2024** | 0.247 |
| **Category Rank** | #417 of 549 in AI (2024) |
| **Verification Source** | https://www.scimagojr.com/journalsearch.php?q=21100901206&tip=sid |

**Screenshots/Links:**
- Scimago Journal Rank page showing Q3 for 2023, 2024, 2025
- Journal homepage: https://ijai.iaescore.com/index.php/IJAI

---

### 3. Dataset Information

| Dataset | Source | Size | Access |
|---------|--------|------|--------|
| **Rotten Tomatoes** (Small) | Cornell Movie Review Data | ~10k reviews | Public: https://www.cs.cornell.edu/people/pabo/movie-review-data/ |
| **IMDB** (Medium) | Stanford Large Movie Review Dataset | 25k train / 25k test | Public: https://ai.stanford.edu/~amaas/data/sentiment/ |
| **Amazon Reviews** (Large) | Amazon Product Reviews | 4M reviews (paper uses 100k) | Public subset: https://www.kaggle.com/datasets/bittlingmayer/amazonreviews |

**Note:** The paper uses a 100k-sample subset of Amazon Reviews. For reproduction, we use IMDB (25k) as a large-dataset proxy since the exact Amazon subset is not publicly released by the authors.

---

### 4. Feasibility Justification (185 words)

This paper is highly feasible for reproduction within the semester constraints. The study employs a standard Kim-style CNN architecture (embedding → convolution → max-pooling → fully-connected) for binary sentiment classification, which is well-documented and widely implemented in PyTorch/TensorFlow. The seven optimizers tested (SGD, Adam, RMSprop, Adagrad, Adadelta, Adamax, NAdam) are all available in standard deep learning libraries with default hyperparameters, requiring no custom implementation.

All three datasets are publicly accessible and commonly used benchmarks in NLP. Rotten Tomatoes (~10k) and IMDB (50k) can be downloaded and processed within minutes. The Amazon Reviews dataset used in the paper (100k samples from 4M) is not directly released, but IMDB serves as an adequate large-dataset proxy with similar domain (movie reviews) and binary sentiment labels.

Computational requirements are modest: the CNN has ~1-2M parameters, trains in ~2-5 minutes per epoch on CPU, and ~30 seconds on GPU. Ten epochs × 7 optimizers × 3 datasets ≈ 3.5 GPU-hours total, well within typical academic resources.

The paper provides explicit implementation details: cross-entropy loss, binary classification setup, vocabulary size, filter sizes (3,4,5), 100 filters, dropout (0.5), and GloVe embeddings. No critical hyperparameters are missing. Evaluation uses standard accuracy metrics with clear train/test splits.

Reproduction risks are low: the architecture is standard, datasets are accessible, and the experimental protocol is clearly described. The main deviation will be substituting IMDB for the proprietary Amazon subset, which we document transparently in the deviation log as required.

---

### 5. Implementation Plan

| Week | Task | Deliverable |
|------|------|-------------|
| 1-2 | Environment setup, dataset download, preprocessing scripts | Working data pipeline |
| 3-4 | CNN model implementation, single optimizer test | Baseline model |
| 5-6 | Full optimizer sweep (7 optimizers × 3 datasets) | Raw results |
| 7 | Statistical analysis, plotting, deviation documentation | Results analysis |
| 8 | Technical report writing (6-10 pages) | Final report |
| 9 | Code cleanup, README, submission package | Final deliverables |

---

### 6. Instructor Approval

**Approved by:** __________________________  
**Date:** __________________________  
**Comments:** __________________________