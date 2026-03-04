# COMP70016 NLP Coursework : PCL Detection
**Leaderboard name:** pluie

RoBERTa-base fine-tuned for patronizing and condescending language (PCL) detection on the SemEval 2022 Task 4 dataset.

---

## Results

| Model | Dev F1 | Test F1 |
|---|---|---|
| Baseline (RoBERTa-base) | 0.48 | 0.49 |
| **This model** | **0.6020** | — |

---

## Repository Structure

```
.
├── BestModel/
|   ├── PCL_RobertaBase.ipynb                  # main training notebook
│   ├── dev.txt                                # dev set predictions
│   ├── test.txt                               # test set predictions
│   ├── data/                                  # raw dataset
│   |    ├── train_semeval_parids-labels.csv        # official train split IDs 
|   |    ├── dev_semeval_parids-labels.csv          # official dev split IDs
|   |    ├── dontpatronizeme_pcl.tsv                # full dataset proposed by PCL paper
|   |    └── task4_test.tsv                         # test data for model to predict on    
│   └── plots/                                  # figures and data analysis
|        ├── confusion_matrix.png                   # confusion matrix generated from model evaluation
|        ├── errors_by_community.png                # bar chart showing community-wise False Positives and negatives
|        ├── precision_recall_curve.png             # PR curve for custom metrics
|        ├── false_negatives.csv                    # List of all false negatives for error analysis
|        └── false_positives.csv                    # List of all false positives for error analysis
├── baseline/
│   └── Reconstruct_and_RoBERTa_baseline_train_dev_dataset.ipynb
└── README.md
```

---

## Approach

Three modifications over the baseline:

1. **Community prefix** — each input is prepended with its community label: `community: homeless | text: ...`
2. **Weighted cross-entropy loss** — positive class weight = `(neg/pos)^0.6 ≈ 3.87`, applied to the full training set instead of downsampling
3. **3-fold cross-validation + full dataset retraining** — folds used to find averaged threshold (0.29); final model retrained on all 8,375 examples

---

## Reproducing Results

### Requirements

```bash
pip install transformers datasets scikit-learn torch numpy pandas
```

### Steps

1. Place the dataset files in `data/`
2. Open `PCL_RobertaBase.ipynb` in Google Colab (GPU recommended)
3. Mount Google Drive if saving the model:
```python
from google.colab import drive
drive.mount('/content/drive')
```
4. Run all cells in order
5. Predictions are saved to `dev.txt` and `test.txt`

### Key hyperparameters

| Parameter | Value |
|---|---|
| Model | `roberta-base` |
| Max length | 160 |
| Learning rate | 2e-5 |
| Batch size (train) | 16 |
| Epochs | 5 (early stopping, patience=3) |
| Class weight exponent | 0.6 |
| Decision threshold | 0.29 (averaged from 3-fold CV) |
| Seed | 42 |

---

## Prediction Format

Each line in `dev.txt` and `test.txt` contains a single integer (0 or 1) corresponding to the paragraph ID order in the official CSV files.

```
0
1
0
...
```