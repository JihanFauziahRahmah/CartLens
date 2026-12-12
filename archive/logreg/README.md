# Archived Logistic Regression Model

This folder preserves the original TF-IDF + Logistic Regression classification pipeline (`modeling.py`, `train_model.py`, and `model_9kat.joblib`) before CartLens migrated to IndoBERT.

To run training from this archive against the repository dataset:

```bash
python archive/logreg/train_model.py --data data/labeled_9kat_final.csv --out archive/logreg/model_9kat.joblib
```
