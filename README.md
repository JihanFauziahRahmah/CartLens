# CartLens

Receipt OCR + IndoBERT expense categorization + 50/30/20 budgeting & anomaly insights.

## Quick Start

1. Pull the latest changes and install dependencies:
   ```bash
   git pull
   pip install -r requirements.txt
   ```
2. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

On the first run, `modeling.py` automatically downloads the fine-tuned IndoBERT model from Hugging Face (`ax-cn/cartlens-indobert`) and caches it locally in `model_indobert/`. No extra setup or token is required.

## Retraining (Optional)

- Default (`cadangan` mode, saves to `model_indobert/`):
  ```bash
  python train_model.py
  ```
- Optional (`kelas` mode, saves to `model_indobert_kelas/`):
  ```bash
  python train_model.py --mode kelas
  ```

## Archive

The previous TF-IDF + Logistic Regression model is preserved in `archive/logreg/`.
