"""Latih model IndoBERT dari data/labeled_9kat_final.csv, evaluasi, dan simpan ke model_indobert/.

Contoh penggunaan:
  python train_model.py                      # mode cadangan (lainnya tidak dilatih), ambang 0.35
  python train_model.py --mode kelas         # lainnya dilatih sebagai kategori biasa
  python train_model.py --epochs 5 --batch-size 16
"""
import argparse

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

import modeling


def main():
    ap = argparse.ArgumentParser(description="Fine-tuning IndoBERT untuk klasifikasi item struk CartLens")
    ap.add_argument("--mode", choices=["cadangan", "kelas"], default=modeling.MODE_DEFAULT)
    ap.add_argument("--ambang", type=float, default=modeling.AMBANG_DEFAULT)
    ap.add_argument("--data", default=modeling.DATA_PATH)
    ap.add_argument("--out", default=modeling.MODEL_PATH)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    a = ap.parse_args()

    df = pd.read_csv(a.data).dropna(subset=["item_name", "label"]).copy()
    d = df[df["label"] != modeling.KATEGORI_CADANGAN] if a.mode == "cadangan" else df

    tr, te = train_test_split(d, test_size=0.2, stratify=d["label"], random_state=42)
    print(f"Data latih: {len(tr)} baris | Data uji: {len(te)} baris | Mode: {a.mode}")

    # Fine-tuning pada data training dengan early stopping menggunakan data validasi (te)
    bundle_eval = modeling.latih(
        tr,
        mode=a.mode,
        ambang=a.ambang,
        epochs=a.epochs,
        batch_size=a.batch_size,
        lr=a.lr,
        val_df=te,
    )

    pred_df = modeling.prediksi(bundle_eval, te["item_name"].tolist(), ambang=0.0)
    y_true = te["label"].tolist()
    y_pred = pred_df["tebakan_model"].tolist()

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    print("\n=== Evaluasi IndoBERT pada Data Testing ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))
    print("Confusion Matrix:")
    labels_sorted = sorted(d["label"].unique().tolist())
    cm = confusion_matrix(y_true, y_pred, labels=labels_sorted)
    print(pd.DataFrame(cm, index=labels_sorted, columns=labels_sorted))

    # Latih model final pada seluruh data dan simpan
    print("\nMelatih model final pada seluruh data...")
    bundle_final = modeling.latih(
        df,
        mode=a.mode,
        ambang=a.ambang,
        epochs=a.epochs,
        batch_size=a.batch_size,
        lr=a.lr,
    )
    out_path = modeling._resolve_model_path(a.out, a.mode)
    modeling.simpan(bundle_final, out_path)
    print("Tersimpan:", out_path, "| mode:", a.mode, "| ambang:", a.ambang, "| kategori:", bundle_final["kategori"])


if __name__ == "__main__":
    main()
