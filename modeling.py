"""Pelatihan dan pemakaian model klasifikasi kategori pengeluaran berbasis IndoBERT.

Dua mode:
  "cadangan": kategori 'lainnya' TIDAK dilatih. Kalau keyakinan model < ambang,
              hasilnya dialihkan ke 'lainnya'.
  "kelas"   : 'lainnya' dilatih sebagai kategori biasa; ambang hanya dipakai sebagai tanda "kurang yakin".
Model IndoBERT hasil fine-tuning dan tokenizer disimpan di folder MODEL_PATH.
"""
import json
import os
import tempfile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

PRETRAINED_MODEL = "indobenchmark/indobert-base-p1"
HF_MODEL_REPO = os.environ.get("CARTLENS_HF_REPO", "ax-cn/cartlens-indobert")
DATA_PATH = "data/labeled_9kat_final.csv"
MODEL_PATH = "model_indobert"
META_FILENAME = "cartlens_meta.json"
KATEGORI_CADANGAN = "lainnya"
AMBANG_DEFAULT = 0.35
MODE_DEFAULT = "cadangan"
MAX_LENGTH = 64


class ItemDataset(Dataset):
    """Dataset PyTorch untuk tokenisasi teks item belanja."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int = MAX_LENGTH):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def _get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_model_path(model_path: str, mode: str) -> str:
    """Pisahkan folder model per mode agar mode 'kelas' tidak menimpa model 'cadangan'."""
    if model_path == MODEL_PATH and mode != MODE_DEFAULT:
        return f"{MODEL_PATH}_{mode}"
    return model_path


def latih(
    df: pd.DataFrame,
    mode: str = MODE_DEFAULT,
    ambang: float = AMBANG_DEFAULT,
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 2e-5,
    max_length: int = MAX_LENGTH,
    val_df: pd.DataFrame | None = None,
) -> dict:
    """Fine-tune model IndoBERT pada DataFrame dengan kolom item_name dan label."""
    df = df.dropna(subset=["item_name", "label"]).copy()
    if mode == "cadangan":
        df = df[df["label"] != KATEGORI_CADANGAN]

    train_labels_list = sorted(df["label"].unique().tolist())
    label2id = {lbl: idx for idx, lbl in enumerate(train_labels_list)}
    id2label = {idx: lbl for idx, lbl in enumerate(train_labels_list)}

    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        PRETRAINED_MODEL,
        num_labels=len(train_labels_list),
        id2label=id2label,
        label2id=label2id,
    )

    train_texts = [str(t).lower() for t in df["item_name"].tolist()]
    train_ids = [label2id[l] for l in df["label"].tolist()]
    train_dataset = ItemDataset(train_texts, train_ids, tokenizer, max_length=max_length)

    eval_dataset = None
    callbacks = []
    use_eval = val_df is not None and len(val_df) > 0
    if use_eval:
        vdf = val_df.dropna(subset=["item_name", "label"]).copy()
        if mode == "cadangan":
            vdf = vdf[vdf["label"] != KATEGORI_CADANGAN]
        vdf = vdf[vdf["label"].isin(label2id)]
        if len(vdf) > 0:
            val_texts = [str(t).lower() for t in vdf["item_name"].tolist()]
            val_ids = [label2id[l] for l in vdf["label"].tolist()]
            eval_dataset = ItemDataset(val_texts, val_ids, tokenizer, max_length=max_length)
            callbacks.append(EarlyStoppingCallback(early_stopping_patience=2))
        else:
            use_eval = False

    use_cuda = torch.cuda.is_available()
    with tempfile.TemporaryDirectory() as tmp_dir:
        training_args = TrainingArguments(
            output_dir=tmp_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=lr,
            weight_decay=0.01,
            eval_strategy="epoch" if use_eval else "no",
            save_strategy="epoch" if use_eval else "no",
            load_best_model_at_end=use_eval,
            metric_for_best_model="eval_loss" if use_eval else None,
            logging_strategy="epoch",
            report_to="none",
            use_cpu=not use_cuda,
            fp16=use_cuda,
            save_total_limit=1,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            callbacks=callbacks,
        )
        trainer.train()

    device = _get_device()
    model.to(device)
    model.eval()

    kategori = list(train_labels_list)
    if mode == "cadangan" and KATEGORI_CADANGAN not in kategori:
        kategori.append(KATEGORI_CADANGAN)

    return {
        "model": model,
        "tokenizer": tokenizer,
        "id2label": id2label,
        "label2id": label2id,
        "mode": mode,
        "ambang": float(ambang),
        "kategori": sorted(kategori),
        "device": device,
        "pretrained_model": PRETRAINED_MODEL,
    }


def simpan(bundle: dict, path: str = MODEL_PATH) -> None:
    """Simpan model IndoBERT, tokenizer, dan metadata CartLens ke direktori."""
    os.makedirs(path, exist_ok=True)
    bundle["model"].save_pretrained(path)
    bundle["tokenizer"].save_pretrained(path)
    meta = {
        "mode": bundle["mode"],
        "ambang": float(bundle["ambang"]),
        "kategori": bundle["kategori"],
        "id2label": {str(k): v for k, v in bundle["id2label"].items()},
        "label2id": bundle["label2id"],
        "pretrained_model": bundle.get("pretrained_model", PRETRAINED_MODEL),
    }
    with open(os.path.join(path, META_FILENAME), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def _muat_dari_sumber(sumber: str, mode: str, ambang: float, token: str | None = None) -> dict | None:
    """Muat model IndoBERT + metadata dari folder lokal atau repo Hugging Face Hub."""
    if os.path.isdir(sumber):
        meta_path = os.path.join(sumber, META_FILENAME)
        if not os.path.exists(meta_path):
            return None
    else:
        from huggingface_hub import hf_hub_download

        meta_path = hf_hub_download(repo_id=sumber, filename=META_FILENAME, token=token)

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("mode") != mode:
        return None

    kwargs = {"token": token} if token else {}
    tokenizer = AutoTokenizer.from_pretrained(sumber, **kwargs)
    model = AutoModelForSequenceClassification.from_pretrained(sumber, **kwargs)
    device = _get_device()
    model.to(device)
    model.eval()
    return {
        "model": model,
        "tokenizer": tokenizer,
        "id2label": {int(k): v for k, v in meta["id2label"].items()},
        "label2id": meta["label2id"],
        "mode": mode,
        "ambang": float(ambang),
        "kategori": meta["kategori"],
        "device": device,
        "pretrained_model": meta.get("pretrained_model", PRETRAINED_MODEL),
    }


def muat_atau_latih(
    model_path: str = MODEL_PATH,
    data_path: str = DATA_PATH,
    mode: str = MODE_DEFAULT,
    ambang: float = AMBANG_DEFAULT,
) -> dict:
    """Muat model IndoBERT dari folder lokal, lalu HF Hub (jika diset), atau latih ulang."""
    model_path = _resolve_model_path(model_path, mode)
    if os.path.isdir(model_path):
        try:
            b = _muat_dari_sumber(model_path, mode, ambang)
            if b is not None:
                return b
        except Exception:  # noqa: BLE001 - folder model rusak/tidak lengkap: coba sumber berikutnya
            pass

    hf_repo = HF_MODEL_REPO.strip()
    if hf_repo:
        try:
            b = _muat_dari_sumber(hf_repo, mode, ambang, token=os.environ.get("HF_TOKEN"))
            if b is not None:
                try:
                    simpan(b, model_path)
                except OSError:
                    pass
                return b
        except Exception:  # noqa: BLE001 - gagal unduh dari HF Hub: latih ulang dari data lokal
            pass

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data latih tidak ditemukan: {data_path}")

    b = latih(pd.read_csv(data_path), mode=mode, ambang=ambang)
    try:
        simpan(b, model_path)
    except OSError:
        pass  # folder tidak bisa ditulis (mis. hosting read-only); model tetap dipakai di memori
    return b


def prediksi(bundle: dict, names, ambang: float | None = None, batch_size: int = 32) -> pd.DataFrame:
    """Prediksi kategori item belanja.

    Kolom output: kategori (hasil akhir), keyakinan, tebakan_model, dialihkan (True bila diganti ke 'lainnya').
    """
    names = [str(n).lower() for n in names]
    if not names:
        return pd.DataFrame(columns=["kategori", "keyakinan", "tebakan_model", "dialihkan"])

    ambang = bundle["ambang"] if ambang is None else float(ambang)
    model = bundle["model"]
    tokenizer = bundle["tokenizer"]
    id2label = bundle["id2label"]
    device = bundle.get("device", _get_device())

    all_probs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(names), batch_size):
            batch_texts = names[i : i + batch_size]
            inputs = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)

    p = np.vstack(all_probs)
    mp = p.max(axis=1)
    top_idx = p.argmax(axis=1)
    top = np.array([id2label[int(idx)] for idx in top_idx])

    if bundle["mode"] == "cadangan":
        dialih = mp < ambang
        final = np.where(dialih, KATEGORI_CADANGAN, top)
    else:
        dialih = np.zeros(len(names), dtype=bool)
        final = top

    return pd.DataFrame(
        {
            "kategori": final,
            "keyakinan": np.round(mp, 2),
            "tebakan_model": top,
            "dialihkan": dialih,
        }
    )
