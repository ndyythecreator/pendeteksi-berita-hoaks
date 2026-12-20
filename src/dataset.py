"""Pembaca dataset. Mendukung nama kolom dataset kelompok
(id, split=train/test, teks_sms, label, kategori_kasus)."""
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "dataset_sms.csv")


def load_split(split, path=DATA):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        if r["split"].strip().lower() in ({"train", "latih"} if split == "train" else {"test", "uji"}):
            out.append({"id": r["id"], "teks": r.get("teks_sms") or r.get("teks"),
                        "label": r["label"].strip(),
                        "kategori": r.get("kategori_kasus") or r.get("kategori", "")})
    return out
