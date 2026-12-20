"""Pembaca dataset berita (id, split=train/test, judul_berita, label, kategori_kasus)."""
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "dataset_berita.csv")
POS = "Hoaks"   # kelas positif
NEG = "Fakta"   # kelas negatif


def load_split(split, path=DATA):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    want = {"train", "latih"} if split == "train" else {"test", "uji"}
    return [{"id": r["id"], "teks": r.get("judul_berita") or r.get("teks"),
             "label": r["label"].strip(),
             "kategori": r.get("kategori_kasus") or r.get("kategori", "")}
            for r in rows if r["split"].strip().lower() in want]
