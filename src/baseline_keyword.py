"""Baseline klasik: rule-based keyword matching (rancangan M2 bagian 5.2).

Aturan: jika SMS memuat minimal satu kata kunci dari daftar statis,
maka diberi label Penipuan; selain itu Normal.
"""
from preprocess import preprocess

KEYWORDS = {"menang", "hadiah", "klik", "pinjaman", "blokir", "diblokir",
            "undian", "gratis", "transfer", "verifikasi"}


def predict(text: str) -> str:
    tokens = set(preprocess(text))
    return "Penipuan" if tokens & KEYWORDS else "Normal"
