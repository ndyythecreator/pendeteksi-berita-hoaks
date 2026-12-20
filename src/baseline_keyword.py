"""Baseline klasik: rule-based keyword matching.

Aturan: jika judul berita memuat minimal satu kata kunci khas hoaks dari
daftar statis, diberi label Hoaks; selain itu Fakta.
"""
from preprocess import preprocess
from dataset import POS, NEG

KEYWORDS = {"viral", "sebarkan", "heboh", "mengejutkan", "breaking",
            "terbukti", "ampuh", "rahasia", "konspirasi", "bungkam"}


def predict(text: str) -> str:
    tokens = set(preprocess(text))
    return POS if tokens & KEYWORDS else NEG
