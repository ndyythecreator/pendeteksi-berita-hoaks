"""Klasifikasi satu SMS dari baris perintah.

Contoh:  python src/predict.py "Selamat anda menang undian, klik bit.ly/xyz"
Tanpa argumen -> mode interaktif.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from naive_bayes import MultinomialNB  # noqa: E402
from preprocess import preprocess  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model():
    from dataset import load_split
    train = load_split("train")
    return MultinomialNB().fit([r["teks"] for r in train], [r["label"] for r in train])


def show(model, text):
    proba = model.predict_proba(text)
    label = max(proba, key=proba.get)
    print(f"\nSMS     : {text}")
    print(f"Token   : {preprocess(text)}")
    print(f"Prediksi: {label}")
    print(f"P(Penipuan) = {proba['Penipuan']:.4f} | P(Normal) = {proba['Normal']:.4f}")
    print("Kata paling mencurigakan: " + ", ".join(w for w, _ in model.top_words(text)))


if __name__ == "__main__":
    m = load_model()
    if len(sys.argv) > 1:
        show(m, " ".join(sys.argv[1:]))
    else:
        print("Ketik SMS (kosongkan untuk keluar).")
        while True:
            t = input("> ").strip()
            if not t:
                break
            show(m, t)
