"""Skrip uji awal M3: latih NB pada data latih, uji pada 20 kasus uji,
catat hasil per kasus (BERHASIL/GAGAL), hitung metrik, bandingkan dengan
baseline keyword. Hasil disimpan ke results/.

Jalankan dari folder root proyek:  python src/evaluate.py
"""
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from naive_bayes import MultinomialNB  # noqa: E402
import baseline_keyword  # noqa: E402
from dataset import load_split  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "dataset_sms.csv")
OUT = os.path.join(ROOT, "results")
POS = "Penipuan"


def load(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def metrics(y_true, y_pred):
    tp = sum(t == POS and p == POS for t, p in zip(y_true, y_pred))
    tn = sum(t != POS and p != POS for t, p in zip(y_true, y_pred))
    fp = sum(t != POS and p == POS for t, p in zip(y_true, y_pred))
    fn = sum(t == POS and p != POS for t, p in zip(y_true, y_pred))
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return dict(TP=tp, TN=tn, FP=fp, FN=fn, Akurasi=acc, Precision=prec,
                Recall=rec, F1=f1, FPR=fpr)


def main():
    train = load_split("train")
    test = load_split("test")

    model = MultinomialNB(alpha=1.0).fit([r["teks"] for r in train],
                                         [r["label"] for r in train])
    print(f"Data latih: {len(train)} SMS | Data uji: {len(test)} SMS | |V| = {len(model.vocab)}")
    print(f"Prior: " + ", ".join(f"P({c})={p:.2f}" for c, p in model.prior.items()))
    print()

    os.makedirs(OUT, exist_ok=True)
    per_case = []
    nb_pred, kw_pred, y_true = [], [], []
    t0 = time.perf_counter()
    for r in test:
        proba = model.predict_proba(r["teks"])
        pred = max(proba, key=proba.get)
        nb_pred.append(pred)
        y_true.append(r["label"])
        kw = baseline_keyword.predict(r["teks"])
        kw_pred.append(kw)
        top = model.top_words(r["teks"], k=3)
        per_case.append({
            "id": r["id"], "kategori": r["kategori"], "label_asli": r["label"],
            "prediksi_nb": pred, "p_penipuan": f"{proba[POS]:.4f}",
            "status_nb": "BERHASIL" if pred == r["label"] else "GAGAL",
            "prediksi_keyword": kw,
            "status_keyword": "BERHASIL" if kw == r["label"] else "GAGAL",
            "kata_pendorong_penipuan": " ".join(w for w, _ in top),
        })
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(f"{'ID':4} {'Label':9} {'NB':9} {'P(Pen)':7} {'Status':9} {'Keyword':9} Status")
    for c in per_case:
        print(f"{c['id']:4} {c['label_asli']:9} {c['prediksi_nb']:9} {c['p_penipuan']:7} "
              f"{c['status_nb']:9} {c['prediksi_keyword']:9} {c['status_keyword']}")

    m_nb = metrics(y_true, nb_pred)
    m_kw = metrics(y_true, kw_pred)
    print()
    print(f"{'Metrik':10} {'NaiveBayes':>11} {'Keyword':>9}")
    for k in ["Akurasi", "Precision", "Recall", "F1", "FPR"]:
        print(f"{k:10} {m_nb[k]:11.2f} {m_kw[k]:9.2f}")
    for k in ["TP", "TN", "FP", "FN"]:
        print(f"{k:10} {m_nb[k]:11d} {m_kw[k]:9d}")
    print(f"\nWaktu inferensi NB 20 SMS: {elapsed_ms:.2f} ms")

    with open(os.path.join(OUT, "hasil_uji_awal.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_case[0].keys()))
        w.writeheader()
        w.writerows(per_case)
    with open(os.path.join(OUT, "metrik.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metrik", "naive_bayes", "keyword_baseline"])
        for k in m_nb:
            w.writerow([k, round(m_nb[k], 4), round(m_kw[k], 4)])
        w.writerow(["waktu_inferensi_ms_20sms", round(elapsed_ms, 2), ""])
    print("Hasil disimpan di results/hasil_uji_awal.csv dan results/metrik.csv")


if __name__ == "__main__":
    main()
