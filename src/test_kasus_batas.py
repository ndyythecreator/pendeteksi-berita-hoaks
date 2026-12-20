"""Uji tambahan pada kasus batas (di luar 20 kasus uji utama).
Jalankan:  python src/test_kasus_batas.py
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from predict import load_model  # noqa: E402
import baseline_keyword  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = load_model()
with open(os.path.join(ROOT, "data", "kasus_batas.csv"), encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

out = []
ok = 0
for r in rows:
    p = model.predict_proba(r["teks"])
    pred = max(p, key=p.get)
    kw = baseline_keyword.predict(r["teks"])
    st = "BERHASIL" if pred == r["label"] else "GAGAL"
    ok += st == "BERHASIL"
    out.append({"id": r["id"], "kategori": r["kategori"], "label_asli": r["label"],
                "prediksi_nb": pred, "p_penipuan": f"{p['Penipuan']:.4f}", "status_nb": st,
                "prediksi_keyword": kw,
                "status_keyword": "BERHASIL" if kw == r["label"] else "GAGAL"})
    print(f"{r['id']} {r['label']:9} NB={pred:9} P={p['Penipuan']:.3f} {st:9} KW={kw}")
print(f"NB benar {ok}/{len(rows)}")

os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
with open(os.path.join(ROOT, "results", "hasil_kasus_batas.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
    w.writeheader()
    w.writerows(out)
