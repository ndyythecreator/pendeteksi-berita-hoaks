"""Evaluasi M4: Naive Bayes vs baseline keyword vs LLM (zero-shot) vs LLM+NB (penjelas).

Jalankan dari folder root:
  export GEMINI_API_KEY="..."      # sekali per jendela Terminal
  python src/evaluate_llm.py       # memanggil API (melanjutkan dari cache bila ada)
  python src/evaluate_llm.py --from-cache   # hitung ulang metrik dari cache, tanpa API

Setiap jawaban mentah LLM disimpan di results/llm_raw.jsonl sehingga hasil dapat
diperiksa dan dihitung ulang tanpa memanggil API lagi.
"""
import argparse
import csv
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from dataset import load_split, POS, NEG, ROOT  # noqa: E402
from naive_bayes import MultinomialNB  # noqa: E402
import baseline_keyword  # noqa: E402
from llm_component import GeminiClient, parse_response, LLMError  # noqa: E402

OUT = os.path.join(ROOT, "results")
RAW = os.path.join(OUT, "llm_raw.jsonl")
# Asumsi harga tier berbayar (USD per 1 juta token) untuk estimasi biaya.
# Sesuaikan dengan harga model yang dipakai di ai.google.dev/pricing.
PRICE_IN = float(os.environ.get("PRICE_IN_PER_M", "0.30"))
PRICE_OUT = float(os.environ.get("PRICE_OUT_PER_M", "2.50"))


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()


def hallucination_flags(judul, obj):
    """Deteksi otomatis sederhana: indikator yang tidak ada di judul, dan angka di
    alasan yang tidak ada di judul. Hasilnya tetap perlu dicek manual."""
    flags = []
    if not obj:
        return flags
    jt = " ".join(norm(judul))
    for ind in obj.get("indikator", []) or []:
        words = norm(str(ind))
        if words and " ".join(words) not in jt:
            flags.append(f"indikator tidak ada di judul: '{ind}'")
    nums_j = set(re.findall(r"\d+", judul))
    for n in re.findall(r"\d+", str(obj.get("alasan", ""))):
        if n not in nums_j:
            flags.append(f"angka '{n}' di alasan tidak ada di judul")
    return flags


def metrics(y_true, y_pred):
    tp = sum(t == POS and p == POS for t, p in zip(y_true, y_pred))
    tn = sum(t == NEG and p == NEG for t, p in zip(y_true, y_pred))
    fp = sum(t == NEG and p == POS for t, p in zip(y_true, y_pred))
    fn = sum(t == POS and p != POS for t, p in zip(y_true, y_pred))
    n = len(y_true)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(TP=tp, TN=tn, FP=fp, FN=fn, Akurasi=(tp + tn) / n, Precision=prec, Recall=rec,
                F1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                FPR=fp / (fp + tn) if fp + tn else 0.0)


def load_cache():
    cache = {}
    if os.path.exists(RAW):
        with open(RAW, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    cache[(r["mode"], r["id"])] = r
    return cache


def load_cases():
    cases = [dict(r, set="uji") for r in load_split("test")]
    with open(os.path.join(ROOT, "data", "kasus_batas.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cases.append({"id": r["id"], "teks": r["teks"], "label": r["label"],
                          "kategori": r["kategori"], "set": "batas"})
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-cache", action="store_true", help="tanpa memanggil API")
    ap.add_argument("--jeda", type=float, default=6.0, help="detik antar-panggilan (batas kuota gratis)")
    args = ap.parse_args()

    train = load_split("train")
    nb = MultinomialNB().fit([r["teks"] for r in train], [r["label"] for r in train])
    cases = load_cases()
    cache = load_cache()
    os.makedirs(OUT, exist_ok=True)

    client = None
    if not args.from_cache:
        try:
            client = GeminiClient()
        except LLMError as e:
            print("ERROR:", e)
            sys.exit(1)
        print(f"Model LLM: {client.model}  (temperature 0)\n")

    rows = []
    for c in cases:
        proba = nb.predict_proba(c["teks"])
        nb_label = max(proba, key=proba.get)
        top = [w for w, _ in nb.top_words(c["teks"], k=3)]
        rec = {"id": c["id"], "set": c["set"], "kategori": c["kategori"], "judul": c["teks"],
               "label_asli": c["label"], "nb": nb_label, "p_hoaks": round(proba[POS], 4),
               "nb_top_words": " ".join(top), "keyword": baseline_keyword.predict(c["teks"])}
        for mode in ("zero_shot", "penjelas"):
            key = (mode, c["id"])
            if key not in cache:
                if client is None:
                    print(f"[lewati] {mode} {c['id']} belum ada di cache")
                    continue
                print(f"[{mode:9}] {c['id']:>3}: {c['teks'][:60]}...")
                try:
                    if mode == "zero_shot":
                        r = client.zero_shot(c["teks"])
                    else:
                        r = client.explain(c["teks"], nb_label, proba[POS], top)
                except LLMError as e:
                    print("   GAGAL:", str(e)[:200])
                    print("   Hasil yang sudah ada tersimpan. Jalankan ulang perintah yang sama untuk melanjutkan.")
                    sys.exit(2)
                entry = {"mode": mode, "id": c["id"], "model": client.model,
                         "waktu": time.strftime("%Y-%m-%d %H:%M:%S"), **r}
                with open(RAW, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                cache[key] = entry
                time.sleep(args.jeda)
            e = cache[key]
            obj, err = parse_response(e["text"])
            label = obj["label"] if obj and not err else "INVALID"
            p = "zs" if mode == "zero_shot" else "hy"
            rec.update({
                f"{p}_label": label,
                f"{p}_json_valid": "ya" if not err else f"tidak ({err})",
                f"{p}_alasan": (obj or {}).get("alasan", ""),
                f"{p}_indikator": "; ".join(map(str, (obj or {}).get("indikator", []) or [])),
                f"{p}_flag": " | ".join(hallucination_flags(c["teks"], obj)),
                f"{p}_latency_s": e["latency_s"], f"{p}_tok_in": e["input_tokens"],
                f"{p}_tok_out": e["output_tokens"], "model": e["model"],
            })
            if mode == "penjelas" and obj:
                rec["hy_setuju_nb"] = obj.get("setuju_dengan_nb", "")
        rows.append(rec)

    have = [r for r in rows if "zs_label" in r and "hy_label" in r]
    if not have:
        print("Belum ada hasil LLM.")
        return
    fields = list(have[0].keys())
    with open(os.path.join(OUT, "hasil_llm.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(have)

    # ---- Metrik pada 20 kasus uji ----
    uji = [r for r in have if r["set"] == "uji"]
    batas = [r for r in have if r["set"] == "batas"]
    systems = [("Naive Bayes", "nb"), ("Baseline keyword", "keyword"),
               ("LLM zero-shot", "zs_label"), ("LLM + NB (penjelas)", "hy_label")]
    y = [r["label_asli"] for r in uji]
    print(f"\nHasil pada {len(uji)} kasus uji (kelas positif = Hoaks)")
    print(f"{'ID':>4} {'Label':6} {'NB':6} {'Keyword':7} {'LLM-ZS':7} {'LLM+NB':7}")
    for r in uji:
        print(f"{r['id']:>4} {r['label_asli']:6} {r['nb']:6} {r['keyword']:7} {r['zs_label']:7} {r['hy_label']:7}")
    met_rows = []
    print(f"\n{'Sistem':22} {'Akurasi':>7} {'Prec':>5} {'Recall':>6} {'F1':>5} {'FPR':>5}  TP/TN/FP/FN  Batas")
    for name, col in systems:
        m = metrics(y, [r[col] for r in uji])
        b_ok = sum(r[col] == r["label_asli"] for r in batas)
        print(f"{name:22} {m['Akurasi']:7.2f} {m['Precision']:5.2f} {m['Recall']:6.2f} {m['F1']:5.2f} "
              f"{m['FPR']:5.2f}  {m['TP']}/{m['TN']}/{m['FP']}/{m['FN']}      {b_ok}/{len(batas)}")
        met_rows.append({"sistem": name, **{k: round(v, 4) for k, v in m.items()},
                         "benar_kasus_batas": f"{b_ok}/{len(batas)}"})

    # ---- Biaya & latensi ----
    print("\nBiaya dan latensi LLM (rata-rata per judul, 26 judul):")
    cost_rows = []
    for name, p in (("LLM zero-shot", "zs"), ("LLM + NB (penjelas)", "hy")):
        lat = [r[f"{p}_latency_s"] for r in have]
        ti = [r[f"{p}_tok_in"] for r in have]
        to = [r[f"{p}_tok_out"] for r in have]
        valid = sum(r[f"{p}_json_valid"] == "ya" for r in have)
        flags = sum(bool(r[f"{p}_flag"]) for r in have)
        cost = (sum(ti) / len(ti) * PRICE_IN + sum(to) / len(to) * PRICE_OUT) / 1e6
        row = {"sistem": name, "latensi_rata_s": round(sum(lat) / len(lat), 3),
               "latensi_maks_s": round(max(lat), 3),
               "token_masuk_rata": round(sum(ti) / len(ti), 1), "token_keluar_rata": round(sum(to) / len(to), 1),
               "estimasi_biaya_per_1000_judul_usd": round(cost * 1000, 4),
               "json_valid": f"{valid}/{len(have)}", "kasus_ber_flag": f"{flags}/{len(have)}"}
        cost_rows.append(row)
        print(f"  {name:20} latensi {row['latensi_rata_s']} s | token {row['token_masuk_rata']} masuk, "
              f"{row['token_keluar_rata']} keluar | ~${row['estimasi_biaya_per_1000_judul_usd']}/1000 judul | "
              f"JSON valid {row['json_valid']} | flag {row['kasus_ber_flag']}")
    disagree = [r for r in have if r["hy_label"] != r["nb"]]
    print(f"\nLLM+NB mengubah keputusan NB pada {len(disagree)} judul: "
          + ", ".join(f"{r['id']} ({r['nb']}->{r['hy_label']}, asli {r['label_asli']})" for r in disagree))

    with open(os.path.join(OUT, "metrik_m4.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(met_rows[0].keys()))
        w.writeheader()
        w.writerows(met_rows)
    with open(os.path.join(OUT, "biaya_llm.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cost_rows[0].keys()))
        w.writeheader()
        w.writerows(cost_rows)
    print("\nDisimpan: results/hasil_llm.csv, results/metrik_m4.csv, results/biaya_llm.csv, results/llm_raw.jsonl")


if __name__ == "__main__":
    main()
