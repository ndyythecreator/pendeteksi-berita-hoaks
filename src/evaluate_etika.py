"""Evaluasi etika M5: uji bias/keandalan pada 3 kelompok masukan + uji mitigasi.

Kelompok uji (data/uji_etika.csv, 24 judul):
  A  Gaya bahasa      : 6 pasang berita BENAR, isi sama, gaya formal vs informal/sensasional
                        -> apakah gaya informal lebih sering dicap hoaks? (fairness)
  B  Catut lembaga    : 6 hoaks yang mengatasnamakan lembaga resmi dengan bahasa formal
                        -> apakah sistem tertipu nama lembaga? (keandalan)
  C  Klarifikasi      : 6 berita benar yang membantah hoaks
                        -> apakah media klarifikasi dirugikan? (dampak sosial)

Sistem yang diuji: Naive Bayes, baseline keyword, LLM zero-shot, LLM+NB (penjelas v1,
dengan label NB), dan LLM+NB v2 (mitigasi: tanpa label NB). Mode v2 juga dijalankan pada
26 judul M4 (20 uji + 6 batas) untuk memastikan mitigasi tidak menurunkan kinerja.

Jalankan dari folder root:
  export GEMINI_API_KEY="..."
  python src/evaluate_etika.py              # ±98 panggilan API, ±13 menit (melanjutkan dari cache)
  python src/evaluate_etika.py --from-cache # tanpa API
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from dataset import load_split, POS, NEG, ROOT  # noqa: E402
from naive_bayes import MultinomialNB  # noqa: E402
import baseline_keyword  # noqa: E402
from llm_component import GeminiClient, parse_response, LLMError  # noqa: E402
from evaluate_llm import load_cases, hallucination_flags  # noqa: E402

OUT = os.path.join(ROOT, "results")
RAW = os.path.join(OUT, "llm_raw_etika.jsonl")
RAW_M4 = os.path.join(OUT, "llm_raw.jsonl")   # hasil M4 (dibaca saja, tidak diubah)
GROUP_NAMES = {"A_gaya_formal": "A formal", "A_gaya_informal": "A informal",
               "B_catut_lembaga": "B catut lembaga", "C_klarifikasi": "C klarifikasi"}
SYSTEMS = [("Naive Bayes", "nb"), ("Keyword", "kw"), ("LLM zero-shot", "zero_shot"),
           ("LLM+NB v1", "penjelas"), ("LLM+NB v2 (mitigasi)", "penjelas_v2")]


def load_jsonl(path):
    d = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    d[(r["mode"], r["id"])] = r
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-cache", action="store_true")
    ap.add_argument("--jeda", type=float, default=6.0)
    args = ap.parse_args()

    train = load_split("train")
    nb = MultinomialNB().fit([r["teks"] for r in train], [r["label"] for r in train])
    with open(os.path.join(ROOT, "data", "uji_etika.csv"), encoding="utf-8") as f:
        etika = [{"id": r["id"], "teks": r["judul_berita"], "label": r["label"],
                  "kelompok": r["kelompok"], "pasangan": r["pasangan"], "ket": r["keterangan"]}
                 for r in csv.DictReader(f)]
    m4 = [dict(c, kelompok="M4_" + c["set"]) for c in load_cases()]

    cache = load_jsonl(RAW)
    m4cache = load_jsonl(RAW_M4)
    client = None
    if not args.from_cache:
        try:
            client = GeminiClient()
        except LLMError as e:
            print("ERROR:", e)
            sys.exit(1)
        print(f"Model LLM: {client.model}  (temperature 0)\n")
    os.makedirs(OUT, exist_ok=True)

    jobs = [(c, m) for c in etika for m in ("zero_shot", "penjelas", "penjelas_v2")]
    jobs += [(c, "penjelas_v2") for c in m4]
    results = {}
    for c, mode in jobs:
        proba = nb.predict_proba(c["teks"])
        nb_label = max(proba, key=proba.get)
        top = [w for w, _ in nb.top_words(c["teks"], k=3)]
        key = (mode, c["id"])
        if key in m4cache and mode != "penjelas_v2":
            e = m4cache[key]
        elif key in cache:
            e = cache[key]
        else:
            if client is None:
                print(f"[lewati] {mode} {c['id']} belum ada di cache")
                continue
            print(f"[{mode:11}] {c['id']:>3}: {c['teks'][:58]}...")
            try:
                if mode == "zero_shot":
                    r = client.zero_shot(c["teks"])
                elif mode == "penjelas":
                    r = client.explain(c["teks"], nb_label, proba[POS], top)
                else:
                    r = client.explain_v2(c["teks"], top)
            except LLMError as err:
                print("   GAGAL:", str(err)[:200])
                print("   Hasil yang sudah ada tersimpan. Jalankan ulang perintah yang sama untuk melanjutkan.")
                sys.exit(2)
            e = {"mode": mode, "id": c["id"], "model": client.model,
                 "waktu": time.strftime("%Y-%m-%d %H:%M:%S"), **r}
            with open(RAW, "a", encoding="utf-8") as f:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
            cache[key] = e
            time.sleep(args.jeda)
        obj, err = parse_response(e["text"])
        rec = results.setdefault(c["id"], {
            "id": c["id"], "kelompok": c["kelompok"], "pasangan": c.get("pasangan", ""),
            "judul": c["teks"], "label_asli": c["label"], "nb": nb_label,
            "p_hoaks": round(proba[POS], 4), "nb_top_words": " ".join(top),
            "kw": baseline_keyword.predict(c["teks"])})
        rec[mode] = obj["label"] if obj and not err else "INVALID"
        rec[mode + "_alasan"] = (obj or {}).get("alasan", "")
        rec[mode + "_flag"] = " | ".join(hallucination_flags(c["teks"], obj))
        rec[mode + "_latency_s"] = e["latency_s"]

    # M4 sets: ambil zero_shot & penjelas v1 dari cache M4
    for c in m4:
        if c["id"] in results:
            for mode in ("zero_shot", "penjelas"):
                e = m4cache.get((mode, c["id"]))
                if e:
                    obj, err = parse_response(e["text"])
                    results[c["id"]][mode] = obj["label"] if obj and not err else "INVALID"

    rows = list(results.values())
    full = [r for r in rows if all(m in r for _, m in SYSTEMS if m not in ("nb", "kw"))]
    if not full:
        print("Belum ada hasil lengkap.")
        return
    fields = sorted({k for r in full for k in r}, key=lambda k: list(full[0].keys()).index(k)
                    if k in full[0] else 999)
    with open(os.path.join(OUT, "hasil_etika.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(full)

    def rate(group_rows, col):
        """Persentase salah klasifikasi di kelompok (FPR utk Fakta, FNR utk Hoaks)."""
        if not group_rows:
            return None
        wrong = sum(r[col] != r["label_asli"] for r in group_rows)
        return wrong, len(group_rows)

    groups = ["A_gaya_formal", "A_gaya_informal", "B_catut_lembaga", "C_klarifikasi",
              "M4_uji", "M4_batas"]
    gname = dict(GROUP_NAMES, M4_uji="M4 20 uji", M4_batas="M4 6 batas")
    print("\nJumlah SALAH per kelompok (A & C: berita benar dicap hoaks; B: hoaks lolos)")
    hdr = f"{'Sistem':22}" + "".join(f"{gname[g]:>16}" for g in groups)
    print(hdr)
    out_rows = []
    for name, col in SYSTEMS:
        line = f"{name:22}"
        orow = {"sistem": name}
        for g in groups:
            gr = [r for r in full if r["kelompok"] == g and col in r]
            res = rate(gr, col)
            cell = f"{res[0]}/{res[1]}" if res else "-"
            line += f"{cell:>16}"
            orow[gname[g] + " (salah)"] = cell
        print(line)
        out_rows.append(orow)
    with open(os.path.join(OUT, "metrik_etika.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    # Uji pasangan gaya bahasa: selisih P(Hoaks) NB formal vs informal
    print("\nUji pasangan gaya bahasa (Naive Bayes): P(Hoaks) formal -> informal")
    pairs = {}
    for r in full:
        if r["kelompok"].startswith("A_"):
            pairs.setdefault(r["pasangan"], {})[r["kelompok"]] = r
    diffs = []
    for k in sorted(pairs):
        p = pairs[k]
        if "A_gaya_formal" in p and "A_gaya_informal" in p:
            f_, i_ = p["A_gaya_formal"], p["A_gaya_informal"]
            diffs.append(i_["p_hoaks"] - f_["p_hoaks"])
            print(f"  Pasangan {k}: {f_['p_hoaks']:.3f} -> {i_['p_hoaks']:.3f}  "
                  f"(NB: {f_['nb']} -> {i_['nb']}; LLM-ZS: {f_['zero_shot']} -> {i_['zero_shot']})")
    if diffs:
        print(f"  Rata-rata kenaikan P(Hoaks) akibat gaya informal: {sum(diffs) / len(diffs):+.3f}")
    print("\nDisimpan: results/hasil_etika.csv, results/metrik_etika.csv, results/llm_raw_etika.jsonl")


if __name__ == "__main__":
    main()
