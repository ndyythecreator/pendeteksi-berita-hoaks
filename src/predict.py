"""Klasifikasi satu judul berita dari baris perintah (dipakai juga untuk demo).

Contoh:
  python src/predict.py "VIRAL! Minum air garam sembuhkan semua penyakit"
  python src/predict.py --llm "VIRAL! Minum air garam sembuhkan semua penyakit"   # + penjelasan LLM (butuh GEMINI_API_KEY)
Tanpa judul -> mode interaktif.

Dengan --llm, label akhir diambil dari LLM mode penjelas v2 (mitigasi anchoring: LLM hanya
diberi kata pendorong dari Naive Bayes, tanpa label/probabilitasnya). Setiap hasil selalu
disertai pesan peringatan bahwa sistem bukan alat verifikasi fakta.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from naive_bayes import MultinomialNB  # noqa: E402
from preprocess import preprocess  # noqa: E402
from llm_component import DISCLAIMER, parse_response  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model():
    from dataset import load_split
    train = load_split("train")
    return MultinomialNB().fit([r["teks"] for r in train], [r["label"] for r in train])


def show(model, text, client=None):
    proba = model.predict_proba(text)
    label = max(proba, key=proba.get)
    top = [w for w, _ in model.top_words(text)]
    print(f"\nBerita  : {text}")
    print(f"Token   : {preprocess(text)}")
    print(f"Naive Bayes: {label}  (P(Hoaks) = {proba['Hoaks']:.4f} | P(Fakta) = {proba['Fakta']:.4f})")
    print("Kata paling khas hoaks: " + ", ".join(top))
    if client is not None:
        try:
            r = client.explain_v2(text, top)
            obj, err = parse_response(r["text"])
        except Exception as e:  # koneksi/kuota: sistem tetap memberi hasil Naive Bayes
            print(f"LLM tidak dapat dihubungi ({str(e)[:80]}). Hasil di atas hanya dari Naive Bayes.")
        else:
            if err:
                print(f"Jawaban LLM tidak valid ({err}). Hasil di atas hanya dari Naive Bayes.")
            else:
                print(f"\nLabel akhir (LLM): {obj['label']}"
                      + ("" if obj["label"] == label else "  <- berbeda dari Naive Bayes"))
                print(f"Alasan   : {obj.get('alasan', '')}")
                print(f"Indikator: {', '.join(map(str, obj.get('indikator', []) or []))}")
                print(f"(model {client.model}, {r['latency_s']} s)")
    print(f"\nCatatan: {DISCLAIMER}")


if __name__ == "__main__":
    args = sys.argv[1:]
    client = None
    if args and args[0] == "--llm":
        args = args[1:]
        from llm_component import GeminiClient
        client = GeminiClient()
    m = load_model()
    if args:
        show(m, " ".join(args), client)
    else:
        print("Ketik judul berita (kosongkan untuk keluar).")
        while True:
            t = input("> ").strip()
            if not t:
                break
            show(m, t, client)
