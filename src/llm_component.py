"""Komponen Generative AI (LLM) untuk M4 — memakai Google Gemini API.

Dua peran LLM (sesuai rencana M3 bagian 5):
  (a) ZERO-SHOT  : LLM mengklasifikasikan judul berita tanpa informasi dari
                   Naive Bayes -> dipakai sebagai pembanding (baseline generatif).
  (b) PENJELAS   : LLM menerima judul + hasil Naive Bayes (label, P(Hoaks),
                   kata pendorong) lalu menyusun penjelasan singkat bagi pengguna
                   dan boleh memberi label akhir yang berbeda bila NB keliru.

API key dibaca dari variabel lingkungan GEMINI_API_KEY (JANGAN ditulis di kode
atau di-commit ke GitHub). Model dipilih dari GEMINI_MODEL; jika kosong, kode
otomatis memilih model "flash-lite"/"flash" yang tersedia di akun.

Hanya memakai pustaka standar Python (urllib, json).
"""
import json
import os
import time
import urllib.error
import urllib.request

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
LABELS = ("Hoaks", "Fakta")

SYSTEM_PROMPT = (
    "Kamu adalah asisten literasi berita berbahasa Indonesia. "
    "Tugasmu menilai apakah sebuah JUDUL berita berpola hoaks atau berita faktual, "
    "hanya berdasarkan isi judul itu sendiri. Kamu tidak boleh menyebut sumber, data, "
    "atau fakta yang tidak tertulis di judul. Jawab HANYA dalam JSON yang valid."
)

ZERO_SHOT_TEMPLATE = """Klasifikasikan judul berita berikut sebagai "Hoaks" atau "Fakta".

Judul: "{judul}"

Format jawaban (JSON):
{{"label": "Hoaks" atau "Fakta", "alasan": "maksimal 2 kalimat", "indikator": ["kata/frasa dari judul yang menjadi petunjuk"]}}"""

HYBRID_TEMPLATE = """Sebuah model Naive Bayes sudah menganalisis judul berita berikut.

Judul: "{judul}"
Hasil Naive Bayes: {nb_label} (P(Hoaks) = {p_hoaks:.2f})
Kata yang paling mendorong ke Hoaks menurut Naive Bayes: {top_words}

Tugasmu:
1. Tentukan label akhir "Hoaks" atau "Fakta". Kamu BOLEH berbeda dari Naive Bayes jika
   konteks kalimat menunjukkan Naive Bayes keliru (misalnya berita klarifikasi atau imbauan
   resmi yang membahas hoaks).
2. Jelaskan alasannya kepada pengguna awam dalam maksimal 2 kalimat.
3. Sebutkan indikator berupa kata/frasa yang benar-benar ada di judul.

Format jawaban (JSON):
{{"label": "Hoaks" atau "Fakta", "setuju_dengan_nb": true atau false, "alasan": "...", "indikator": ["..."]}}"""


# Mitigasi M5 (anti-anchoring): LLM hanya diberi kata yang menurut Naive Bayes
# mencurigakan, TANPA label dan probabilitas Naive Bayes, agar penilaian LLM
# tidak ikut-ikutan keputusan Naive Bayes yang keliru.
HYBRID_V2_TEMPLATE = """Nilai judul berita berikut.

Judul: "{judul}"
Catatan dari model statistik: kata-kata berikut sering muncul pada berita hoaks di data latih: {top_words}.
Kata-kata ini hanya petunjuk gaya bahasa, BUKAN bukti bahwa judul ini hoaks. Nilailah makna kalimatnya:
berita klarifikasi, bantahan, imbauan resmi, atau berita benar yang ditulis santai/sensasional tetap "Fakta".

Tugasmu:
1. Tentukan label "Hoaks" atau "Fakta".
2. Jelaskan alasannya kepada pengguna awam dalam maksimal 2 kalimat.
3. Sebutkan indikator berupa kata/frasa yang benar-benar ada di judul.

Format jawaban (JSON):
{{"label": "Hoaks" atau "Fakta", "alasan": "...", "indikator": ["..."]}}"""

DISCLAIMER = ("Hasil ini adalah penilaian otomatis berdasarkan pola bahasa judul, bukan verifikasi fakta. "
              "Cek kebenarannya di sumber resmi atau situs cek fakta sebelum membagikan.")


class LLMError(Exception):
    pass


def _http(method, url, key, body=None, timeout=60):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json",
                                          "x-goog-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:500]
        raise LLMError(f"HTTP {e.code}: {detail}") from None
    except urllib.error.URLError as e:
        raise LLMError(f"Tidak bisa terhubung ke Gemini API: {e.reason}") from None


def get_api_key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise LLMError(
            "GEMINI_API_KEY belum diatur. Jalankan dulu:\n"
            '  export GEMINI_API_KEY="isi_api_key_kamu"   (Mac/Linux)\n'
            '  set GEMINI_API_KEY=isi_api_key_kamu        (Windows CMD)')
    return key


def list_models(key=None):
    """Daftar model yang mendukung generateContent di akun ini."""
    key = key or get_api_key()
    out = []
    url = f"{API_BASE}/models?pageSize=200"
    data = _http("GET", url, key)
    for m in data.get("models", []):
        if "generateContent" in m.get("supportedGenerationMethods", []):
            out.append(m["name"].replace("models/", ""))
    return out


def choose_model(key=None):
    """GEMINI_MODEL bila diatur; jika tidak, pilih flash-lite lalu flash (bukan preview/exp)."""
    env = os.environ.get("GEMINI_MODEL", "").strip()
    if env:
        return env
    models = list_models(key)
    stable = [m for m in models if not any(x in m for x in ("preview", "exp", "live", "tts",
                                                            "image", "audio", "transcribe",
                                                            "embedding", "thinking"))]
    for pref in ("flash-lite", "flash"):
        cands = sorted([m for m in stable if pref in m], reverse=True)
        if cands:
            return cands[0]
    if models:
        return models[0]
    raise LLMError("Tidak ada model Gemini yang tersedia untuk API key ini.")


def parse_response(text):
    """Ambil objek JSON dari teks keluaran LLM. Kembalikan (dict|None, pesan_error)."""
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):] if "{" in t else t
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end == -1:
        return None, "tidak ada JSON"
    try:
        obj = json.loads(t[start:end + 1])
    except json.JSONDecodeError as e:
        return None, f"JSON tidak valid: {e.msg}"
    label = str(obj.get("label", "")).strip().capitalize()
    if label not in LABELS:
        return obj, f"label tidak valid: {obj.get('label')!r}"
    obj["label"] = label
    if not isinstance(obj.get("indikator", []), list):
        obj["indikator"] = [str(obj.get("indikator"))]
    return obj, ""


class GeminiClient:
    def __init__(self, model=None, temperature=0.0, max_retries=4):
        self.key = get_api_key()
        self.model = model or choose_model(self.key)
        self.temperature = temperature
        self.max_retries = max_retries

    def generate(self, prompt):
        """Kirim prompt. Kembalikan dict: text, latency_s, input_tokens, output_tokens."""
        url = f"{API_BASE}/models/{self.model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": self.temperature,
                                 "responseMimeType": "application/json",
                                 "maxOutputTokens": 2048},
        }
        wait = 10
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                data = _http("POST", url, self.key, body)
            except LLMError as e:
                msg = str(e)
                if ("HTTP 429" in msg or "HTTP 503" in msg or "HTTP 500" in msg) and attempt < self.max_retries:
                    print(f"   (batas kuota/server sibuk, menunggu {wait} detik lalu coba lagi...)")
                    time.sleep(wait)
                    wait *= 2
                    continue
                raise
            latency = time.perf_counter() - t0
            cands = data.get("candidates") or []
            parts = (cands[0].get("content", {}).get("parts") if cands else None) or []
            text = "".join(p.get("text", "") for p in parts)
            usage = data.get("usageMetadata", {})
            return {"text": text, "latency_s": round(latency, 3),
                    "input_tokens": usage.get("promptTokenCount", 0),
                    "output_tokens": usage.get("candidatesTokenCount", 0)
                    + usage.get("thoughtsTokenCount", 0),
                    "finish_reason": cands[0].get("finishReason", "") if cands else "NO_CANDIDATE"}
        raise LLMError("Gagal setelah beberapa kali mencoba.")

    def zero_shot(self, judul):
        return self.generate(ZERO_SHOT_TEMPLATE.format(judul=judul))

    def explain(self, judul, nb_label, p_hoaks, top_words):
        return self.generate(HYBRID_TEMPLATE.format(
            judul=judul, nb_label=nb_label, p_hoaks=p_hoaks,
            top_words=", ".join(top_words) if top_words else "-"))

    def explain_v2(self, judul, top_words):
        return self.generate(HYBRID_V2_TEMPLATE.format(
            judul=judul, top_words=", ".join(top_words) if top_words else "-"))


if __name__ == "__main__":
    # Uji cepat koneksi:  python src/llm_component.py "judul berita"
    import sys
    client = GeminiClient()
    print("Model:", client.model)
    judul = " ".join(sys.argv[1:]) or "VIRAL! Minum air garam hangat sembuhkan semua penyakit, sebarkan"
    r = client.zero_shot(judul)
    print("Keluaran mentah:", r["text"])
    print("Hasil parsing  :", parse_response(r["text"]))
    print(f"Latensi {r['latency_s']} s | token masuk {r['input_tokens']} | token keluar {r['output_tokens']}")
