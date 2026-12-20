"""Modul praproses teks judul/isi berita.

Tahapan: case folding -> tautan jadi token_url -> tanda seru jadi token_seru
-> deret angka panjang jadi token_angka -> hapus tanda baca -> tokenisasi
-> hapus stopwords.
"""
import re

# Stopwords umum bahasa Indonesia (daftar ringkas, ditulis manual).
# Kata seperti "segera", "sebarkan", "anda" SENGAJA tidak dimasukkan karena
# menjadi indikator penting berita hoaks.
STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "pada",
    "atau", "juga", "ada", "akan", "sudah", "telah", "dalam", "adalah", "ya",
    "lagi", "jadi", "oleh", "bisa", "sebagai", "karena", "agar", "kami",
    "kita", "aku", "saya", "kamu", "nya", "pun", "lah", "kah", "si", "the",
}

# Pola tautan: http(s)://..., www..., atau domain.tld[/path]
URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|id|xyz|ly|me|co|org|info|us|io)\b(?:/\S*)?)",
    re.IGNORECASE,
)
# Deret angka >= 6 digit (nomor HP, rekening)
LONG_NUM_RE = re.compile(r"\b\d{6,}\b")
NON_ALNUM_RE = re.compile(r"[^a-z0-9_\s]")


def preprocess(text: str) -> list[str]:
    """Ubah teks berita mentah menjadi daftar token."""
    t = text.lower()                          # 1. case folding
    t = URL_RE.sub(" token_url ", t)          # 2. tautan -> token_url
    t = re.sub(r"!+", " token_seru ", t)      # 2b. tanda seru -> token_seru
    t = LONG_NUM_RE.sub(" token_angka ", t)   # 3. angka panjang -> token_angka
    t = NON_ALNUM_RE.sub(" ", t)              # 4. hapus tanda baca
    tokens = t.split()                        # 5. tokenisasi
    return [w for w in tokens if w not in STOPWORDS]  # 6. stopwords


if __name__ == "__main__":
    contoh = "VIRAL!! Minum air kelapa bisa sembuhkan darah tinggi, sebarkan! s.id/info"
    print(contoh)
    print(preprocess(contoh))
