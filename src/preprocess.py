"""Modul praproses teks SMS (sesuai rancangan M2, bagian 1 poin 1).

Tahapan: case folding -> ganti tautan jadi token_url -> ganti deret angka
panjang jadi token_angka -> hapus tanda baca -> tokenisasi -> hapus stopwords.
"""
import re

# Stopwords umum bahasa Indonesia (daftar ringkas, ditulis manual).
# Kata seperti "segera", "klik", "anda" SENGAJA tidak dimasukkan karena
# menjadi indikator penting pesan penipuan.
STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "pada",
    "atau", "juga", "ada", "akan", "sudah", "telah", "dalam", "adalah", "ya",
    "lagi", "jadi", "oleh", "bisa", "sebagai", "karena", "agar", "kami",
    "kita", "aku", "saya", "kamu", "nya", "pun", "lah", "kah", "si", "the",
}

# Pola tautan: http(s)://..., www..., atau domain.tld[/path]
URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|id|xyz|ly|me|co|org|info)\b(?:/\S*)?)",
    re.IGNORECASE,
)
# Deret angka >= 6 digit (nomor HP, rekening, kode OTP)
LONG_NUM_RE = re.compile(r"\b\d{6,}\b")
NON_ALNUM_RE = re.compile(r"[^a-z0-9_\s]")


def preprocess(text: str) -> list[str]:
    """Ubah teks SMS mentah menjadi daftar token."""
    t = text.lower()                          # 1. case folding
    t = URL_RE.sub(" token_url ", t)          # 2. tautan -> token_url
    t = LONG_NUM_RE.sub(" token_angka ", t)   # 3. angka panjang -> token_angka
    t = NON_ALNUM_RE.sub(" ", t)              # 4. hapus tanda baca
    tokens = t.split()                        # 5. tokenisasi
    return [w for w in tokens if w not in STOPWORDS]  # 6. stopwords


if __name__ == "__main__":
    contoh = "Selamat no anda terpilih menang undian Rp50jt info klik bit.ly/klaim-hdh"
    print(contoh)
    print(preprocess(contoh))
