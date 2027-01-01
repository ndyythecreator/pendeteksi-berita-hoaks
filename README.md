# Pendeteksi Berita Hoaks Berbahasa Indonesia
Sistem ini mengklasifikasikan judul berita berbahasa Indonesia ke dalam kategori **`Hoaks`** atau **`Fakta`** menggunakan Multinomial Naive Bayes, dengan LLM sebagai pembanding dan penjelas alasan (M4).

## Prototipe v1 (Milestone 3)

Kelompok H — Kecerdasan Artifisial (52336), Kelas CS3
Teknik AI inti: **Multinomial Naive Bayes** (ditulis dari nol, tanpa scikit-learn)

## Kebutuhan
- Python 3.9 atau lebih baru
- Tidak ada pustaka tambahan (hanya pustaka standar Python)

## Struktur
```
data/dataset_berita.csv   50 judul berita: 30 train (15/15), 20 test (10/10)
data/kasus_batas.csv      6 kasus batas tambahan
src/dataset.py            pembaca dataset (pemisahan train/test)
src/preprocess.py         praproses: case folding, token_url, token_seru, token_angka, tanda baca, stopwords
src/naive_bayes.py        Multinomial NB + Laplace smoothing (alpha=1) + log-posterior
src/baseline_keyword.py   baseline rule-based keyword matching
src/evaluate.py           uji awal 20 kasus + metrik + perbandingan baseline
src/test_kasus_batas.py   uji kasus batas
src/predict.py            klasifikasi satu judul berita dari baris perintah
src/llm_component.py      komponen LLM (Google Gemini): zero-shot + penjelas alasan
src/evaluate_llm.py       evaluasi M4: NB vs keyword vs LLM vs LLM+NB, biaya & latensi
src/evaluate_etika.py     evaluasi etika M5: uji bias gaya bahasa, pencatutan lembaga, berita klarifikasi + uji mitigasi
data/uji_etika.csv        24 judul uji etika (3 kelompok)
results/                  keluaran uji (dibuat otomatis)
```

## Cara menjalankan
Jalankan dari folder root repositori (di Mac gunakan `python3`):

```bash
# 1. Uji awal pada 20 kasus uji (hasil per kasus + metrik)
python src/evaluate.py

# 2. Uji kasus batas
python src/test_kasus_batas.py

# 3. Klasifikasi satu judul berita
python src/predict.py "Heboh! Minum teh hijau terbukti sembuhkan kanker, sebarkan"

# 4. Mode interaktif
python src/predict.py

# 5. Dengan penjelasan LLM (mode penjelas v2; butuh GEMINI_API_KEY)
python src/predict.py --llm "Heboh! Minum teh hijau terbukti sembuhkan kanker, sebarkan"
```
Setiap hasil disertai pesan peringatan bahwa sistem menilai pola bahasa judul, bukan memverifikasi fakta.

## Contoh keluaran
```
Berita  : Heboh! Minum teh hijau terbukti sembuhkan kanker, sebarkan
Token   : ['heboh', 'token_seru', 'minum', 'teh', 'hijau', 'terbukti', 'sembuhkan', 'kanker', 'sebarkan']
Prediksi: Hoaks
P(Hoaks) = 0.9995 | P(Fakta) = 0.0005
Kata paling khas hoaks: token_seru, minum, terbukti
```

## Hasil uji awal (M3)
| Metrik | Naive Bayes | Baseline keyword |
|---|---|---|
| Akurasi | 0.95 | 0.80 |
| Precision | 0.91 | 1.00 |
| Recall | 1.00 | 0.60 |
| F1 | 0.95 | 0.75 |
| FPR | 0.10 | 0.00 |

Naive Bayes berhasil pada 19 dari 20 kasus uji (gagal pada ID 47, berita klarifikasi hoaks).
Kasus batas: Naive Bayes benar 2 dari 6.
Detail per kasus ada di `results/hasil_uji_awal.csv` dan `results/hasil_kasus_batas.csv`.

## Catatan dataset
Dataset disusun mandiri oleh kelompok sebagai contoh sintetis yang meniru pola judul berita hoaks dan berita faktual. Isinya bukan kutipan berita sungguhan dan tidak boleh dipakai sebagai sumber informasi.

## Komponen LLM (Milestone 4)
LLM yang dipakai: **Google Gemini API** (tier gratis). Dua peran:
1. **Zero-shot** — LLM mengklasifikasikan judul tanpa bantuan Naive Bayes (pembanding).
2. **Penjelas (LLM + NB)** — LLM menerima judul + hasil Naive Bayes (label, P(Hoaks), kata pendorong),
   lalu memberi label akhir dan penjelasan singkat untuk pengguna.

### Menyiapkan API key
1. Buat API key di https://aistudio.google.com/apikey (login akun Google).
2. Atur di Terminal (berlaku untuk jendela Terminal itu saja). **Jangan tulis key di kode atau commit ke GitHub.**
```bash
export GEMINI_API_KEY="isi_api_key"      # Mac/Linux
set GEMINI_API_KEY=isi_api_key           # Windows CMD
```
Opsional: pilih model tertentu dengan `export GEMINI_MODEL="nama-model"`. Jika tidak diatur,
program otomatis memilih model *flash-lite*/*flash* yang tersedia.

### Menjalankan
```bash
# Uji koneksi dengan satu judul
python src/llm_component.py "VIRAL! Minum air garam sembuhkan semua penyakit, sebarkan"

# Evaluasi lengkap: 20 kasus uji + 6 kasus batas, 2 mode LLM (52 panggilan, ±6 menit)
python src/evaluate_llm.py

# Hitung ulang metrik dari jawaban LLM yang sudah tersimpan (tanpa API key)
python src/evaluate_llm.py --from-cache
```
Jawaban mentah LLM tersimpan di `results/llm_raw.jsonl`, sehingga hasil evaluasi dapat diperiksa
dan dihitung ulang tanpa memanggil API. Jika kuota habis di tengah jalan, jalankan ulang perintah
yang sama — program melanjutkan dari judul terakhir.

Keluaran: `results/hasil_llm.csv` (per kasus, termasuk alasan dan tanda kemungkinan halusinasi),
`results/metrik_m4.csv` (metrik keempat sistem), `results/biaya_llm.csv` (latensi, token, biaya).

## Evaluasi Etika (Milestone 5)
`data/uji_etika.csv` berisi 24 judul dalam tiga kelompok:

| Kelompok | Isi | Pertanyaan etika |
|---|---|---|
| A | 6 pasang berita **benar**, isi sama, ditulis formal vs informal/sensasional | Apakah gaya bahasa informal lebih sering dicap hoaks? (fairness) |
| B | 6 hoaks yang **mengatasnamakan lembaga resmi** dengan bahasa formal | Apakah sistem tertipu nama lembaga? (keandalan) |
| C | 6 berita **klarifikasi** yang membantah hoaks | Apakah media klarifikasi dirugikan? (dampak sosial) |

Mitigasi yang diterapkan: **prompt penjelas v2** (`HYBRID_V2_TEMPLATE` di `llm_component.py`) yang tidak memberi
tahu label dan probabilitas Naive Bayes, agar LLM tidak ikut-ikutan keputusan Naive Bayes yang salah (anchoring),
serta **pesan peringatan** (`DISCLAIMER`) bahwa hasil sistem bukan verifikasi fakta.

```bash
export GEMINI_API_KEY="isi_api_key"       # Windows CMD: set GEMINI_API_KEY=isi_api_key
python src/evaluate_etika.py               # ±98 panggilan API, ±13 menit
python src/evaluate_etika.py --from-cache  # hitung ulang tanpa API
```
Keluaran: `results/hasil_etika.csv` (per judul), `results/metrik_etika.csv` (jumlah salah per kelompok),
`results/llm_raw_etika.jsonl` (jawaban mentah LLM).
