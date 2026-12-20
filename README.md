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
```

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

## Rencana M4
Komponen LLM (pembanding zero-shot + penjelas alasan) ditambahkan di `src/llm_component.py`.
