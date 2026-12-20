# penyaring-sms-penipuan
Sistem ini dirancang untuk menyaring pesan singkat (SMS) berbahasa Indonesia ke dalam kategori **`Penipuan`** atau **`Normal`**.

## Prototipe v1 (Milestone 3)

Kelompok H — Kecerdasan Artifisial (52336), Kelas CS3
Teknik AI inti: **Multinomial Naive Bayes** (ditulis dari nol, tanpa scikit-learn)

## Kebutuhan
- Python 3.9 atau lebih baru
- Tidak ada pustaka tambahan (hanya pustaka standar Python)

## Struktur
```
data/dataset_sms.csv      50 SMS: 30 train (15/15), 20 test (10/10)
data/kasus_batas.csv      6 kasus batas tambahan
src/dataset.py            pembaca dataset (pemisahan train/test)
src/preprocess.py         praproses: case folding, token_url, token_angka, tanda baca, stopwords
src/naive_bayes.py        Multinomial NB + Laplace smoothing (alpha=1) + log-posterior
src/baseline_keyword.py   baseline rule-based keyword matching
src/evaluate.py           uji awal 20 kasus + metrik + perbandingan baseline
src/test_kasus_batas.py   uji kasus batas
src/predict.py            klasifikasi SMS dari baris perintah
results/                  keluaran uji (dibuat otomatis)
```

## Cara menjalankan
Jalankan dari folder root repositori:

```bash
# 1. Uji awal pada 20 kasus uji (hasil per kasus + metrik)
python src/evaluate.py

# 2. Uji kasus batas
python src/test_kasus_batas.py

# 3. Klasifikasi satu SMS
python src/predict.py "Selamat anda menang undian Rp50jt klik bit.ly/abc"

# 4. Mode interaktif
python src/predict.py
```

## Contoh keluaran
```
SMS     : Jangan berikan kode OTP 849201 kepada siapapun
Token   : ['jangan', 'berikan', 'kode', 'otp', 'token_angka', 'kepada', 'siapapun']
Prediksi: Normal
P(Penipuan) = 0.0080 | P(Normal) = 0.9920
```

## Hasil uji awal (M3)
| Metrik | Naive Bayes | Baseline keyword |
|---|---|---|
| Akurasi | 1.00 | 0.70 |
| Precision | 1.00 | 1.00 |
| Recall | 1.00 | 0.40 |
| F1 | 1.00 | 0.57 |
| FPR | 0.00 | 0.00 |

Kasus batas: Naive Bayes benar 4 dari 6 (gagal pada B02 dan B04).
Detail per kasus ada di `results/hasil_uji_awal.csv` dan `results/hasil_kasus_batas.csv`.

## Rencana M4
Komponen LLM (pembanding zero-shot + penjelas alasan) ditambahkan di `src/llm_component.py`.
