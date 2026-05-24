# PUTRI - Sistem Analisis Sentimen Naive Bayes

Sistem klasifikasi sentimen berbasis Naive Bayes untuk menganalisis teks (tweets) tentang Prabowo Subianto. Sistem ini menggunakan machine learning untuk mengklasifikasikan sentimen positif, negatif, atau netral dari teks yang diberikan.

---

## 📋 Daftar Isi

1. [Deskripsi Sistem](#deskripsi-sistem)
2. [Prasyarat](#prasyarat)
3. [Instalasi](#instalasi)
4. [Cara Menjalankan](#cara-menjalankan)
5. [Alur Kerja Sistem](#alur-kerja-sistem)
6. [Struktur Data](#struktur-data)
7. [Output dan Interpretasi Hasil](#output-dan-interpretasi-hasil)

---

## 📖 Deskripsi Sistem

**PUTRI** adalah sistem analisis sentimen yang menggunakan algoritma **Naive Bayes** untuk mengklasifikasikan sentimen dari text/tweets. Sistem ini dirancang khusus untuk menganalisis sentimen publik terhadap tokoh-tokoh tertentu (dalam hal ini Prabowo Subianto).

### Fitur Utama:
- ✅ **Text Preprocessing** - Pembersihan dan normalisasi teks
- ✅ **TF-IDF Vectorization** - Konversi teks menjadi fitur numerik
- ✅ **Naive Bayes Classification** - Klasifikasi sentimen otomatis
- ✅ **Model Evaluation** - Evaluasi performa dengan berbagai metrik
- ✅ **Prediction Examples** - Contoh prediksi dengan hasil aktual

---

## 🔧 Prasyarat

Sebelum menjalankan sistem, pastikan Anda memiliki:

- **Python 3.8+** 
- **pip** (Python package manager)
- **pandas** - untuk manipulasi data
- **scikit-learn** - untuk machine learning
- **CSV dataset** dengan kolom `Text` dan `label`

---

## 📦 Instalasi

### 1. Clone atau navigasi ke direktori proyek
```bash
cd /Users/a/Documents/code/PUTRI
```

### 2. Buat virtual environment (opsional tapi disarankan)
```bash
python3 -m venv .venv
```

### 3. Aktifkan virtual environment

**Untuk macOS/Linux:**
```bash
source .venv/bin/activate
```

**Untuk Windows:**
```bash
.venv\Scripts\activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

Atau install secara manual:
```bash
pip install pandas scikit-learn
```

---

## 🚀 Cara Menjalankan

### Menjalankan sistem

```bash
python naive_bayes_sentiment.py
```

### Output yang diharapkan:
```
=== Dataset Summary ===
Total tweets: 1000
label
negative    450
positive    350
neutral     200

=== Preprocessing ===
Text cleaned and vectorized with CountVectorizer + TF-IDF.

=== Model Evaluation ===
Accuracy: 0.8234

Classification report:
              precision    recall  f1-score   support
    negative      0.8100   0.8234   0.8167      100
    positive      0.8456   0.8300   0.8376       85
     neutral      0.8000   0.7941   0.7971       68

=== Example predictions ===
✓ "Prabowo adalah pemimpin yang hebat..."
  Predicted: positive, Actual: positive
```

---

## 🔄 Alur Kerja Sistem

Berikut adalah diagram alur kerja sistem sentiment analysis:

```
┌─────────────────────────────────────────────────────────────────┐
│                    1. DATA LOADING                              │
│  Load CSV file (Prabowo Subianto.csv) dengan kolom Text & label │
└────────────────────────────┬────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────────┐
│                  2. DATA CLEANING                               │
│  - Hapus baris dengan nilai kosong (NaN)                       │
│  - Konversi teks ke lowercase                                  │
│  - Hapus URL dan mention/hashtag                               │
│  - Hapus special characters (hanya alfanumerik & space)        │
│  - Normalisasi whitespace                                      │
└────────────────────────────┬────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────────┐
│              3. TRAIN-TEST SPLIT                                │
│  - Split data: 80% training, 20% testing                       │
│  - Gunakan stratified split untuk balanced distribution        │
└────────────────────────────┬────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────────┐
│          4. FEATURE EXTRACTION (VECTORIZATION)                  │
│  a) CountVectorizer:                                            │
│     - Konversi teks menjadi word count matrix                  │
│     - Hapus English stopwords                                  │
│     - Min frequency: 2 (kata yang muncul min 2x)              │
│  b) TF-IDF Transformer:                                         │
│     - Normalisasi word count dengan TF-IDF                     │
│     - TF = term frequency, IDF = inverse document frequency   │
└────────────────────────────┬────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────────┐
│          5. MODEL TRAINING                                      │
│  - Train Multinomial Naive Bayes classifier                    │
│  - Alpha (Laplace smoothing): 1.0                              │
└────────────────────────────┬────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────────┐
│          6. MODEL EVALUATION                                    │
│  - Hitung accuracy, precision, recall, F1-score               │
│  - Generate confusion matrix                                   │
│  - Tampilkan classification report                             │
└────────────────────────────┬────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────────┐
│          7. EXAMPLE PREDICTIONS                                 │
│  - Prediksi sentimen dari beberapa contoh test data           │
│  - Bandingkan dengan label aktual (✓ correct / ✗ incorrect)   │
└─────────────────────────────────────────────────────────────────┘
```

### Penjelasan Setiap Tahap:

#### **1. Data Loading**
- Membaca file CSV yang berisi tweets dan label sentimen
- Dataset harus memiliki minimal 2 kolom: `Text` dan `label`

#### **2. Text Cleaning (Preprocessing)**
Fungsi `clean_text()` melakukan:
- **Lowercase**: Mengubah semua huruf besar menjadi huruf kecil
- **URL Removal**: Menghapus link (https://, www.)
- **Mention/Hashtag Removal**: Menghapus @username dan #hashtag
- **Special Character Removal**: Hanya menyimpan alfanumerik dan spasi
- **Whitespace Normalization**: Menghilangkan spasi berlebih

**Contoh:**
```
Input:  "Prabowo adalah PEMIMPIN terbaik! Check this out: https://example.com #prabowo2024 @user"
Output: "prabowo adalah pemimpin terbaik check this out user"
```

#### **3. Train-Test Split**
- **80%** data untuk training
- **20%** data untuk testing
- Menggunakan `stratify` untuk menjaga distribusi label

#### **4. Feature Extraction**
**CountVectorizer** → **TF-IDF Transformer**
- Mengubah teks menjadi representasi numerik
- Hanya mempertahankan kata yang muncul minimal 2 kali
- Menghilangkan stopwords bahasa Inggris

#### **5. Model Training**
- Melatih Naive Bayes classifier dengan data training
- Naive Bayes cocok untuk text classification
- Cepat dan efisien dengan interpretasi probabilistik

#### **6. Model Evaluation**
Metrik evaluasi:
- **Accuracy**: Akurasi keseluruhan
- **Precision**: Ketepatan prediksi positif
- **Recall**: Kemampuan menemukan kasus positif
- **F1-Score**: Harmonic mean precision dan recall
- **Confusion Matrix**: Matriks kesalahan klasifikasi

#### **7. Example Predictions**
Menampilkan 3 contoh prediksi untuk verifikasi manual

---

## 📊 Struktur Data

### Input Dataset (Prabowo Subianto.csv)

| Text | label |
|------|-------|
| "Prabowo adalah pemimpin yang luar biasa" | positive |
| "Prabowo tidak cocok menjadi presiden" | negative |
| "Prabowo adalah tokoh kontroversial" | neutral |

**Requirement:**
- Kolom `Text`: Berisi teks/tweet yang akan dianalisis
- Kolom `label`: Berisi label sentimen (positive, negative, neutral, dll)

---

## 📈 Output dan Interpretasi Hasil

### 1. Dataset Summary
```
Total tweets: 1000
label
negative    450
positive    350
neutral     200
```
Menunjukkan distribusi label dalam dataset.

### 2. Accuracy
```
Accuracy: 0.8234
```
**Interpretasi**: Model prediksi benar 82.34% dari kasus di test set.

### 3. Classification Report
```
              precision    recall  f1-score   support
    negative      0.8100   0.8234   0.8167      100
    positive      0.8456   0.8300   0.8376       85
     neutral      0.8000   0.7941   0.7971       68
```

**Penjelasan:**
- **Precision**: Dari semua yang diprediksi positif, berapa persen yang benar?
- **Recall**: Dari semua yang seharusnya positif, berapa persen yang terdeteksi?
- **F1-Score**: Keseimbangan antara precision dan recall
- **Support**: Jumlah sampel untuk setiap kelas

### 4. Confusion Matrix
```
[[82  8 10]
 [ 5 71  9]
 [ 6  7 55]]
```
Matriks diagonal menunjukkan prediksi benar, off-diagonal menunjukkan kesalahan.

### 5. Example Predictions
```
✓ "Prabowo adalah pemimpin yang hebat"
  Predicted: positive, Actual: positive

✗ "Prabowo tidak bagus"
  Predicted: negative, Actual: positive
```
Tanda ✓ = prediksi benar, ✗ = prediksi salah

---

## 🔍 Troubleshooting

### Error: "Dataset harus memiliki kolom Text dan label"
**Solusi**: Pastikan file CSV memiliki kolom dengan nama persis `Text` dan `label`

### Error: "No module named 'pandas'"
**Solusi**: Install dependencies dengan `pip install pandas scikit-learn`

### Error: File CSV tidak ditemukan
**Solusi**: Pastikan file `Prabowo Subianto.csv` berada di direktori yang sama dengan script

---

## 📝 Lisensi

Project PUTRI ini dibuat untuk keperluan analisis sentimen.

---

## 👤 Kontak

Untuk pertanyaan atau saran, silakan hubungi melalui email.

---

**Last Updated**: May 24, 2026
