# ABSA Ulasan Kafe — Malang & Jawa Timur (Dashboard Interaktif)

Dashboard web interaktif untuk visualisasi, eksplorasi, dan evaluasi proyek **Aspect-Based Sentiment Analysis (ABSA)** pada ulasan Google Maps kafe di wilayah Malang dan Jawa Timur. Proyek ini membandingkan tiga paradigma pemodelan — **Machine Learning Klasik (Decision Tree)**, **Deep Learning (RNN & LSTM)**, dan **Transfer Learning (IndoBERT)** — pada empat skenario dataset (Original dan tiga teknik augmentasi teks).

**Live Dashboard:** [https://absa-dashboard-bilvwjnhwkrkf4jzznxcjo.streamlit.app/](https://absa-dashboard-bilvwjnhwkrkf4jzznxcjo.streamlit.app/)

---

## 1. Latar Belakang & Ruang Lingkup

Pertumbuhan industri kafe menghasilkan puluhan ribu ulasan pelanggan yang tidak terstruktur. Satu ulasan sering memuat sentimen berbeda untuk aspek yang berbeda (misalnya makanan dipuji, tetapi pelayanan atau parkir dikritik). Sistem ABSA ini memetakan setiap ulasan secara otomatis ke dalam **7 aspek layanan** dan **4 kelas sentimen**:

* **7 Aspek Target:** `makanan_minuman`, `pelayanan`, `harga`, `suasana`, `fasilitas`, `lokasi_parkir`, dan `jam_operasional`.
* **4 Kelas Sentimen:** `positif`, `negatif`, `netral`, dan `tidak terkategori`.

---

## 2. Ringkasan Pipeline Data & Augmentasi

1. **Anotasi Manual (Gold Data):** 300 ulasan × 7 aspek (2.100 pasangan) dilabeli oleh 3 anotator dengan tingkat kesepakatan gabungan **Fleiss' Kappa = 0,6070** (*moderate–substantial*).
2. **Pembersihan & Pelabelan Gabungan (Silver Labeling):** Dari 31.702 ulasan mentah diperoleh **29.382 ulasan unik bersih** yang diberi label 7 aspek menggunakan pelabel acuan netral (`TF-IDF + Logistic Regression`, dilatih ulang pada seluruh data gold), dengan prioritas penuh pada label manual.
3. **Pembagian Data & Format Long:** Split dilakukan pada level ulasan (`80% train / 10% val / 10% test`, `SEED = 42`) untuk mencegah kebocoran antar-aspek, lalu diperluas ke format long (×7 aspek):
   * **A — Original (`train_ori`):** 164.535 baris
   * **B — Back Translation (ID → JP → ID, NLLB-200):** 328.930 baris
   * **C — Semantic Insertion (Masked LM IndoBERT):** 327.985 baris
   * **D — Random Deletion (`p = 0,10`):** 270.578 baris
   * **Validation & Test (asli, tanpa augmentasi):** 20.566 baris validasi & 20.566 baris uji bersih.

---

## 3. Ringkasan Hasil Evaluasi Model (Test Set)

### Perbandingan Macro-F1 Lintas 5 Pendekatan

| Kondisi Dataset | Decision Tree Terbaik | RNN | LSTM | IndoBERT + LoRA | **IndoBERT Full** | Selisih Full − LoRA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| A. Original | 0.6728 *(TF-IDF)* | 0.4886 | 0.7317 | 0.7487 | **0.8134** | +0.0647 |
| B. Back Translation | 0.6667 *(BoW)* | 0.4901 | 0.6912 | 0.7221 | **0.7898** | +0.0677 |
| C. Semantic Insertion | 0.6685 *(BoW)* | 0.5044 | 0.7223 | 0.7808 | **0.8320** | +0.0512 |
| D. Random Deletion | 0.6665 *(BoW)* | 0.5086 | 0.7232 | 0.7568 | **0.8172** | +0.0604 |
| **Rata-rata Lintas Kondisi** | **0.6686** | **0.4979** | **0.7171** | **0.7521** | **0.8131** | **+0.0610** |

* **Model Terbaik Keseluruhan:** `C_IndoBERT` (Full Fine-Tuning + Semantic Insertion) — **Test Macro-F1 `0.8320`**, **Test Accuracy `92,78%`**, **Weighted-F1 `0.9282`**.
* **Model Terbaik Efisien (PEFT):** `C_IndoBERT_LoRA` (`r=16`, `lora_alpha=32`, hanya **0,71% parameter** / 887.812 parameter dilatih, ukuran adaptor **3,56 MB**, GPU peak ~1,6 GB) — **Test Macro-F1 `0.7808`**, **Test Accuracy `89,84%`**.

### Performa Model Terbaik Keseluruhan (`C_IndoBERT`)

Dipilih berdasarkan **validation Macro-F1 tertinggi (`0.8186`)**:

| Metrik / Kelas | Nilai (Test Set — 20.566 baris) |
| :--- | :---: |
| **Model & Kondisi** | `indobenchmark/indobert-base-p1` + Semantic Insertion |
| **Test Accuracy** | **92,78%** (`0.9278`) |
| **Test Macro-F1** | **0.8320** |
| **Test Weighted-F1** | **0.9282** |
| F1 — `positif` (4.058 data) | `0.8652` |
| F1 — `negatif` (578 data) | `0.7403` |
| F1 — `netral` (638 data) | `0.7634` |
| F1 — `tidak terkategori` (15.292 data) | `0.9589` |

---

## 4. Fitur Dashboard

Dashboard dibangun menggunakan **Streamlit** dan **Plotly** dengan 3 halaman utama:

1. **Overview & Analitik Kafe**
   * Filter dinamis berdasarkan **Wilayah** dan **Nama Kafe**.
   * 4 KPI utama: Total Ulasan, Rasio Sentimen Positif, Aspek Paling Dipuji, dan Aspek Paling Dikeluhkan.
   * Grafik *Stacked Horizontal Bar* distribusi sentimen (`positif`, `netral`, `negatif`) per 7 aspek.
   * *Radar Chart* perbandingan profil kekuatan 7 aspek kafe terpilih terhadap rata-rata seluruh kafe.
   * *Explorer* daftar ulasan pelanggan dengan filter aspek, sentimen, dan pencarian kata kunci.

2. **Rekomendasi Kafe**
   * Pemilihan kombinasi **Aspek Prioritas**, filter **Wilayah**, dan batas **Minimal Ulasan**.
   * Grafik & tabel peringkat **Top 10 Kafe** terbaik sesuai prioritas pengunjung.
   * Cuplikan ulasan **positif** dan **negatif** nyata dari kafe yang dipilih pada Top 10.

3. **Benchmark & Evaluasi Model**
   * Ringkasan KPI model terbaik (`C_IndoBERT`).
   * Grafik perbandingan interaktif **Decision Tree vs. RNN vs. LSTM vs. IndoBERT** (dapat berganti metrik: `Macro-F1`, `Test Accuracy`, `Weighted-F1`).
   * Grafik perbandingan **F1-Score per Kelas** dan **Kurva Dinamika Pelatihan (4 Epoch)** untuk seluruh eksperimen IndoBERT (A–D).
   * Tabel rekap lengkap 4 eksperimen IndoBERT dan rata-rata performa lintas 4 kondisi dataset.

---

## 5. Struktur Repository

```text
.
├── .streamlit/
│   └── config.toml                 # Konfigurasi tema dark purple Streamlit
├── data/
│   └── hasil_absa_semua_data.csv   # Dataset ulasan & hasil klasifikasi 7 aspek
├── app.py                          # Aplikasi utama dashboard Streamlit
├── requirements.txt                # Dependensi Python untuk deploy
└── README.md                       # Dokumentasi proyek
```

---

## 6. Teknologi yang Digunakan

* **Dashboard & Visualisasi:** Python, Streamlit, Plotly, Pandas, NumPy
* **Pemodelan (Eksperimen):** Scikit-learn (Decision Tree, TF-IDF, BoW, N-gram), TensorFlow/Keras (SimpleRNN, LSTM), PyTorch & Hugging Face Transformers (`indobenchmark/indobert-base-p1`)
* **Deployment:** Streamlit Community Cloud

---

## 7. Cara Menjalankan Secara Lokal

```bash
# 1. Clone repository
git clone https://github.com/Tiaaadf/ABSA-dashboard.git
cd ABSA-dashboard

# 2. (Opsional) Buat dan aktifkan virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependensi
pip install -r requirements.txt

# 4. Jalankan dashboard
streamlit run app.py
```

Dashboard akan terbuka otomatis di browser pada `http://localhost:8501`.
