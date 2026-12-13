# ABSA Ulasan Kafe — Jawa Timur (Dashboard Interaktif)

Dashboard web interaktif untuk visualisasi, eksplorasi, metodologi pipeline data, dan evaluasi proyek **Aspect-Based Sentiment Analysis (ABSA) Ulasan Kafe di Jawa Timur Menggunakan Machine Learning, Deep Learning, dan Transfer Learning (IndoBERT)**. Proyek ini membandingkan **5 pendekatan pemodelan** lintas **4 kondisi dataset** dengan total **28 percobaan** (12 Machine Learning Klasik, 8 Deep Learning, dan 8 Transfer Learning).

**Live Dashboard:** [https://absa-dashboard-bilvwjnhwkrkf4jzznxcjo.streamlit.app/](https://absa-dashboard-bilvwjnhwkrkf4jzznxcjo.streamlit.app/)

### Tim Penyusun

* **Andini Wardaningrum** — `202310370311453`
* **Tia Dwi Febrianti** — `202310370311460`
* **Jelita Aufashshifaari Zahda Putri Prayitno** — `202310370311464`

---

## 1. Latar Belakang & Ruang Lingkup

Pertumbuhan industri kafe di Malang dan Jawa Timur menghasilkan puluhan ribu ulasan Google Maps yang tidak terstruktur (**31.702 baris ulasan mentah awal**). Satu ulasan sering memuat polaritas sentimen yang berbeda untuk aspek berbeda (misalnya makanan dipuji, tetapi pelayanan atau parkir dikritik). Sistem ABSA ini memetakan setiap ulasan secara otomatis ke dalam **7 aspek layanan** dan **4 kelas sentimen**:

* **7 Aspek Target:** `makanan_minuman`, `pelayanan`, `harga`, `suasana`, `fasilitas`, `lokasi_parkir`, dan `jam_operasional`.
* **4 Kelas Sentimen:** `positif`, `negatif`, `netral`, dan `tidak terkategori`.

---

## 2. Ringkasan Pipeline Data & Augmentasi

1. **Anotasi Manual (Gold Data) & Fleiss' Kappa:** 300 ulasan × 7 aspek (6.300 suara → 2.100 pasangan final) dilabeli oleh 3 anotator (`jel`, `tia`, `arda`) dengan tingkat kesepakatan gabungan **Fleiss' Kappa = 0,6070** (*moderate–substantial*; rentang `0,2968` pada `jam_operasional` hingga `0,6778` pada `suasana`). Sebanyak 50 kasus konflik 3 arah (48 ulasan unik) menggunakan fallback `jel`.
2. **Pelabel Acuan Netral & Pembersihan Korpus:** Evaluasi held-out (240 acuan / 60 held-out) pada model pelabel acuan netral (`TF-IDF 1,2-gram + LogisticRegression balanced`) menghasilkan **Accuracy `0,7119`**, **Macro-F1 `0,4660`**, dan **Cohen's Kappa `0,3829`**, lalu dilatih ulang pada seluruh 300 gold. Pembersihan 31.702 ulasan mentah menghasilkan **29.382 ulasan unik bersih** (`−7,32%`) yang terdiri dari **295 manual (1,00%)** + **29.087 model (99,00%)**, serta penandaan **2.909 ulasan** confidence terendah (10% terbawah).
3. **Pembagian Data (80/10/10) & Augmentasi Format Long:** Split dilakukan pada level `id_review` (`SEED = 42`), lalu diperluas ke format long (×7 aspek):
   * **A — Original (`train_ori`):** `164.535` baris (`23.505` ulasan)
   * **B — Back Translation (ID → JP → ID, `facebook/nllb-200-distilled-600M`):** `328.930` baris (`+99,91%`)
   * **C — Semantic Insertion (Masked LM `indolem/indobert-base-uncased`):** `327.985` baris (`+99,34%`)
   * **D — Random Deletion (`p = 0,10`):** `270.578` baris (`+64,45%`)
   * **Validation & Test (asli, tanpa augmentasi):** `20.566` baris validasi & `20.573` baris uji (`20.566` baris bersih pada Deep Learning & Transfer Learning setelah pembersihan 7 baris NaN).

---

## 3. Ringkasan Hasil Evaluasi Model

### Perbandingan Macro-F1 Test Lintas 5 Pendekatan

| Kondisi Dataset | Decision Tree Terbaik | RNN | LSTM | IndoBERT + LoRA | **IndoBERT Full** | Selisih Full − LoRA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| A. Original | 0.6728 *(TF-IDF)* | 0.4886 | 0.7317 | 0.7487 | **0.8134** | +0.0647 |
| B. Back Translation | 0.6667 *(BoW)* | 0.4901 | 0.6912 | 0.7221 | **0.7898** | +0.0677 |
| C. Semantic Insertion | 0.6685 *(BoW)* | 0.5044 | 0.7223 | 0.7808 | **0.8320** | +0.0512 |
| D. Random Deletion | 0.6665 *(BoW)* | 0.5086 | 0.7232 | 0.7568 | **0.8172** | +0.0604 |
| **Rata-rata Lintas Kondisi** | **0.6686** | **0.4979** | **0.7171** | **0.7521** | **0.8131** | **+0.0610** |

* **Model Terbaik Keseluruhan:** `C_IndoBERT` (Full Fine-Tuning + Semantic Insertion) — **Test Macro-F1 `0.8320`**, **Test Accuracy `92,78%`**, **Weighted-F1 `0.9282`**, **Val Macro-F1 `0.8186`**.
* **Model Terbaik Efisien (PEFT):** `C_IndoBERT_LoRA` (`r=16`, `lora_alpha=32`, target `query, key, value`, melatih hanya **0,7084% parameter** / `887.812` dari `125.332.232`, ukuran adaptor **3,56 MB**, GPU peak **~1,6 GB**) — **Test Macro-F1 `0.7808`**, **Test Accuracy `89,84%`**, **Weighted-F1 `0.9030`**.

### Performa Per Kelas Model Terbaik (`C_IndoBERT` vs. `C_IndoBERT_LoRA`)

| Metrik / Kelas | `C_IndoBERT` (Full) | `C_IndoBERT_LoRA` (PEFT) |
| :--- | :---: | :---: |
| **Test Accuracy** | **92,78%** (`0.9278`) | `89,84%` (`0.8984`) |
| **Test Macro-F1** | **0.8320** | `0.7808` |
| **Test Weighted-F1** | **0.9282** | `0.9030` |
| **Precision / Recall (macro)** | `0.8297` / `0.8344` | `0.7283` / `0.8558` |
| F1 — `positif` (`4.058` data) | **0.8652** | `0.8284` |
| F1 — `negatif` (`578` data) | **0.7403** | `0.6629` |
| F1 — `netral` (`638` data) | **0.7634** | `0.6913` |
| F1 — `tidak terkategori` (`15.292` data) | **0.9589** | `0.9407` |

---

## 4. Fitur Dashboard (4 Halaman Utama)

Dashboard dibangun menggunakan **Streamlit** dan **Plotly** dengan tema *dark purple* minimalis:

1. **Overview & Analitik Kafe**
   * Filter dinamis berdasarkan **Wilayah** dan **Nama Kafe** (`29.382` ulasan dari `1.464` kafe).
   * 4 KPI utama, grafik *Stacked Horizontal Bar* distribusi sentimen 7 aspek, *Radar Chart* profil kekuatan aspek, dan *Explorer* ulasan berdasarkan aspek, sentimen, serta kata kunci.

2. **Rekomendasi Kafe**
   * Pemilihan kombinasi **Aspek Prioritas**, filter **Wilayah**, dan batas **Minimal Ulasan**.
   * Grafik & tabel peringkat **Top 10 Kafe** serta cuplikan ulasan positif dan negatif nyata dari kafe terpilih.

3. **Pipeline Data & Anotasi**
   * Grafik **Fleiss' Kappa per 7 Aspek**, distribusi label gold (`2.100` pasangan), dan cuplikan konflik 3 arah.
   * Hasil evaluasi held-out pelabel acuan, pembersihan korpus (`31.702 → 29.382`), distribusi kelas di 6 berkas split, pemeriksaan overlap, serta contoh teks sebelum & sesudah augmentasi.

4. **Benchmark & Evaluasi Model**
   * **Ringkasan & 28 Eksperimen:** Grafik interaktif lintas metrik (`Macro-F1`, `Test Accuracy`, `Weighted-F1`), tabel selisih performa (`Full − LoRA`, `Full − LSTM`, `Full − DT`), dan tabel rekapitulasi lengkap **28 eksperimen** yang dapat difilter.
   * **Dampak Augmentasi:** Ukuran data format long dan *Delta Macro-F1* tiap metode augmentasi terhadap Original.
   * **Decision Tree:** Perbandingan TF-IDF, BoW, dan N-gram (`n=2`), F1-Score per kelas pada 7 eksperimen kunci, rekap 12 eksperimen (`a–l`), dan grid hyperparameter.
   * **RNN & LSTM:** Perbandingan Macro-F1, waktu pelatihan, analisis **Precision vs. Recall**, perbandingan `LSTM vs. DT`, dan konfigurasi arsitektur.
   * **IndoBERT Full:** F1-Score per kelas, **Confusion Matrix interaktif `C_IndoBERT`** (absolut & ternormalisasi), kurva konvergensi 4 epoch, dan konfigurasi hyperparameter.
   * **IndoBERT + LoRA:** F1-Score per kelas, **Confusion Matrix interaktif `C_IndoBERT_LoRA`**, perbandingan efisiensi waktu/memori GPU/ukuran bobot vs. Full Fine-Tuning, dan konfigurasi adaptor LoRA.

---

## 5. Struktur Repository

```text
.
├── .streamlit/
│   └── config.toml                 # Konfigurasi tema dark purple Streamlit
├── data/
│   └── hasil_absa_semua_data.csv   # Dataset ulasan & hasil klasifikasi 7 aspek (29.382 baris)
├── app.py                          # Aplikasi utama dashboard Streamlit
├── requirements.txt                # Dependensi Python untuk deploy
└── README.md                       # Dokumentasi proyek
```

---

## 6. Teknologi yang Digunakan

* **Dashboard & Visualisasi:** Python, Streamlit, Plotly, Pandas, NumPy
* **Pemodelan (Eksperimen):** Scikit-learn (Decision Tree, TF-IDF, BoW, N-gram, Logistic Regression), TensorFlow/Keras (SimpleRNN, LSTM), PyTorch, Hugging Face Transformers & PEFT (`indobenchmark/indobert-base-p1`, LoRA, NLLB-200)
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
