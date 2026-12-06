# ABSA Ulasan Kafe — Dashboard Interaktif

Dashboard web interaktif untuk proyek **Aspect-Based Sentiment Analysis (ABSA)** pada ulasan kafe di wilayah Malang dan Jawa Timur menggunakan pendekatan **Machine Learning (Decision Tree)**, **Deep Learning (RNN & LSTM)**, dan **Transfer Learning (IndoBERT)**.

🔗 **Live Dashboard:** [absa-dashboard-bilvwjnhwkrkf4jzznxcjo.streamlit.app](https://absa-dashboard-bilvwjnhwkrkf4jzznxcjo.streamlit.app/)

---

## Fitur Dashboard
1. **Overview & Analitik Kafe** — Filter berdasarkan wilayah dan nama kafe, ringkasan KPI sentimen, distribusi sentimen eksplisit per 7 aspek, radar chart profil kekuatan kafe dibanding rata-rata, serta *explorer* ulasan pelanggan.
2. **Rekomendasi Kafe** — Pencarian Top 10 kafe terbaik berdasarkan kombinasi aspek prioritas pengunjung beserta cuplikan ulasan positif dan negatifnya.
3. **Benchmark & Evaluasi Model** — Perbandingan interaktif performa **Decision Tree vs. RNN vs. LSTM vs. IndoBERT** lintas 4 kondisi dataset (Original, Back Translation, Semantic Insertion, Random Deletion), F1-score per kelas, serta dinamika pelatihan 4 epoch IndoBERT.

---

## Ringkasan Model Terbaik
* **Model Juara:** `C_IndoBERT` (`indobenchmark/indobert-base-p1` + *Semantic Insertion*)
* **Test Macro-F1:** `0.8320`
* **Test Accuracy:** `92.78%`
* **Test Weighted-F1:** `0.9282`
* **Aspek (7):** Makanan & Minuman, Pelayanan, Harga, Suasana, Fasilitas, Lokasi Parkir, Jam Operasional
* **Kelas Sentimen (4):** `positif`, `negatif`, `netral`, `tidak terkategori`

---

## Cara Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Anggota Kelompok
* **Andini Wardaningrum** — 202310370311453
* **Tia Dwi Febrianti** — 202310370311460
* **Jelita Aufashshifaari Zahda Putri Prayitno** — 202310370311464
