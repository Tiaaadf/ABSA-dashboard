import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# KONFIGURASI HALAMAN
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="ABSA Ulasan Kafe — Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent

ASPEK_LIST = [
    ("makanan_minuman", "Makanan & Minuman", "makanan minuman"),
    ("pelayanan", "Pelayanan", "pelayanan"),
    ("harga", "Harga", "harga"),
    ("suasana", "Suasana", "suasana"),
    ("fasilitas", "Fasilitas", "fasilitas"),
    ("lokasi_parkir", "Lokasi Parkir", "lokasi parkir"),
    ("jam_operasional", "Jam Operasional", "jam operasional"),
]

LABELS = ["positif", "negatif", "netral", "tidak terkategori"]
SENTIMENT_COLORS = {
    "positif": "#34D399",
    "negatif": "#F87171",
    "netral": "#FBBF24",
    "tidak terkategori": "#94A3B8",
}

KOTA_JATIM = [
    "Malang", "Batu", "Surabaya", "Sidoarjo", "Gresik", "Madiun",
    "Bojonegoro", "Jember", "Kediri", "Pasuruan", "Lamongan",
    "Tulungagung", "Banyuwangi", "Mojokerto", "Bangkalan",
    "Probolinggo", "Blitar", "Jombang", "Ngawi", "Ponorogo", "Tuban",
]

# Custom CSS: Dark Purple minimalis + subtle glow halus
st.markdown(
    """
    <style>
        .stApp {
            background:
                radial-gradient(ellipse at 50% 0%, rgba(139, 92, 246, 0.16) 0%, transparent 55%),
                #0F0B1A !important;
            color: #EDE9FE;
        }
        section[data-testid="stSidebar"] {
            background: rgba(20, 15, 34, 0.88) !important;
            backdrop-filter: blur(12px) !important;
            -webkit-backdrop-filter: blur(12px) !important;
            border-right: 1px solid rgba(167, 139, 250, 0.20) !important;
            box-shadow: 2px 0 18px rgba(139, 92, 246, 0.08);
        }
        .page-header {
            padding: 0.25rem 0 1rem 0;
            margin-bottom: 1.25rem;
            border-bottom: 1px solid rgba(167, 139, 250, 0.24);
        }
        .page-header h1 {
            color: #F5F3FF !important;
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0;
            letter-spacing: -0.3px;
            text-shadow: 0 0 18px rgba(167, 139, 250, 0.28);
        }
        .page-header p {
            color: #A59AC4;
            font-size: 0.92rem;
            margin: 0.3rem 0 0 0;
        }
        .kpi-card {
            background: rgba(25, 19, 43, 0.72);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(167, 139, 250, 0.24);
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 4px 18px rgba(139, 92, 246, 0.10);
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }
        .kpi-card:hover {
            border-color: rgba(192, 132, 252, 0.45);
            box-shadow: 0 6px 22px rgba(139, 92, 246, 0.22);
        }
        .kpi-label {
            font-size: 0.76rem;
            color: #A59AC4;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .kpi-value {
            font-size: 1.5rem;
            font-weight: 700;
            color: #F5F3FF;
            margin-top: 0.25rem;
            text-shadow: 0 0 12px rgba(167, 139, 250, 0.22);
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #8B7FA8;
            margin-top: 0.15rem;
        }
        .review-box {
            background: rgba(25, 19, 43, 0.65);
            border: 1px solid rgba(167, 139, 250, 0.18);
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.55rem;
            font-size: 0.88rem;
            color: #E2DCF5;
            line-height: 1.45;
            box-shadow: 0 2px 12px rgba(139, 92, 246, 0.07);
        }
        .review-pos { border-left: 3px solid #34D399; }
        .review-neg { border-left: 3px solid #F87171; }
        h2, h3, h4, h5 {
            color: #F5F3FF !important;
            font-weight: 600 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# HELPER & LOADER DATA
# -----------------------------------------------------------------------------
def norm_label(val) -> str:
    if pd.isna(val):
        return "tidak terkategori"
    s = str(val).strip().lower().replace("_", " ")
    s = re.sub(r"\s+", " ", s)
    return s if s in LABELS else "tidak terkategori"


def deteksi_wilayah(row_wilayah, nama_cafe) -> str:
    if pd.notna(row_wilayah) and str(row_wilayah).strip():
        return str(row_wilayah).strip()
    nama_low = str(nama_cafe).lower()
    for kota in KOTA_JATIM:
        if kota.lower() in nama_low:
            return kota
    return "Lainnya / Jawa Timur"


@st.cache_data(show_spinner="Memuat dataset ulasan...")
def load_dataset():
    kandidat = [
        BASE_DIR / "data" / "hasil_absa_semua_data.csv",
        BASE_DIR / "output" / "hasil_absa_semua_data.csv",
        BASE_DIR / "output" / "ABSA_Cafe_24Jam_Jatim_Klasik" / "tabel" / "hasil_absa_semua_data.csv",
    ]
    path_csv = next((p for p in kandidat if p.exists()), None)
    if path_csv is None:
        return None

    df = pd.read_csv(path_csv, low_memory=False)

    if "review_text" in df.columns and "review" in df.columns:
        df["ulasan"] = df["review"].fillna(df["review_text"]).fillna("").astype(str)
    elif "review_text" in df.columns:
        df["ulasan"] = df["review_text"].fillna("").astype(str)
    elif "review" in df.columns:
        df["ulasan"] = df["review"].fillna("").astype(str)
    else:
        df["ulasan"] = ""

    if "nama_cafe" not in df.columns:
        df["nama_cafe"] = "Kafe Tidak Diketahui"
    df["nama_cafe"] = df["nama_cafe"].fillna("Kafe Tidak Diketahui").astype(str).str.strip()

    wil_col = df["wilayah_norm"] if "wilayah_norm" in df.columns else pd.Series([None] * len(df))
    df["wilayah"] = [deteksi_wilayah(w, c) for w, c in zip(wil_col, df["nama_cafe"])]

    for kode, _, spasi in ASPEK_LIST:
        pred_candidates = [f"sentimen_{kode}", f"pred_{spasi}", f"pred_{kode}", f"sentimen_{spasi}"]
        found_pred = next((c for c in pred_candidates if c in df.columns), None)
        df[f"s_{kode}"] = df[found_pred].map(norm_label) if found_pred else "tidak terkategori"

        conf_candidates = [f"conf_{kode}", f"conf_{spasi}"]
        found_conf = next((c for c in conf_candidates if c in df.columns), None)
        df[f"c_{kode}"] = pd.to_numeric(df[found_conf], errors="coerce").fillna(0.0) if found_conf else np.nan

    keep_cols = (
        ["nama_cafe", "wilayah", "ulasan"]
        + [f"s_{k}" for k, _, _ in ASPEK_LIST]
        + [f"c_{k}" for k, _, _ in ASPEK_LIST]
    )
    return df[keep_cols].copy()


def style_fig(fig):
    """Styling grafik Plotly yang bersih dan serasi dengan tema dark purple."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(25, 19, 43, 0.55)",
        plot_bgcolor="rgba(15, 11, 26, 0.35)",
        font=dict(color="#E2DCF5", size=12),
        xaxis=dict(gridcolor="rgba(167, 139, 250, 0.10)", zerolinecolor="rgba(167, 139, 250, 0.18)"),
        yaxis=dict(gridcolor="rgba(167, 139, 250, 0.10)", zerolinecolor="rgba(167, 139, 250, 0.18)"),
        legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0),
    )
    return fig


def render_kpi(label: str, value: str, sub: str = ""):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# DATA BENCHMARK RESMI (TAHAP 2, 3, 4, 5, DAN 6 — LENGKAP DENGAN LORA)
# -----------------------------------------------------------------------------
AUGMENTASI_SUMMARY = pd.DataFrame([
    {"Kondisi": "A. Original",           "Ulasan Unik": 23505, "Ulasan Berubah": 0,     "Total Baris Long": 164535, "Penambahan (%)": 0.00},
    {"Kondisi": "B. Back Translation",   "Ulasan Unik": 23505, "Ulasan Berubah": 23485, "Total Baris Long": 328930, "Penambahan (%)": 99.91},
    {"Kondisi": "C. Semantic Insertion", "Ulasan Unik": 23505, "Ulasan Berubah": 23350, "Total Baris Long": 327985, "Penambahan (%)": 99.34},
    {"Kondisi": "D. Random Deletion",    "Ulasan Unik": 23505, "Ulasan Berubah": 15149, "Total Baris Long": 270578, "Penambahan (%)": 64.45},
])

DT_ALL_12 = pd.DataFrame([
    {"Kode": "a", "Fitur": "TF-IDF",       "Kondisi": "A (Original)",           "Best Params": "cw=None, depth=40, leaf=1",       "Test Accuracy": 0.8703, "Macro-F1": 0.6728, "Weighted-F1": 0.8674},
    {"Kode": "b", "Fitur": "TF-IDF",       "Kondisi": "B (Back Translation)",   "Best Params": "cw=None, depth=40, leaf=1",       "Test Accuracy": 0.8654, "Macro-F1": 0.6581, "Weighted-F1": 0.8617},
    {"Kode": "c", "Fitur": "TF-IDF",       "Kondisi": "C (Semantic Insertion)", "Best Params": "cw='balanced', depth=40, leaf=2", "Test Accuracy": 0.8386, "Macro-F1": 0.6586, "Weighted-F1": 0.8466},
    {"Kode": "d", "Fitur": "TF-IDF",       "Kondisi": "D (Random Deletion)",    "Best Params": "cw=None, depth=20, leaf=1",       "Test Accuracy": 0.8745, "Macro-F1": 0.6559, "Weighted-F1": 0.8685},
    {"Kode": "e", "Fitur": "N-gram (n=2)", "Kondisi": "A (Original)",           "Best Params": "cw=None, depth=None, leaf=1",     "Test Accuracy": 0.8033, "Macro-F1": 0.5500, "Weighted-F1": 0.7883},
    {"Kode": "f", "Fitur": "N-gram (n=2)", "Kondisi": "B (Back Translation)",   "Best Params": "cw=None, depth=None, leaf=1",     "Test Accuracy": 0.8051, "Macro-F1": 0.5529, "Weighted-F1": 0.7895},
    {"Kode": "g", "Fitur": "N-gram (n=2)", "Kondisi": "C (Semantic Insertion)", "Best Params": "cw=None, depth=None, leaf=1",     "Test Accuracy": 0.8028, "Macro-F1": 0.5497, "Weighted-F1": 0.7879},
    {"Kode": "h", "Fitur": "N-gram (n=2)", "Kondisi": "D (Random Deletion)",    "Best Params": "cw=None, depth=None, leaf=1",     "Test Accuracy": 0.7997, "Macro-F1": 0.5409, "Weighted-F1": 0.7859},
    {"Kode": "i", "Fitur": "BoW",          "Kondisi": "A (Original)",           "Best Params": "cw=None, depth=40, leaf=1",       "Test Accuracy": 0.8693, "Macro-F1": 0.6680, "Weighted-F1": 0.8668},
    {"Kode": "j", "Fitur": "BoW",          "Kondisi": "B (Back Translation)",   "Best Params": "cw=None, depth=None, leaf=5",     "Test Accuracy": 0.8670, "Macro-F1": 0.6667, "Weighted-F1": 0.8645},
    {"Kode": "k", "Fitur": "BoW",          "Kondisi": "C (Semantic Insertion)", "Best Params": "cw=None, depth=None, leaf=5",     "Test Accuracy": 0.8670, "Macro-F1": 0.6685, "Weighted-F1": 0.8651},
    {"Kode": "l", "Fitur": "BoW",          "Kondisi": "D (Random Deletion)",    "Best Params": "cw=None, depth=40, leaf=1",       "Test Accuracy": 0.8676, "Macro-F1": 0.6665, "Weighted-F1": 0.8648},
])

DL_ALL_8 = pd.DataFrame([
    {"Kode": "A_RNN",  "Kondisi": "A (Original)",           "Arsitektur": "RNN",  "Test Accuracy": 0.6706, "Precision (macro)": 0.4632, "Recall (macro)": 0.6783, "Macro-F1": 0.4886, "Weighted-F1": 0.7173, "Val Macro-F1": 0.4844, "Epoch Terbaik": "7 / 11",  "Waktu (detik)": 254.1},
    {"Kode": "B_RNN",  "Kondisi": "B (Back Translation)",   "Arsitektur": "RNN",  "Test Accuracy": 0.6594, "Precision (macro)": 0.4601, "Recall (macro)": 0.6975, "Macro-F1": 0.4901, "Weighted-F1": 0.7045, "Val Macro-F1": 0.4786, "Epoch Terbaik": "4 / 8",   "Waktu (detik)": 367.2},
    {"Kode": "C_RNN",  "Kondisi": "C (Semantic Insertion)", "Arsitektur": "RNN",  "Test Accuracy": 0.7015, "Precision (macro)": 0.4705, "Recall (macro)": 0.6514, "Macro-F1": 0.5044, "Weighted-F1": 0.7376, "Val Macro-F1": 0.5046, "Epoch Terbaik": "5 / 9",   "Waktu (detik)": 430.0},
    {"Kode": "D_RNN",  "Kondisi": "D (Random Deletion)",    "Arsitektur": "RNN",  "Test Accuracy": 0.7179, "Precision (macro)": 0.4802, "Recall (macro)": 0.6287, "Macro-F1": 0.5086, "Weighted-F1": 0.7425, "Val Macro-F1": 0.5059, "Epoch Terbaik": "1 / 5",   "Waktu (detik)": 191.3},
    {"Kode": "A_LSTM", "Kondisi": "A (Original)",           "Arsitektur": "LSTM", "Test Accuracy": 0.8745, "Precision (macro)": 0.6889, "Recall (macro)": 0.7903, "Macro-F1": 0.7317, "Weighted-F1": 0.8797, "Val Macro-F1": 0.7247, "Epoch Terbaik": "13 / 17", "Waktu (detik)": 542.7},
    {"Kode": "B_LSTM", "Kondisi": "B (Back Translation)",   "Arsitektur": "LSTM", "Test Accuracy": 0.8471, "Precision (macro)": 0.6337, "Recall (macro)": 0.7911, "Macro-F1": 0.6912, "Weighted-F1": 0.8572, "Val Macro-F1": 0.6854, "Epoch Terbaik": "14 / 18", "Waktu (detik)": 1089.7},
    {"Kode": "C_LSTM", "Kondisi": "C (Semantic Insertion)", "Arsitektur": "LSTM", "Test Accuracy": 0.8728, "Precision (macro)": 0.6809, "Recall (macro)": 0.7804, "Macro-F1": 0.7223, "Weighted-F1": 0.8784, "Val Macro-F1": 0.7173, "Epoch Terbaik": "6 / 10",  "Waktu (detik)": 621.7},
    {"Kode": "D_LSTM", "Kondisi": "D (Random Deletion)",    "Arsitektur": "LSTM", "Test Accuracy": 0.8755, "Precision (macro)": 0.6742, "Recall (macro)": 0.8005, "Macro-F1": 0.7232, "Weighted-F1": 0.8820, "Val Macro-F1": 0.7217, "Epoch Terbaik": "12 / 16", "Waktu (detik)": 795.0},
])

BENCHMARK_ALL = pd.DataFrame([
    {"Kondisi": "A (Original)", "Model": "Decision Tree",    "Varian": "TF-IDF (a)",       "Test Accuracy": 0.8703, "Macro-F1": 0.6728, "Weighted-F1": 0.8674},
    {"Kondisi": "A (Original)", "Model": "RNN",              "Varian": "SimpleRNN",        "Test Accuracy": 0.6706, "Macro-F1": 0.4886, "Weighted-F1": 0.7173},
    {"Kondisi": "A (Original)", "Model": "LSTM",             "Varian": "LSTM-64",          "Test Accuracy": 0.8745, "Macro-F1": 0.7317, "Weighted-F1": 0.8797},
    {"Kondisi": "A (Original)", "Model": "IndoBERT + LoRA",  "Varian": "LoRA r=16 (0.71%)", "Test Accuracy": 0.8839, "Macro-F1": 0.7487, "Weighted-F1": 0.8901},
    {"Kondisi": "A (Original)", "Model": "IndoBERT Full",    "Varian": "indobert-base-p1", "Test Accuracy": 0.9182, "Macro-F1": 0.8134, "Weighted-F1": 0.9206},

    {"Kondisi": "B (Back Translation)", "Model": "Decision Tree",   "Varian": "BoW (j)",          "Test Accuracy": 0.8670, "Macro-F1": 0.6667, "Weighted-F1": 0.8645},
    {"Kondisi": "B (Back Translation)", "Model": "RNN",             "Varian": "SimpleRNN",        "Test Accuracy": 0.6594, "Macro-F1": 0.4901, "Weighted-F1": 0.7045},
    {"Kondisi": "B (Back Translation)", "Model": "LSTM",            "Varian": "LSTM-64",          "Test Accuracy": 0.8471, "Macro-F1": 0.6912, "Weighted-F1": 0.8572},
    {"Kondisi": "B (Back Translation)", "Model": "IndoBERT + LoRA", "Varian": "LoRA r=16 (0.71%)", "Test Accuracy": 0.8635, "Macro-F1": 0.7221, "Weighted-F1": 0.8725},
    {"Kondisi": "B (Back Translation)", "Model": "IndoBERT Full",   "Varian": "indobert-base-p1", "Test Accuracy": 0.9046, "Macro-F1": 0.7898, "Weighted-F1": 0.9079},

    {"Kondisi": "C (Semantic Insertion)", "Model": "Decision Tree",   "Varian": "BoW (k)",          "Test Accuracy": 0.8670, "Macro-F1": 0.6685, "Weighted-F1": 0.8651},
    {"Kondisi": "C (Semantic Insertion)", "Model": "RNN",             "Varian": "SimpleRNN",        "Test Accuracy": 0.7015, "Macro-F1": 0.5044, "Weighted-F1": 0.7376},
    {"Kondisi": "C (Semantic Insertion)", "Model": "LSTM",            "Varian": "LSTM-64",          "Test Accuracy": 0.8728, "Macro-F1": 0.7223, "Weighted-F1": 0.8784},
    {"Kondisi": "C (Semantic Insertion)", "Model": "IndoBERT + LoRA", "Varian": "LoRA r=16 (0.71%)", "Test Accuracy": 0.8984, "Macro-F1": 0.7808, "Weighted-F1": 0.9030},
    {"Kondisi": "C (Semantic Insertion)", "Model": "IndoBERT Full",   "Varian": "indobert-base-p1", "Test Accuracy": 0.9278, "Macro-F1": 0.8320, "Weighted-F1": 0.9282},

    {"Kondisi": "D (Random Deletion)", "Model": "Decision Tree",   "Varian": "BoW (l)",          "Test Accuracy": 0.8676, "Macro-F1": 0.6665, "Weighted-F1": 0.8648},
    {"Kondisi": "D (Random Deletion)", "Model": "RNN",             "Varian": "SimpleRNN",        "Test Accuracy": 0.7179, "Macro-F1": 0.5086, "Weighted-F1": 0.7425},
    {"Kondisi": "D (Random Deletion)", "Model": "LSTM",            "Varian": "LSTM-64",          "Test Accuracy": 0.8755, "Macro-F1": 0.7232, "Weighted-F1": 0.8820},
    {"Kondisi": "D (Random Deletion)", "Model": "IndoBERT + LoRA", "Varian": "LoRA r=16 (0.71%)", "Test Accuracy": 0.8888, "Macro-F1": 0.7568, "Weighted-F1": 0.8941},
    {"Kondisi": "D (Random Deletion)", "Model": "IndoBERT Full",   "Varian": "indobert-base-p1", "Test Accuracy": 0.9196, "Macro-F1": 0.8172, "Weighted-F1": 0.9210},
])

INDOBERT_PER_CLASS = pd.DataFrame([
    {"Eksperimen": "A_IndoBERT (Original)",           "Positif": 0.8594, "Negatif": 0.7195, "Netral": 0.7217, "Tidak Terkategori": 0.9527, "Test Acc": 0.9182, "Macro-F1": 0.8134, "Val Macro-F1": 0.8091, "Waktu (menit)": 57.4},
    {"Eksperimen": "B_IndoBERT (Back Translation)",   "Positif": 0.8341, "Negatif": 0.6891, "Netral": 0.6911, "Tidak Terkategori": 0.9448, "Test Acc": 0.9046, "Macro-F1": 0.7898, "Val Macro-F1": 0.7854, "Waktu (menit)": 108.1},
    {"Eksperimen": "C_IndoBERT (Semantic Insertion)", "Positif": 0.8652, "Negatif": 0.7403, "Netral": 0.7634, "Tidak Terkategori": 0.9589, "Test Acc": 0.9278, "Macro-F1": 0.8320, "Val Macro-F1": 0.8186, "Waktu (menit)": 111.6},
    {"Eksperimen": "D_IndoBERT (Random Deletion)",    "Positif": 0.8544, "Negatif": 0.7285, "Netral": 0.7320, "Tidak Terkategori": 0.9539, "Test Acc": 0.9196, "Macro-F1": 0.8172, "Val Macro-F1": 0.8102, "Waktu (menit)": 61.1},
])

LORA_PER_CLASS = pd.DataFrame([
    {"Eksperimen": "A_IndoBERT_LoRA (Original)",           "Positif": 0.8133, "Negatif": 0.6056, "Netral": 0.6442, "Tidak Terkategori": 0.9315, "Test Acc": 0.8839, "Macro-F1": 0.7487, "Val Macro-F1": 0.7506, "GPU Peak (MB)": 1603.5, "Waktu (menit)": 38.4},
    {"Eksperimen": "B_IndoBERT_LoRA (Back Translation)",   "Positif": 0.7857, "Negatif": 0.5615, "Netral": 0.6234, "Tidak Terkategori": 0.9177, "Test Acc": 0.8635, "Macro-F1": 0.7221, "Val Macro-F1": 0.7172, "GPU Peak (MB)": 1543.2, "Waktu (menit)": 67.4},
    {"Eksperimen": "C_IndoBERT_LoRA (Semantic Insertion)", "Positif": 0.8284, "Negatif": 0.6629, "Netral": 0.6913, "Tidak Terkategori": 0.9407, "Test Acc": 0.8984, "Macro-F1": 0.7808, "Val Macro-F1": 0.7724, "GPU Peak (MB)": 1601.2, "Waktu (menit)": 75.0},
    {"Eksperimen": "D_IndoBERT_LoRA (Random Deletion)",    "Positif": 0.8140, "Negatif": 0.6150, "Netral": 0.6627, "Tidak Terkategori": 0.9356, "Test Acc": 0.8888, "Macro-F1": 0.7568, "Val Macro-F1": 0.7575, "GPU Peak (MB)": 1603.5, "Waktu (menit)": 67.9},
])

INDOBERT_HISTORY = {
    "A_IndoBERT (Original)": {
        "epoch": [1, 2, 3, 4],
        "train_acc": [0.8017, 0.8818, 0.9182, 0.9482],
        "val_acc": [0.8883, 0.8634, 0.9024, 0.9176],
        "val_macro_f1": [0.7421, 0.7066, 0.7764, 0.8091],
    },
    "B_IndoBERT (Back Translation)": {
        "epoch": [1, 2, 3, 4],
        "train_acc": [0.7666, 0.8235, 0.8549, 0.8843],
        "val_acc": [0.8389, 0.8618, 0.8924, 0.9068],
        "val_macro_f1": [0.6846, 0.7099, 0.7604, 0.7854],
    },
    "C_IndoBERT (Semantic Insertion)": {
        "epoch": [1, 2, 3, 4],
        "train_acc": [0.8277, 0.9125, 0.9551, 0.9807],
        "val_acc": [0.8707, 0.8985, 0.9223, 0.9276],
        "val_macro_f1": [0.7449, 0.7742, 0.8098, 0.8186],
    },
    "D_IndoBERT (Random Deletion)": {
        "epoch": [1, 2, 3, 4],
        "train_acc": [0.8086, 0.8901, 0.9319, 0.9617],
        "val_acc": [0.8454, 0.8957, 0.9165, 0.9221],
        "val_macro_f1": [0.6923, 0.7621, 0.8015, 0.8102],
    },
}


# -----------------------------------------------------------------------------
# HEADER & SIDEBAR
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="page-header">
        <h1>ABSA Ulasan Kafe — Jawa Timur</h1>
        <p>Analisis Sentimen Berbasis 7 Aspek · Decision Tree, RNN, LSTM, IndoBERT Full, dan IndoBERT + LoRA</p>
    </div>
    """,
    unsafe_allow_html=True,
)

df_all = load_dataset()

with st.sidebar:
    st.markdown("#### Menu")
    halaman = st.radio(
        "Pilih Halaman",
        [
            "Overview & Analitik Kafe",
            "Rekomendasi Kafe",
            "Benchmark & Evaluasi Model",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    if df_all is not None:
        st.caption(f"Data terhubung: **{len(df_all):,}** ulasan dari **{df_all['nama_cafe'].nunique():,}** kafe.")
    else:
        st.warning("File `hasil_absa_semua_data.csv` belum ditemukan.")


# =============================================================================
# HALAMAN 1 — OVERVIEW & ANALITIK KAFE
# =============================================================================
if halaman == "Overview & Analitik Kafe":
    if df_all is None:
        st.error("Dataset `hasil_absa_semua_data.csv` tidak ditemukan di folder `data/` atau `output/`.")
        st.stop()

    f1, f2 = st.columns([1, 2])
    wilayah_opts = ["Semua Wilayah"] + sorted(df_all["wilayah"].dropna().unique().tolist())
    sel_wil = f1.selectbox("Wilayah", wilayah_opts)

    df_sub = df_all if sel_wil == "Semua Wilayah" else df_all[df_all["wilayah"] == sel_wil]
    cafe_counts = df_sub["nama_cafe"].value_counts()
    cafe_opts = ["Semua Kafe"] + [f"{c} ({n:,} ulasan)" for c, n in cafe_counts.items()]
    sel_cafe_lbl = f2.selectbox("Nama Kafe", cafe_opts)

    if sel_cafe_lbl != "Semua Kafe":
        sel_cafe = sel_cafe_lbl.rsplit(" (", 1)[0]
        df_view = df_sub[df_sub["nama_cafe"] == sel_cafe]
    else:
        sel_cafe = "Semua Kafe"
        df_view = df_sub

    aspek_stats = []
    for kode, nama, _ in ASPEK_LIST:
        vc = df_view[f"s_{kode}"].value_counts()
        pos = int(vc.get("positif", 0))
        neg = int(vc.get("negatif", 0))
        net = int(vc.get("netral", 0))
        eksplisit = pos + neg + net
        aspek_stats.append({
            "kode": kode,
            "Aspek": nama,
            "positif": pos,
            "negatif": neg,
            "netral": net,
            "eksplisit": eksplisit,
            "pct_positif": (pos / eksplisit * 100) if eksplisit > 0 else 0.0,
            "pct_negatif": (neg / eksplisit * 100) if eksplisit > 0 else 0.0,
        })
    df_asp = pd.DataFrame(aspek_stats)

    tot_pos = df_asp["positif"].sum()
    tot_eksp = df_asp["eksplisit"].sum()
    pct_pos_global = (tot_pos / tot_eksp * 100) if tot_eksp > 0 else 0.0
    valid_asp = df_asp[df_asp["eksplisit"] > 0]
    best_asp = valid_asp.loc[valid_asp["pct_positif"].idxmax()] if len(valid_asp) else None
    worst_asp = valid_asp.loc[valid_asp["pct_negatif"].idxmax()] if len(valid_asp) else None

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Total Ulasan", f"{len(df_view):,}", f"{df_view['nama_cafe'].nunique():,} kafe")
    with k2:
        render_kpi("Sentimen Positif", f"{pct_pos_global:.1f}%", f"{tot_pos:,} dari {tot_eksp:,} opini eksplisit")
    with k3:
        if best_asp is not None:
            render_kpi("Aspek Paling Dipuji", best_asp["Aspek"], f"{best_asp['pct_positif']:.1f}% positif")
        else:
            render_kpi("Aspek Paling Dipuji", "-", "")
    with k4:
        if worst_asp is not None:
            render_kpi("Aspek Paling Dikeluhkan", worst_asp["Aspek"], f"{worst_asp['pct_negatif']:.1f}% negatif")
        else:
            render_kpi("Aspek Paling Dikeluhkan", "-", "")

    st.markdown("")
    c_left, c_right = st.columns([3, 2])

    with c_left:
        st.subheader("Distribusi Sentimen per Aspek")
        df_melt = df_asp.melt(
            id_vars="Aspek",
            value_vars=["positif", "netral", "negatif"],
            var_name="Sentimen",
            value_name="Jumlah",
        )
        fig_bar = px.bar(
            df_melt,
            y="Aspek",
            x="Jumlah",
            color="Sentimen",
            orientation="h",
            barmode="stack",
            color_discrete_map=SENTIMENT_COLORS,
            height=380,
        )
        fig_bar.update_layout(margin=dict(l=10, r=10, t=12, b=10), legend_title_text="")
        st.plotly_chart(style_fig(fig_bar), width="stretch")

    with c_right:
        st.subheader("Profil Kekuatan Aspek (% Positif)")
        glob_pct = []
        for kode, _, _ in ASPEK_LIST:
            vc_g = df_all[f"s_{kode}"].value_counts()
            ek_g = int(vc_g.get("positif", 0) + vc_g.get("negatif", 0) + vc_g.get("netral", 0))
            glob_pct.append((int(vc_g.get("positif", 0)) / ek_g * 100) if ek_g > 0 else 0.0)

        cats = df_asp["Aspek"].tolist()
        vals = df_asp["pct_positif"].tolist()

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=glob_pct + [glob_pct[0]],
            theta=cats + [cats[0]],
            fill="toself",
            name="Rata-rata Semua Kafe",
            line_color="#A78BFA",
            fillcolor="rgba(167, 139, 250, 0.16)",
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=vals + [vals[0]],
            theta=cats + [cats[0]],
            fill="toself",
            name=sel_cafe if sel_cafe != "Semua Kafe" else sel_wil,
            line_color="#34D399",
            fillcolor="rgba(52, 211, 153, 0.22)",
        ))
        fig_radar.update_layout(
            polar=dict(
                bgcolor="rgba(15, 11, 26, 0.35)",
                radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(167, 139, 250, 0.16)", color="#A59AC4"),
                angularaxis=dict(gridcolor="rgba(167, 139, 250, 0.16)", color="#E2DCF5"),
            ),
            showlegend=True,
            height=380,
            margin=dict(l=30, r=30, t=20, b=16),
        )
        st.plotly_chart(style_fig(fig_radar), width="stretch")

    st.divider()
    st.subheader("Daftar Ulasan Pelanggan")
    e1, e2, e3 = st.columns([1.2, 1.2, 2])
    asp_map = {nama: kode for kode, nama, _ in ASPEK_LIST}
    sel_asp_nama = e1.selectbox("Aspek", list(asp_map.keys()))
    sel_sent = e2.selectbox("Sentimen", ["negatif", "positif", "netral", "tidak terkategori"])
    keyword = e3.text_input("Cari kata kunci", placeholder="ramah, mahal, parkir, wifi...")

    kode_f = asp_map[sel_asp_nama]
    df_exp = df_view[df_view[f"s_{kode_f}"] == sel_sent]
    if keyword.strip():
        df_exp = df_exp[df_exp["ulasan"].str.contains(keyword.strip(), case=False, na=False)]

    st.caption(f"Menampilkan {min(len(df_exp), 100):,} dari {len(df_exp):,} ulasan.")
    tampil = df_exp[["nama_cafe", "wilayah", "ulasan", f"s_{kode_f}", f"c_{kode_f}"]].head(100).rename(
        columns={
            "nama_cafe": "Nama Kafe",
            "wilayah": "Wilayah",
            "ulasan": "Teks Ulasan",
            f"s_{kode_f}": "Sentimen",
            f"c_{kode_f}": "Confidence",
        }
    )
    st.dataframe(tampil, width="stretch", hide_index=True)


# =============================================================================
# HALAMAN 2 — REKOMENDASI KAFE
# =============================================================================
elif halaman == "Rekomendasi Kafe":
    if df_all is None:
        st.error("Dataset tidak ditemukan.")
        st.stop()

    st.caption("Urutkan kafe terbaik berdasarkan persentase sentimen positif pada aspek yang kamu prioritaskan.")

    r1, r2, r3 = st.columns([1.2, 2.2, 1])
    sel_wil_r = r1.selectbox("Wilayah", ["Semua Wilayah"] + sorted(df_all["wilayah"].dropna().unique().tolist()))
    asp_nama_list = [nama for _, nama, _ in ASPEK_LIST]
    sel_prioritas = r2.multiselect("Aspek Prioritas", asp_nama_list, default=["Suasana", "Makanan & Minuman", "Pelayanan"])
    min_reviews = r3.slider("Min. Ulasan", 3, 100, 10, step=1)

    if not sel_prioritas:
        st.warning("Pilih minimal 1 aspek prioritas.")
        st.stop()

    df_r = df_all if sel_wil_r == "Semua Wilayah" else df_all[df_all["wilayah"] == sel_wil_r]
    counts = df_r["nama_cafe"].value_counts()
    df_r = df_r[df_r["nama_cafe"].isin(counts[counts >= min_reviews].index)]

    if df_r.empty:
        st.info("Tidak ada kafe yang memenuhi batas minimal ulasan pada wilayah ini.")
        st.stop()

    nama2kode = {nama: kode for kode, nama, _ in ASPEK_LIST}
    rows_rank = []
    for cafe, grp in df_r.groupby("nama_cafe"):
        skor_aspek = {}
        valid_scores = []
        tot_eksp_prio = 0
        for asp_n in sel_prioritas:
            k = nama2kode[asp_n]
            vc = grp[f"s_{k}"].value_counts()
            pos = int(vc.get("positif", 0))
            neg = int(vc.get("negatif", 0))
            net = int(vc.get("netral", 0))
            ek = pos + neg + net
            tot_eksp_prio += ek
            pct = (pos / ek * 100) if ek > 0 else np.nan
            skor_aspek[f"% Pos {asp_n}"] = round(pct, 1) if pd.notna(pct) else 0.0
            if pd.notna(pct):
                valid_scores.append(pct)
        if valid_scores and tot_eksp_prio >= 1:
            rows_rank.append({
                "Nama Kafe": cafe,
                "Wilayah": grp["wilayah"].mode().iloc[0],
                "Total Ulasan": len(grp),
                "Opini Prioritas": tot_eksp_prio,
                "Skor Prioritas (%)": round(float(np.mean(valid_scores)), 1),
                **skor_aspek,
            })

    if not rows_rank:
        df_rank = pd.DataFrame()
    else:
        df_rank = (
            pd.DataFrame(rows_rank)
            .sort_values(["Skor Prioritas (%)", "Opini Prioritas"], ascending=[False, False])
            .head(10)
            .reset_index(drop=True)
        )
        df_rank.index = df_rank.index + 1

    if df_rank.empty:
        st.info("Belum cukup opini eksplisit pada aspek pilihan untuk menyusun peringkat.")
    else:
        fig_top = px.bar(
            df_rank.iloc[::-1],
            x="Skor Prioritas (%)",
            y="Nama Kafe",
            orientation="h",
            text="Skor Prioritas (%)",
            color_discrete_sequence=["#8B5CF6"],
            height=400,
            title=f"Top {len(df_rank)} Kafe — {', '.join(sel_prioritas)}",
        )
        fig_top.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_top.update_layout(xaxis_range=[0, 112], margin=dict(l=10, r=20, t=42, b=10))
        st.plotly_chart(style_fig(fig_top), width="stretch")

        st.dataframe(df_rank, width="stretch")

        st.divider()
        st.subheader("Cuplikan Ulasan Kafe Terpilih")
        pilih_top = st.selectbox("Pilih kafe dari Top 10", df_rank["Nama Kafe"].tolist())
        df_c_rev = df_r[df_r["nama_cafe"] == pilih_top]
        k_first = nama2kode[sel_prioritas[0]]
        col_p, col_n = st.columns(2)
        with col_p:
            st.markdown(f"**Ulasan Positif — {sel_prioritas[0]}**")
            pos_ex = df_c_rev[df_c_rev[f"s_{k_first}"] == "positif"]["ulasan"].head(4).tolist()
            if pos_ex:
                for t in pos_ex:
                    st.markdown(f'<div class="review-box review-pos">“{t[:260]}{"..." if len(t) > 260 else ""}”</div>', unsafe_allow_html=True)
            else:
                st.caption("Tidak ada contoh positif tercatat.")
        with col_n:
            st.markdown(f"**Ulasan Negatif — {sel_prioritas[0]}**")
            neg_ex = df_c_rev[df_c_rev[f"s_{k_first}"] == "negatif"]["ulasan"].head(4).tolist()
            if neg_ex:
                for t in neg_ex:
                    st.markdown(f'<div class="review-box review-neg">“{t[:260]}{"..." if len(t) > 260 else ""}”</div>', unsafe_allow_html=True)
            else:
                st.caption("Tidak ada keluhan negatif pada aspek ini.")


# =============================================================================
# HALAMAN 3 — BENCHMARK & EVALUASI MODEL (5 TAB: RINGKASAN, AUG, KLASIK, DL, TL)
# =============================================================================
elif halaman == "Benchmark & Evaluasi Model":
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Model Terbaik (Full)", "C_IndoBERT", "Macro-F1 0.8320 · Acc 92.78%")
    with k2:
        render_kpi("Terbaik Efisien (LoRA)", "C_IndoBERT_LoRA", "Macro-F1 0.7808 · 0.71% param")
    with k3:
        render_kpi("Terbaik Deep Learning", "A_LSTM", "Macro-F1 0.7317 · Acc 87.45%")
    with k4:
        render_kpi("Terbaik Klasik (DT)", "DT + TF-IDF (a)", "Macro-F1 0.6728 · Acc 87.03%")

    st.markdown("")
    t_all, t_aug, t_dt, t_dl, t_tl = st.tabs([
        "Ringkasan 5 Pendekatan",
        "Augmentasi Data",
        "Klasik (Decision Tree)",
        "Deep Learning (RNN & LSTM)",
        "Transfer Learning (IndoBERT & LoRA)",
    ])

    # ---- TAB 1: RINGKASAN 5 PENDEKATAN ----
    with t_all:
        metrik_pilihan = st.radio("Metrik Perbandingan", ["Macro-F1", "Test Accuracy", "Weighted-F1"], horizontal=True)
        fig_cmp = px.bar(
            BENCHMARK_ALL,
            x="Kondisi",
            y=metrik_pilihan,
            color="Model",
            barmode="group",
            text=metrik_pilihan,
            color_discrete_map={
                "Decision Tree": "#64748B",
                "RNN": "#F87171",
                "LSTM": "#60A5FA",
                "IndoBERT + LoRA": "#C084FC",
                "IndoBERT Full": "#8B5CF6",
            },
            height=420,
            title=f"Perbandingan {metrik_pilihan} (Test Set) — 5 Pendekatan × 4 Kondisi Dataset",
        )
        fig_cmp.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_cmp.update_layout(yaxis_range=[0, 1.06], margin=dict(l=10, r=10, t=42, b=10), legend_title_text="")
        st.plotly_chart(style_fig(fig_cmp), width="stretch")

        st.subheader("Rata-Rata Performa Lintas 4 Kondisi Dataset")
        rata = (
            BENCHMARK_ALL.groupby("Model")[["Test Accuracy", "Macro-F1", "Weighted-F1"]]
            .mean()
            .sort_values("Macro-F1", ascending=False)
            .round(4)
            .reset_index()
        )
        st.dataframe(rata, width="stretch", hide_index=True)

    # ---- TAB 2: AUGMENTASI DATA ----
    with t_aug:
        a1, a2 = st.columns([1.1, 1.3])
        with a1:
            st.subheader("Ukuran Data Latih (Format Long ×7 Aspek)")
            fig_aug_sz = px.bar(
                AUGMENTASI_SUMMARY,
                x="Kondisi",
                y="Total Baris Long",
                text="Total Baris Long",
                color_discrete_sequence=["#8B5CF6"],
                height=360,
            )
            fig_aug_sz.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_aug_sz.update_layout(yaxis_range=[0, 385000], margin=dict(l=10, r=10, t=12, b=10))
            st.plotly_chart(style_fig(fig_aug_sz), width="stretch")

        with a2:
            st.subheader("Dampak Augmentasi (Delta Macro-F1 vs. Original)")
            ori_map = BENCHMARK_ALL[BENCHMARK_ALL["Kondisi"] == "A (Original)"].set_index("Model")["Macro-F1"].to_dict()
            df_delta = BENCHMARK_ALL[BENCHMARK_ALL["Kondisi"] != "A (Original)"].copy()
            df_delta["Delta Macro-F1"] = df_delta.apply(lambda r: round(r["Macro-F1"] - ori_map[r["Model"]], 4), axis=1)
            fig_delta = px.bar(
                df_delta,
                x="Model",
                y="Delta Macro-F1",
                color="Kondisi",
                barmode="group",
                text="Delta Macro-F1",
                color_discrete_sequence=["#F87171", "#34D399", "#60A5FA"],
                height=360,
            )
            fig_delta.update_traces(texttemplate="%{text:+.3f}", textposition="outside")
            fig_delta.update_layout(yaxis_range=[-0.06, 0.055], margin=dict(l=10, r=10, t=12, b=10), legend_title_text="")
            st.plotly_chart(style_fig(fig_delta), width="stretch")

        st.subheader("Rekapitulasi 4 Kondisi Dataset Latih (Tahap 2)")
        st.dataframe(AUGMENTASI_SUMMARY, width="stretch", hide_index=True)

    # ---- TAB 3: KLASIK (DECISION TREE) ----
    with t_dt:
        fig_dt = px.bar(
            DT_ALL_12,
            x="Kondisi",
            y="Macro-F1",
            color="Fitur",
            barmode="group",
            text="Macro-F1",
            color_discrete_sequence=["#A78BFA", "#F87171", "#60A5FA"],
            height=380,
            title="Perbandingan Representasi Fitur Decision Tree (TF-IDF vs. BoW vs. N-gram n=2)",
        )
        fig_dt.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_dt.update_layout(yaxis_range=[0, 0.82], margin=dict(l=10, r=10, t=42, b=10), legend_title_text="")
        st.plotly_chart(style_fig(fig_dt), width="stretch")

        st.subheader("Rekap 12 Eksperimen Decision Tree (Kode a–l)")
        st.dataframe(DT_ALL_12, width="stretch", hide_index=True)

    # ---- TAB 4: DEEP LEARNING (RNN & LSTM) ----
    with t_dl:
        d1, d2 = st.columns(2)
        with d1:
            fig_dl = px.bar(
                DL_ALL_8,
                x="Kondisi",
                y="Macro-F1",
                color="Arsitektur",
                barmode="group",
                text="Macro-F1",
                color_discrete_map={"RNN": "#F87171", "LSTM": "#60A5FA"},
                height=370,
                title="Macro-F1 (Test): SimpleRNN vs. LSTM",
            )
            fig_dl.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fig_dl.update_layout(yaxis_range=[0, 0.88], margin=dict(l=10, r=10, t=42, b=10), legend_title_text="")
            st.plotly_chart(style_fig(fig_dl), width="stretch")

        with d2:
            fig_dl_t = px.bar(
                DL_ALL_8,
                x="Kode",
                y="Waktu (detik)",
                color="Arsitektur",
                text="Waktu (detik)",
                color_discrete_map={"RNN": "#F87171", "LSTM": "#60A5FA"},
                height=370,
                title="Waktu Pelatihan 8 Eksperimen RNN & LSTM (detik)",
            )
            fig_dl_t.update_traces(texttemplate="%{text:.0f}s", textposition="outside")
            fig_dl_t.update_layout(yaxis_range=[0, 1250], margin=dict(l=10, r=10, t=42, b=10), legend_title_text="")
            st.plotly_chart(style_fig(fig_dl_t), width="stretch")

        st.subheader("Rekap 8 Eksperimen RNN & LSTM + Dinamika Pelatihan")
        st.dataframe(DL_ALL_8, width="stretch", hide_index=True)

    # ---- TAB 5: TRANSFER LEARNING (INDOBERT FULL VS LORA) ----
    with t_tl:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("F1-Score Per Kelas")
            pilih_tl = st.radio("Mode Fine-Tuning", ["IndoBERT Full (Tahap 5)", "IndoBERT + LoRA (Tahap 6)"], horizontal=True)
            src_cls = INDOBERT_PER_CLASS if "Full" in pilih_tl else LORA_PER_CLASS
            df_cls_m = src_cls.melt(
                id_vars="Eksperimen",
                value_vars=["Positif", "Negatif", "Netral", "Tidak Terkategori"],
                var_name="Kelas",
                value_name="F1-Score",
            )
            fig_cls = px.bar(
                df_cls_m,
                x="Kelas",
                y="F1-Score",
                color="Eksperimen",
                barmode="group",
                text="F1-Score",
                color_discrete_sequence=["#8B5CF6", "#F87171", "#C084FC", "#60A5FA"],
                height=340,
            )
            fig_cls.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fig_cls.update_layout(yaxis_range=[0, 1.08], margin=dict(l=10, r=10, t=12, b=10), legend_title_text="")
            st.plotly_chart(style_fig(fig_cls), width="stretch")

        with c2:
            st.subheader("Dinamika Pelatihan IndoBERT Full (4 Epoch)")
            sel_hist = st.selectbox("Eksperimen", list(INDOBERT_HISTORY.keys()), index=2)
            h = INDOBERT_HISTORY[sel_hist]
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Scatter(x=h["epoch"], y=h["train_acc"], mode="lines+markers", name="Train Accuracy", line=dict(color="#60A5FA", width=2)))
            fig_hist.add_trace(go.Scatter(x=h["epoch"], y=h["val_acc"], mode="lines+markers", name="Val Accuracy", line=dict(color="#34D399", width=2)))
            fig_hist.add_trace(go.Scatter(x=h["epoch"], y=h["val_macro_f1"], mode="lines+markers", name="Val Macro-F1", line=dict(color="#A78BFA", width=2.5, dash="dash")))
            fig_hist.update_layout(
                xaxis=dict(title="Epoch", tickvals=[1, 2, 3, 4]),
                yaxis=dict(title="Skor", range=[0.6, 1.02]),
                height=340,
                margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(style_fig(fig_hist), width="stretch")

        st.subheader("Perbandingan Efisiensi: IndoBERT Full vs. IndoBERT + LoRA")
        eff_df = pd.DataFrame([
            {"Metode": "IndoBERT Full (Tahap 5)", "Parameter Dilatih": "124.444.420 (100%)", "Ukuran Bobot": "~498 MB / model", "Waktu Latih": "57–112 menit", "Rata-rata Macro-F1": 0.8131, "Terbaik (Macro-F1)": "0.8320 (C_IndoBERT)"},
            {"Metode": "IndoBERT + LoRA (Tahap 6)", "Parameter Dilatih": "887.812 (0,71%)", "Ukuran Bobot": "3,56 MB / adaptor", "Waktu Latih": "38–75 menit (GPU Peak ~1,6 GB)", "Rata-rata Macro-F1": 0.7521, "Terbaik (Macro-F1)": "0.7808 (C_IndoBERT_LoRA)"},
        ])
        st.dataframe(eff_df, width="stretch", hide_index=True)

        st.markdown("##### Rekap 4 Eksperimen IndoBERT Full (Tahap 5)")
        st.dataframe(INDOBERT_PER_CLASS, width="stretch", hide_index=True)

        st.markdown("##### Rekap 4 Eksperimen IndoBERT + LoRA (Tahap 6)")
        st.dataframe(LORA_PER_CLASS, width="stretch", hide_index=True)
