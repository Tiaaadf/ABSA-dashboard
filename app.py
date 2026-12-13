import html
import math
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

TEAM_MEMBERS = [
    {"Nama": "Andini Wardaningrum", "NIM": "202310370311453"},
    {"Nama": "Tia Dwi Febrianti", "NIM": "202310370311460"},
    {"Nama": "Jelita Aufashshifaari Zahda Putri Prayitno", "NIM": "202310370311464"},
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
        .info-panel {
            background: rgba(25, 19, 43, 0.65);
            border: 1px solid rgba(167, 139, 250, 0.20);
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
            font-size: 0.9rem;
            color: #E2DCF5;
            line-height: 1.55;
            box-shadow: 0 2px 14px rgba(139, 92, 246, 0.08);
        }
        .info-panel h4 {
            margin: 0 0 0.45rem 0;
            font-size: 1rem;
            color: #C4B5FD !important;
        }
        .info-panel ul {
            margin: 0.35rem 0 0 0;
            padding-left: 1.15rem;
        }
        .info-panel li {
            margin-bottom: 0.25rem;
        }
        .team-chip {
            background: rgba(139, 92, 246, 0.14);
            border: 1px solid rgba(167, 139, 250, 0.28);
            border-radius: 10px;
            padding: 0.55rem 0.75rem;
            margin-bottom: 0.45rem;
            font-size: 0.82rem;
            color: #EDE9FE;
        }
        .team-chip span {
            display: block;
            font-size: 0.74rem;
            color: #A59AC4;
            margin-top: 0.1rem;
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
        .review-net { border-left: 3px solid #FBBF24; }
        .review-nc  { border-left: 3px solid #94A3B8; }
        .review-card {
            background: rgba(25, 19, 43, 0.72);
            border: 1px solid rgba(167, 139, 250, 0.22);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 2px 14px rgba(139, 92, 246, 0.08);
        }
        .review-card-head {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.45rem;
        }
        .review-meta {
            font-size: 0.84rem;
            color: #C4B5FD;
            font-weight: 600;
        }
        .review-meta span {
            color: #94A3B8;
            font-weight: 400;
        }
        .review-body {
            font-size: 0.9rem;
            color: #EDE9FE;
            line-height: 1.55;
            white-space: pre-wrap;
            word-break: break-word;
        }
        .pill-group {
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
            align-items: center;
        }
        .sent-pill {
            display: inline-block;
            padding: 0.14rem 0.55rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.2px;
        }
        .pill-pos { background: rgba(52, 211, 153, 0.16); color: #34D399; border: 1px solid rgba(52, 211, 153, 0.35); }
        .pill-neg { background: rgba(248, 113, 113, 0.16); color: #F87171; border: 1px solid rgba(248, 113, 113, 0.35); }
        .pill-net { background: rgba(251, 191, 36, 0.16); color: #FBBF24; border: 1px solid rgba(251, 191, 36, 0.35); }
        .pill-nc  { background: rgba(148, 163, 184, 0.16); color: #CBD5E1; border: 1px solid rgba(148, 163, 184, 0.35); }
        .pill-conf { background: rgba(139, 92, 246, 0.16); color: #C4B5FD; border: 1px solid rgba(167, 139, 250, 0.35); }
        .diff-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
            gap: 0.75rem;
            margin-top: 0.35rem;
        }
        .diff-col {
            background: rgba(15, 11, 26, 0.45);
            border: 1px solid rgba(167, 139, 250, 0.16);
            border-radius: 8px;
            padding: 0.65rem 0.8rem;
        }
        .diff-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.4px;
            color: #A59AC4;
            margin-bottom: 0.25rem;
        }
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
        BASE_DIR / "deploy_web" / "data" / "hasil_absa_semua_data.csv",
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


def sentiment_pill_html(label: str, prefix: str = "") -> str:
    cls_map = {
        "positif": "pill-pos",
        "negatif": "pill-neg",
        "netral": "pill-net",
        "tidak terkategori": "pill-nc",
    }
    cls = cls_map.get(str(label).strip().lower(), "pill-nc")
    text = f"{prefix}{label}" if prefix else str(label)
    return f'<span class="sent-pill {cls}">{html.escape(text)}</span>'


def render_review_card(cafe: str, wilayah: str, ulasan: str, sentimen: str, conf):
    border_map = {
        "positif": "review-pos",
        "negatif": "review-neg",
        "netral": "review-net",
        "tidak terkategori": "review-nc",
    }
    border_cls = border_map.get(str(sentimen).strip().lower(), "review-nc")
    conf_pill = (
        f'<span class="sent-pill pill-conf">Conf: {float(conf):.2f}</span>'
        if pd.notna(conf)
        else ""
    )
    st.markdown(
        f"""
        <div class="review-card {border_cls}">
            <div class="review-card-head">
                <div class="review-meta">{html.escape(str(cafe))} <span>· {html.escape(str(wilayah))}</span></div>
                <div class="pill-group">{sentiment_pill_html(sentimen)}{conf_pill}</div>
            </div>
            <div class="review-body">{html.escape(str(ulasan))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_conflict_card(row):
    st.markdown(
        f"""
        <div class="review-card review-nc">
            <div class="review-card-head">
                <div class="review-meta">ID #{int(row["id_review"])} <span>· Aspek: {html.escape(str(row["Aspek"]))}</span></div>
                <div class="pill-group">
                    {sentiment_pill_html(row["jel (fallback)"], "jel: ")}
                    {sentiment_pill_html(row["tia"], "tia: ")}
                    {sentiment_pill_html(row["arda"], "arda: ")}
                </div>
            </div>
            <div class="review-body">{html.escape(str(row["Teks Ulasan"]))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_before_after_card(title: str, before_txt: str, after_txt: str, badge_txt: str = "", before_lbl: str = "Before", after_lbl: str = "After"):
    badge_html = f'<span class="sent-pill pill-conf">{html.escape(badge_txt)}</span>' if badge_txt else ""
    st.markdown(
        f"""
        <div class="review-card">
            <div class="review-card-head">
                <div class="review-meta">{html.escape(str(title))}</div>
                <div class="pill-group">{badge_html}</div>
            </div>
            <div class="diff-grid">
                <div class="diff-col">
                    <div class="diff-label">{html.escape(before_lbl)}</div>
                    <div class="review-body">{html.escape(str(before_txt))}</div>
                </div>
                <div class="diff-col">
                    <div class="diff-label">{html.escape(after_lbl)}</div>
                    <div class="review-body">{html.escape(str(after_txt))}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_confusion_matrix_fig(matrix: np.ndarray, title: str, normalized: bool = False):
    """Membangun heatmap Confusion Matrix interaktif untuk model IndoBERT / LoRA."""
    cm_labels = ["positif", "negatif", "netral", "tidak terkategori"]
    if normalized:
        row_sums = matrix.sum(axis=1, keepdims=True)
        z_vals = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums != 0)
        text_vals = [[f"{v:.2%}" for v in row] for row in z_vals]
        colorscale = "Purples"
        zmax = 1.0
    else:
        z_vals = matrix
        text_vals = [[f"{int(v):,}" for v in row] for row in matrix]
        colorscale = "Purples"
        zmax = float(matrix.max())

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=cm_labels,
            y=cm_labels,
            text=text_vals,
            texttemplate="%{text}",
            textfont=dict(size=12),
            colorscale=colorscale,
            zmin=0,
            zmax=zmax,
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Nilai: %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis=dict(title="Prediksi", side="bottom"),
        yaxis=dict(title="Aktual", autorange="reversed"),
        height=370,
        margin=dict(l=10, r=10, t=42, b=15),
    )
    return style_fig(fig)


# -----------------------------------------------------------------------------
# DATA BENCHMARK & PIPELINE RESMI (TOTAL 28 EKSPERIMEN)
# -----------------------------------------------------------------------------
FLEISS_KAPPA_ASPEK = pd.DataFrame([
    {"Aspek": "Suasana", "Fleiss' Kappa": 0.6778, "Kategori": "Substantial"},
    {"Aspek": "Makanan & Minuman", "Fleiss' Kappa": 0.6505, "Kategori": "Substantial"},
    {"Aspek": "Fasilitas", "Fleiss' Kappa": 0.6453, "Kategori": "Substantial"},
    {"Aspek": "Harga", "Fleiss' Kappa": 0.6032, "Kategori": "Moderate–Substantial"},
    {"Aspek": "Pelayanan", "Fleiss' Kappa": 0.5817, "Kategori": "Moderate"},
    {"Aspek": "Lokasi Parkir", "Fleiss' Kappa": 0.3803, "Kategori": "Fair"},
    {"Aspek": "Jam Operasional", "Fleiss' Kappa": 0.2968, "Kategori": "Fair"},
])

GOLD_LABEL_DIST = pd.DataFrame([
    {"Kelas": "positif", "Jumlah": 389},
    {"Kelas": "negatif", "Jumlah": 144},
    {"Kelas": "netral", "Jumlah": 159},
    {"Kelas": "tidak terkategori", "Jumlah": 1408},
])

KONFLIK_SAMPLE = pd.DataFrame([
    {"id_review": 40, "Aspek": "makanan_minuman", "jel (fallback)": "tidak terkategori", "tia": "negatif", "arda": "netral", "Teks Ulasan": "Pelayanannya oke, tapi ternyata kalau mau duduk di lantai atas ada minimal order per orang harus order makan dan minum, jadi kalo cuman untuk ngopi aja tidak di rekomendasikan. Toilet nya kotor tidak terawat"},
    {"id_review": 58, "Aspek": "makanan_minuman", "jel (fallback)": "positif", "tia": "negatif", "arda": "tidak terkategori", "Teks Ulasan": "Selalu untuk rasa taste no 1 di kelasnya. Suasana enak. Orangnya ramah sopan mau lama nongkrong pun gak di usir Dan pelayanan extra cepat"},
    {"id_review": 68, "Aspek": "makanan_minuman", "jel (fallback)": "tidak terkategori", "tia": "netral", "arda": "negatif", "Teks Ulasan": "Tempat favoritku ngopi sejak shelter pertama kali buka sampai sekaranggg. Sayang mas Abon. Semoga selalu diberikan kesehatan dan kelancaran rezeki. Amien YRA"},
    {"id_review": 72, "Aspek": "makanan_minuman", "jel (fallback)": "positif", "tia": "tidak terkategori", "arda": "netral", "Teks Ulasan": "Murah banget makanan dan minumannya, apalagi Mie Nyemeknya 😍🔥. Include Wifi juga, warkopnya cocok banget buat WFC rame-rame bareng temen ✨"},
    {"id_review": 79, "Aspek": "makanan_minuman", "jel (fallback)": "positif", "tia": "netral", "arda": "negatif", "Teks Ulasan": "Best banget gapernah nyesel ke nara makanan sm coffe nya enak pwoll , tempat luas , dan pelayanan sangat ramah💗💗"},
])

PIPELINE_STAGES_SUMMARY = pd.DataFrame([
    {"Proses": "Normalisasi 3 Anotator", "Before": "3 file mentah terpisah (jel, tia, arda) dengan variasi spasi/NaN", "After": "300 baris identik (100% urutan cocok), 0 label di luar 4 kelas"},
    {"Proses": "Konsolidasi Label Gold", "Before": "6.300 suara (300 ulasan × 7 aspek × 3 anotator)", "After": "2.100 label final via majority vote; 50 konflik 3 arah (48 ulasan) memakai fallback 'jel'"},
    {"Proses": "Reliabilitas Anotasi", "Before": "Belum terukur", "After": "Fleiss' Kappa gabungan = 0,6070 (rentang 0,2968–0,6778)"},
    {"Proses": "Evaluasi Pelabel Acuan", "Before": "300 ulasan gold belum dibagi", "After": "240 acuan / 60 held-out → Acc 0,7119 | Macro-F1 0,4660 | Kappa 0,3829; lalu retrain penuh 300 gold"},
    {"Proses": "Pembersihan & Silver Labeling", "Before": "31.702 ulasan mentah (tanpa label 7 aspek)", "After": "29.382 ulasan unik bersih (−2.320 / −7,32%): 295 manual (1,00%) + 29.087 model (99,00%)"},
    {"Proses": "Penandaan Confidence Rendah", "Before": "Belum ada skor rata-rata confidence", "After": "2.909 ulasan (10% terbawah, conf_rata2 0,3430–0,3870) diekspor untuk audit"},
    {"Proses": "Split 80/10/10 & Format Long", "Before": "29.382 baris wide (1 baris/ulasan)", "After": "Train 164.535 | Val 20.566 | Test 20.573 (20.566 bersih DL/TL setelah hapus 7 baris NaN)"},
])

SPLIT_CLASS_DIST = pd.DataFrame([
    {"Berkas": "train_ori",      "Total Baris": 164535, "positif": 32678, "negatif": 4682, "netral": 5062,  "tidak terkategori": 122113},
    {"Berkas": "train_back",     "Total Baris": 328930, "positif": 65343, "negatif": 9361, "netral": 10119, "tidak terkategori": 244107},
    {"Berkas": "train_semantic", "Total Baris": 327985, "positif": 65224, "negatif": 9346, "netral": 10085, "tidak terkategori": 243330},
    {"Berkas": "train_deletion", "Total Baris": 270578, "positif": 56818, "negatif": 8284, "netral": 8121,  "tidak terkategori": 197355},
    {"Berkas": "val",            "Total Baris": 20566,  "positif": 4052,  "negatif": 588,  "netral": 634,   "tidak terkategori": 15292},
    {"Berkas": "test (bersih)",  "Total Baris": 20566,  "positif": 4058,  "negatif": 578,  "netral": 638,   "tidak terkategori": 15292},
])

OVERLAP_TABLE = pd.DataFrame([
    {"Data Latih": "A. Original",           "Overlap dengan Val (pasangan)": 168, "Overlap dengan Test (pasangan)": 203, "% dari Val": "0,82%", "% dari Test": "0,99%"},
    {"Data Latih": "B. Back Translation",   "Overlap dengan Val (pasangan)": 175, "Overlap dengan Test (pasangan)": 217, "% dari Val": "0,85%", "% dari Test": "1,06%"},
    {"Data Latih": "C. Semantic Insertion", "Overlap dengan Val (pasangan)": 168, "Overlap dengan Test (pasangan)": 203, "% dari Val": "0,82%", "% dari Test": "0,99%"},
    {"Data Latih": "D. Random Deletion",    "Overlap dengan Val (pasangan)": 203, "Overlap dengan Test (pasangan)": 259, "% dari Val": "0,99%", "% dari Test": "1,26%"},
])

AUGMENTASI_SUMMARY = pd.DataFrame([
    {"Kondisi": "A. Original",           "Ulasan Unik": 23505, "Ulasan Berubah": 0,     "Total Baris Long": 164535, "Penambahan (%)": 0.00,  "Metode / Model": "Data latih asli (tanpa augmentasi)"},
    {"Kondisi": "B. Back Translation",   "Ulasan Unik": 23505, "Ulasan Berubah": 23485, "Total Baris Long": 328930, "Penambahan (%)": 99.91, "Metode / Model": "facebook/nllb-200-distilled-600M (ID → JP → ID, batch=16)"},
    {"Kondisi": "C. Semantic Insertion", "Ulasan Unik": 23505, "Ulasan Berubah": 23350, "Total Baris Long": 327985, "Penambahan (%)": 99.34, "Metode / Model": "Masked LM indolem/indobert-base-uncased (ratio=0,10, maxw=100)"},
    {"Kondisi": "D. Random Deletion",    "Ulasan Unik": 23505, "Ulasan Berubah": 15149, "Total Baris Long": 270578, "Penambahan (%)": 64.45, "Metode / Model": "Penghapusan acak tiap kata dengan peluang p = 0,10"},
])

AUGMENTASI_EXAMPLES = pd.DataFrame([
    {"id": 0, "Before (review_text ori)": 'Salah satu cabang tomoro ternyaman tempat luas suasana yg "cozy"', "After (review_text augmentasi)": "Salah cabang tomoro ternyaman tempat luas suasana yg", "Teknik / Label": "random_deletion (positif)"},
    {"id": 0, "Before (review_text ori)": 'Salah satu cabang tomoro ternyaman tempat luas suasana yg "cozy"', "After (review_text augmentasi)": "Salah satu cabang yang paling nyaman di Tomoro adalah suasana yang luas dan nyaman.", "Teknik / Label": "back_translation (positif)"},
    {"id": 0, "Before (review_text ori)": 'Salah satu cabang tomoro ternyaman tempat luas suasana yg "cozy"', "After (review_text augmentasi)": 'Salah satu cabang tomoro ternyaman tempat luas suasana yg "cozy" .', "Teknik / Label": "semantic_insertion (positif)"},
    {"id": 2, "Before (review_text ori)": "amazed karna tomoro bangkalan ternyata sangat oke, barista ramah n rasa enak", "After (review_text augmentasi)": "karna tomoro ternyata sangat oke, barista ramah n rasa enak", "Teknik / Label": "random_deletion (NC)"},
    {"id": 2, "Before (review_text ori)": "amazed karna tomoro bangkalan ternyata sangat oke, barista ramah n rasa enak", "After (review_text augmentasi)": "Tomoro sangat baik. Dia baik-baik saja.", "Teknik / Label": "back_translation (NC)"},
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

DT_PER_CLASS = pd.DataFrame([
    {"Eksperimen": "a. DT + TF-IDF + Ori",                "Positif": 0.7476, "Negatif": 0.4566, "Netral": 0.5596, "Tidak Terkategori": 0.9275, "Test Acc": 0.8703, "Macro-F1": 0.6728},
    {"Eksperimen": "b. DT + TF-IDF + Back Translation",   "Positif": 0.7349, "Negatif": 0.4366, "Netral": 0.5357, "Tidak Terkategori": 0.9249, "Test Acc": 0.8654, "Macro-F1": 0.6581},
    {"Eksperimen": "c. DT + TF-IDF + Semantic Insertion", "Positif": 0.7211, "Negatif": 0.4755, "Netral": 0.5308, "Tidak Terkategori": 0.9071, "Test Acc": 0.8386, "Macro-F1": 0.6586},
    {"Eksperimen": "d. DT + TF-IDF + Random Deletion",    "Positif": 0.7562, "Negatif": 0.4326, "Netral": 0.5046, "Tidak Terkategori": 0.9300, "Test Acc": 0.8745, "Macro-F1": 0.6559},
    {"Eksperimen": "e. DT + N-gram (n=2) + Ori",          "Positif": 0.5394, "Negatif": 0.3515, "Netral": 0.4231, "Tidak Terkategori": 0.8860, "Test Acc": 0.8033, "Macro-F1": 0.5500},
    {"Eksperimen": "i. DT + BoW + Ori",                   "Positif": 0.7488, "Negatif": 0.4471, "Netral": 0.5489, "Tidak Terkategori": 0.9272, "Test Acc": 0.8693, "Macro-F1": 0.6680},
    {"Eksperimen": "k. DT + BoW + Semantic Insertion",    "Positif": 0.7432, "Negatif": 0.4522, "Netral": 0.5525, "Tidak Terkategori": 0.9260, "Test Acc": 0.8670, "Macro-F1": 0.6685},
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

DL_VS_DT = pd.DataFrame([
    {"Kondisi Data": "A. Original",           "Decision Tree Terbaik": "TF-IDF (a)", "Macro-F1 DT": 0.6728, "Macro-F1 RNN": 0.4886, "Macro-F1 LSTM": 0.7317, "Selisih LSTM − DT": "+0.0589"},
    {"Kondisi Data": "B. Back Translation",   "Decision Tree Terbaik": "BoW (j)",    "Macro-F1 DT": 0.6667, "Macro-F1 RNN": 0.4901, "Macro-F1 LSTM": 0.6912, "Selisih LSTM − DT": "+0.0245"},
    {"Kondisi Data": "C. Semantic Insertion", "Decision Tree Terbaik": "BoW (k)",    "Macro-F1 DT": 0.6685, "Macro-F1 RNN": 0.5044, "Macro-F1 LSTM": 0.7223, "Selisih LSTM − DT": "+0.0538"},
    {"Kondisi Data": "D. Random Deletion",    "Decision Tree Terbaik": "BoW (l)",    "Macro-F1 DT": 0.6665, "Macro-F1 RNN": 0.5086, "Macro-F1 LSTM": 0.7232, "Selisih LSTM − DT": "+0.0567"},
])

BENCHMARK_ALL = pd.DataFrame([
    {"Kondisi": "A (Original)", "Model": "Decision Tree",    "Varian": "TF-IDF (a)",        "Test Accuracy": 0.8703, "Macro-F1": 0.6728, "Weighted-F1": 0.8674},
    {"Kondisi": "A (Original)", "Model": "RNN",              "Varian": "SimpleRNN",         "Test Accuracy": 0.6706, "Macro-F1": 0.4886, "Weighted-F1": 0.7173},
    {"Kondisi": "A (Original)", "Model": "LSTM",             "Varian": "LSTM-64",           "Test Accuracy": 0.8745, "Macro-F1": 0.7317, "Weighted-F1": 0.8797},
    {"Kondisi": "A (Original)", "Model": "IndoBERT + LoRA",  "Varian": "LoRA r=16 (0,71%)", "Test Accuracy": 0.8839, "Macro-F1": 0.7487, "Weighted-F1": 0.8901},
    {"Kondisi": "A (Original)", "Model": "IndoBERT Full",    "Varian": "indobert-base-p1",  "Test Accuracy": 0.9182, "Macro-F1": 0.8134, "Weighted-F1": 0.9206},

    {"Kondisi": "B (Back Translation)", "Model": "Decision Tree",   "Varian": "BoW (j)",           "Test Accuracy": 0.8670, "Macro-F1": 0.6667, "Weighted-F1": 0.8645},
    {"Kondisi": "B (Back Translation)", "Model": "RNN",             "Varian": "SimpleRNN",         "Test Accuracy": 0.6594, "Macro-F1": 0.4901, "Weighted-F1": 0.7045},
    {"Kondisi": "B (Back Translation)", "Model": "LSTM",            "Varian": "LSTM-64",           "Test Accuracy": 0.8471, "Macro-F1": 0.6912, "Weighted-F1": 0.8572},
    {"Kondisi": "B (Back Translation)", "Model": "IndoBERT + LoRA", "Varian": "LoRA r=16 (0,71%)", "Test Accuracy": 0.8635, "Macro-F1": 0.7221, "Weighted-F1": 0.8725},
    {"Kondisi": "B (Back Translation)", "Model": "IndoBERT Full",   "Varian": "indobert-base-p1",  "Test Accuracy": 0.9046, "Macro-F1": 0.7898, "Weighted-F1": 0.9079},

    {"Kondisi": "C (Semantic Insertion)", "Model": "Decision Tree",   "Varian": "BoW (k)",           "Test Accuracy": 0.8670, "Macro-F1": 0.6685, "Weighted-F1": 0.8651},
    {"Kondisi": "C (Semantic Insertion)", "Model": "RNN",             "Varian": "SimpleRNN",         "Test Accuracy": 0.7015, "Macro-F1": 0.5044, "Weighted-F1": 0.7376},
    {"Kondisi": "C (Semantic Insertion)", "Model": "LSTM",            "Varian": "LSTM-64",           "Test Accuracy": 0.8728, "Macro-F1": 0.7223, "Weighted-F1": 0.8784},
    {"Kondisi": "C (Semantic Insertion)", "Model": "IndoBERT + LoRA", "Varian": "LoRA r=16 (0,71%)", "Test Accuracy": 0.8984, "Macro-F1": 0.7808, "Weighted-F1": 0.9030},
    {"Kondisi": "C (Semantic Insertion)", "Model": "IndoBERT Full",   "Varian": "indobert-base-p1",  "Test Accuracy": 0.9278, "Macro-F1": 0.8320, "Weighted-F1": 0.9282},

    {"Kondisi": "D (Random Deletion)", "Model": "Decision Tree",   "Varian": "BoW (l)",           "Test Accuracy": 0.8676, "Macro-F1": 0.6665, "Weighted-F1": 0.8648},
    {"Kondisi": "D (Random Deletion)", "Model": "RNN",             "Varian": "SimpleRNN",         "Test Accuracy": 0.7179, "Macro-F1": 0.5086, "Weighted-F1": 0.7425},
    {"Kondisi": "D (Random Deletion)", "Model": "LSTM",            "Varian": "LSTM-64",           "Test Accuracy": 0.8755, "Macro-F1": 0.7232, "Weighted-F1": 0.8820},
    {"Kondisi": "D (Random Deletion)", "Model": "IndoBERT + LoRA", "Varian": "LoRA r=16 (0,71%)", "Test Accuracy": 0.8888, "Macro-F1": 0.7568, "Weighted-F1": 0.8941},
    {"Kondisi": "D (Random Deletion)", "Model": "IndoBERT Full",   "Varian": "indobert-base-p1",  "Test Accuracy": 0.9196, "Macro-F1": 0.8172, "Weighted-F1": 0.9210},
])

COMPARISON_MATRIX_TABLE = pd.DataFrame([
    {"Kondisi Data": "A. Original",           "DT Terbaik": "0.6728 (TF-IDF)", "RNN": 0.4886, "LSTM": 0.7317, "IndoBERT + LoRA": 0.7487, "IndoBERT Full": 0.8134, "Full − LoRA": "+0.0647", "Full − LSTM": "+0.0817", "Full − DT": "+0.1406"},
    {"Kondisi Data": "B. Back Translation",   "DT Terbaik": "0.6667 (BoW)",    "RNN": 0.4901, "LSTM": 0.6912, "IndoBERT + LoRA": 0.7221, "IndoBERT Full": 0.7898, "Full − LoRA": "+0.0677", "Full − LSTM": "+0.0986", "Full − DT": "+0.1231"},
    {"Kondisi Data": "C. Semantic Insertion", "DT Terbaik": "0.6685 (BoW)",    "RNN": 0.5044, "LSTM": 0.7223, "IndoBERT + LoRA": 0.7808, "IndoBERT Full": 0.8320, "Full − LoRA": "+0.0512", "Full − LSTM": "+0.1097", "Full − DT": "+0.1635"},
    {"Kondisi Data": "D. Random Deletion",    "DT Terbaik": "0.6665 (BoW)",    "RNN": 0.5086, "LSTM": 0.7232, "IndoBERT + LoRA": 0.7568, "IndoBERT Full": 0.8172, "Full − LoRA": "+0.0604", "Full − LSTM": "+0.0940", "Full − DT": "+0.1507"},
    {"Kondisi Data": "Rata-rata Lintas Kondisi", "DT Terbaik": "0.6686",       "RNN": 0.4979, "LSTM": 0.7171, "IndoBERT + LoRA": 0.7521, "IndoBERT Full": 0.8131, "Full − LoRA": "+0.0610", "Full − LSTM": "+0.0960", "Full − DT": "+0.1445"},
])

INDOBERT_PER_CLASS = pd.DataFrame([
    {"Eksperimen": "A_IndoBERT (Original)",           "Positif": 0.8594, "Negatif": 0.7195, "Netral": 0.7217, "Tidak Terkategori": 0.9527, "Test Acc": 0.9182, "Prec (macro)": 0.7772, "Rec (macro)": 0.8579, "Macro-F1": 0.8134, "Weighted-F1": 0.9206, "Val Macro-F1": 0.8091, "Train Acc": 0.9482, "max_len": 88, "Epoch": "4 / 4", "Waktu (detik)": 3441.7, "Waktu (menit)": 57.4},
    {"Eksperimen": "B_IndoBERT (Back Translation)",   "Positif": 0.8341, "Negatif": 0.6891, "Netral": 0.6911, "Tidak Terkategori": 0.9448, "Test Acc": 0.9046, "Prec (macro)": 0.7527, "Rec (macro)": 0.8369, "Macro-F1": 0.7898, "Weighted-F1": 0.9079, "Val Macro-F1": 0.7854, "Train Acc": 0.8843, "max_len": 80, "Epoch": "4 / 4", "Waktu (detik)": 6485.4, "Waktu (menit)": 108.1},
    {"Eksperimen": "C_IndoBERT (Semantic Insertion)", "Positif": 0.8652, "Negatif": 0.7403, "Netral": 0.7634, "Tidak Terkategori": 0.9589, "Test Acc": 0.9278, "Prec (macro)": 0.8297, "Rec (macro)": 0.8344, "Macro-F1": 0.8320, "Weighted-F1": 0.9282, "Val Macro-F1": 0.8186, "Train Acc": 0.9807, "max_len": 88, "Epoch": "4 / 4", "Waktu (detik)": 6695.5, "Waktu (menit)": 111.6},
    {"Eksperimen": "D_IndoBERT (Random Deletion)",    "Positif": 0.8544, "Negatif": 0.7285, "Netral": 0.7320, "Tidak Terkategori": 0.9539, "Test Acc": 0.9196, "Prec (macro)": 0.7988, "Rec (macro)": 0.8375, "Macro-F1": 0.8172, "Weighted-F1": 0.9210, "Val Macro-F1": 0.8102, "Train Acc": 0.9617, "max_len": 88, "Epoch": "4 / 4", "Waktu (detik)": 3663.7, "Waktu (menit)": 61.1},
])

LORA_PER_CLASS = pd.DataFrame([
    {"Eksperimen": "A_IndoBERT_LoRA (Original)",           "Positif": 0.8133, "Negatif": 0.6056, "Netral": 0.6442, "Tidak Terkategori": 0.9315, "Test Acc": 0.8839, "Prec (macro)": 0.6940, "Rec (macro)": 0.8324, "Macro-F1": 0.7487, "Weighted-F1": 0.8901, "Val Macro-F1": 0.7506, "max_len": 88, "Epoch Terbaik": "4 / 4", "GPU Peak (MB)": 1603.5, "Waktu (detik)": 2301.9, "Waktu (menit)": 38.4},
    {"Eksperimen": "B_IndoBERT_LoRA (Back Translation)",   "Positif": 0.7857, "Negatif": 0.5615, "Netral": 0.6234, "Tidak Terkategori": 0.9177, "Test Acc": 0.8635, "Prec (macro)": 0.6608, "Rec (macro)": 0.8285, "Macro-F1": 0.7221, "Weighted-F1": 0.8725, "Val Macro-F1": 0.7172, "max_len": 80, "Epoch Terbaik": "4 / 4", "GPU Peak (MB)": 1543.2, "Waktu (detik)": 4044.2, "Waktu (menit)": 67.4},
    {"Eksperimen": "C_IndoBERT_LoRA (Semantic Insertion)", "Positif": 0.8284, "Negatif": 0.6629, "Netral": 0.6913, "Tidak Terkategori": 0.9407, "Test Acc": 0.8984, "Prec (macro)": 0.7283, "Rec (macro)": 0.8558, "Macro-F1": 0.7808, "Weighted-F1": 0.9030, "Val Macro-F1": 0.7724, "max_len": 88, "Epoch Terbaik": "4 / 4", "GPU Peak (MB)": 1601.2, "Waktu (detik)": 4502.3, "Waktu (menit)": 75.0},
    {"Eksperimen": "D_IndoBERT_LoRA (Random Deletion)",    "Positif": 0.8140, "Negatif": 0.6150, "Netral": 0.6627, "Tidak Terkategori": 0.9356, "Test Acc": 0.8888, "Prec (macro)": 0.7062, "Rec (macro)": 0.8311, "Macro-F1": 0.7568, "Weighted-F1": 0.8941, "Val Macro-F1": 0.7575, "max_len": 88, "Epoch Terbaik": "3 / 4", "GPU Peak (MB)": 1603.5, "Waktu (detik)": 4074.2, "Waktu (menit)": 67.9},
])

# Confusion Matrix Eksak dari Gambar 6 (C_IndoBERT) & Gambar 10 (C_IndoBERT_LoRA) — Test Set 20.566 baris
CM_C_INDOBERT = np.array([
    [3582,   34,   67,   375],
    [  43,  429,    3,   103],
    [  79,    7,  484,    68],
    [ 518,  111,   76, 14587],
])

CM_C_LORA = np.array([
    [3565,   68,  137,   288],
    [  46,  470,    7,    55],
    [  65,   11,  524,    38],
    [ 873,  291,  210, 13918],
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

# Tabel Rekapitulasi Lengkap 28 Percobaan (Halaman 37–38 Laporan)
REKAP_28_PERCOBAAN = pd.DataFrame([
    # 1. Machine Learning (Klasik) — 12 eksperimen
    {"Paradigma": "Machine Learning (Klasik)", "Kode": "a", "Model": "Decision Tree", "Fitur / Mode": "TF-IDF",       "Dataset": "Original",           "Test Accuracy": 0.8703, "Precision": np.nan, "Recall": np.nan, "Macro-F1": 0.6728, "Weighted-F1": 0.8674, "Val Macro-F1": np.nan},
    {"Paradigma": "Machine Learning (Klasik)", "Kode": "b", "Model": "Decision Tree", "Fitur / Mode": "TF-IDF",       "Dataset": "Back Translation",   "Test Accuracy": 0.8654, "Precision": np.nan, "Recall": np.nan, "Macro-F1": 0.6581, "Weighted-F1": 0.8617, "Val Macro-F1": np.nan},
    {"Paradigma": "Machine Learning (Klasik)", "Kode": "c", "Model": "Decision Tree", "Fitur / Mode": "TF-IDF",       "Dataset": "Semantic Insertion", "Test Accuracy": 0.8386, "Precision": np.nan, "Recall": np.nan, "Macro-F1": 0.6586, "Weighted-F1": 0.8466, "Val Macro-F1": np.nan},
    {"Paradigma": "Machine Learning (Klasik)", "Kode": "d", "Model": "Decision Tree", "Fitur / Mode": "TF-IDF",       "Dataset": "Random Deletion",    "Test Accuracy": 0.8745, "Precision": np.nan, "Recall": np.nan, "Macro-F1": 0.6559, "Weighted-F1": 0.8685, "Val Macro-F1": np.nan},
    {"Paradigma": "Machine Learning (Klasik)", "Kode": "e", "Model": "Decision Tree", "Fitur / Mode": "N-gram (n=2)", "Dataset": "Original",           "Test Accuracy": 0.8033, "Precision": np.nan, "Recall": np.nan, "Macro-F1": 0.5500, "Weighted-F1": 0.7883, "Val Macro-F1": np.nan},
    {"Paradigma": "Machine Learning (Klasik)", "Kode": "f", "Model": "Decision Tree", "Fitur / Mode": "N-gram (n=2)", "Dataset": "Back Translation",   "Test Accuracy": 0.8051, "Precision": np.nan, "Recall": np.nan, "Macro-F1": 0.5529, "Weighted-F1": 0.7895, "Val Macro-F1": np.nan},
    {"Paradigma": "Machine Learning (Klasik)", "Kode": "g", "Model": "Decision Tree", "Fitur / Mode": "N-gram (n=2)", "Dataset": "Semantic Insertion", "Test Accuracy": 0.8028, "Precision": np.nan, "Recall": np.nan, "Macro-F1": 0.5497, "Weighted-F1": 0.7879, "Val Macro-F1": np.nan},
    {"Paradigma": "Machine Learning (Klasik)", "Kode": "h", "Model": "Decision Tree", "Fitur / Mode": "N-gram (n=2)", "Dataset": "Random Deletion",    "Test Accuracy": 0.7997, "Precision": np.nan, "Recall": np.nan, "Macro-F1": 0.5409, "Weighted-F1": 0.7859, "Val Macro-F1": np.nan},
    {"Paradigma": "Machine Learning (Klasik)", "Kode": "i", "Model": "Decision Tree", "Fitur / Mode": "BoW",          "Dataset": "Original",           "Test Accuracy": 0.8693, "Precision": np.nan, "Recall": np.nan, "Macro-F1": 0.6680, "Weighted-F1": 0.8668, "Val Macro-F1": np.nan},
    {"Paradigma": "Machine Learning (Klasik)", "Kode": "j", "Model": "Decision Tree", "Fitur / Mode": "BoW",          "Dataset": "Back Translation",   "Test Accuracy": 0.8670, "Precision": np.nan, "Recall": np.nan, "Macro-F1": 0.6667, "Weighted-F1": 0.8645, "Val Macro-F1": np.nan},
    {"Paradigma": "Machine Learning (Klasik)", "Kode": "k", "Model": "Decision Tree", "Fitur / Mode": "BoW",          "Dataset": "Semantic Insertion", "Test Accuracy": 0.8670, "Precision": np.nan, "Recall": np.nan, "Macro-F1": 0.6685, "Weighted-F1": 0.8651, "Val Macro-F1": np.nan},
    {"Paradigma": "Machine Learning (Klasik)", "Kode": "l", "Model": "Decision Tree", "Fitur / Mode": "BoW",          "Dataset": "Random Deletion",    "Test Accuracy": 0.8676, "Precision": np.nan, "Recall": np.nan, "Macro-F1": 0.6665, "Weighted-F1": 0.8648, "Val Macro-F1": np.nan},
    # 2. Deep Learning — 8 eksperimen
    {"Paradigma": "Deep Learning", "Kode": "A", "Model": "RNN",  "Fitur / Mode": "SimpleRNN-64", "Dataset": "Original",           "Test Accuracy": 0.6706, "Precision": 0.4632, "Recall": 0.6783, "Macro-F1": 0.4886, "Weighted-F1": 0.7173, "Val Macro-F1": 0.4844},
    {"Paradigma": "Deep Learning", "Kode": "B", "Model": "RNN",  "Fitur / Mode": "SimpleRNN-64", "Dataset": "Back Translation",   "Test Accuracy": 0.6594, "Precision": 0.4601, "Recall": 0.6975, "Macro-F1": 0.4901, "Weighted-F1": 0.7045, "Val Macro-F1": 0.4786},
    {"Paradigma": "Deep Learning", "Kode": "C", "Model": "RNN",  "Fitur / Mode": "SimpleRNN-64", "Dataset": "Semantic Insertion", "Test Accuracy": 0.7015, "Precision": 0.4705, "Recall": 0.6514, "Macro-F1": 0.5044, "Weighted-F1": 0.7376, "Val Macro-F1": 0.5046},
    {"Paradigma": "Deep Learning", "Kode": "D", "Model": "RNN",  "Fitur / Mode": "SimpleRNN-64", "Dataset": "Random Deletion",    "Test Accuracy": 0.7179, "Precision": 0.4802, "Recall": 0.6287, "Macro-F1": 0.5086, "Weighted-F1": 0.7425, "Val Macro-F1": 0.5059},
    {"Paradigma": "Deep Learning", "Kode": "A", "Model": "LSTM", "Fitur / Mode": "LSTM-64",      "Dataset": "Original",           "Test Accuracy": 0.8745, "Precision": 0.6889, "Recall": 0.7903, "Macro-F1": 0.7317, "Weighted-F1": 0.8797, "Val Macro-F1": 0.7247},
    {"Paradigma": "Deep Learning", "Kode": "B", "Model": "LSTM", "Fitur / Mode": "LSTM-64",      "Dataset": "Back Translation",   "Test Accuracy": 0.8471, "Precision": 0.6337, "Recall": 0.7911, "Macro-F1": 0.6912, "Weighted-F1": 0.8572, "Val Macro-F1": 0.6854},
    {"Paradigma": "Deep Learning", "Kode": "C", "Model": "LSTM", "Fitur / Mode": "LSTM-64",      "Dataset": "Semantic Insertion", "Test Accuracy": 0.8728, "Precision": 0.6809, "Recall": 0.7804, "Macro-F1": 0.7223, "Weighted-F1": 0.8784, "Val Macro-F1": 0.7173},
    {"Paradigma": "Deep Learning", "Kode": "D", "Model": "LSTM", "Fitur / Mode": "LSTM-64",      "Dataset": "Random Deletion",    "Test Accuracy": 0.8755, "Precision": 0.6742, "Recall": 0.8005, "Macro-F1": 0.7232, "Weighted-F1": 0.8820, "Val Macro-F1": 0.7217},
    # 3. Transfer Learning — 8 eksperimen
    {"Paradigma": "Transfer Learning", "Kode": "A", "Model": "IndoBERT Full",   "Fitur / Mode": "Full Fine-Tuning",  "Dataset": "Original",           "Test Accuracy": 0.9182, "Precision": 0.7772, "Recall": 0.8579, "Macro-F1": 0.8134, "Weighted-F1": 0.9206, "Val Macro-F1": 0.8091},
    {"Paradigma": "Transfer Learning", "Kode": "B", "Model": "IndoBERT Full",   "Fitur / Mode": "Full Fine-Tuning",  "Dataset": "Back Translation",   "Test Accuracy": 0.9046, "Precision": 0.7527, "Recall": 0.8369, "Macro-F1": 0.7898, "Weighted-F1": 0.9079, "Val Macro-F1": 0.7854},
    {"Paradigma": "Transfer Learning", "Kode": "C", "Model": "IndoBERT Full",   "Fitur / Mode": "Full Fine-Tuning",  "Dataset": "Semantic Insertion", "Test Accuracy": 0.9278, "Precision": 0.8297, "Recall": 0.8344, "Macro-F1": 0.8320, "Weighted-F1": 0.9282, "Val Macro-F1": 0.8186},
    {"Paradigma": "Transfer Learning", "Kode": "D", "Model": "IndoBERT Full",   "Fitur / Mode": "Full Fine-Tuning",  "Dataset": "Random Deletion",    "Test Accuracy": 0.9196, "Precision": 0.7988, "Recall": 0.8375, "Macro-F1": 0.8172, "Weighted-F1": 0.9210, "Val Macro-F1": 0.8102},
    {"Paradigma": "Transfer Learning", "Kode": "A", "Model": "IndoBERT + LoRA", "Fitur / Mode": "LoRA (r=16, α=32)", "Dataset": "Original",           "Test Accuracy": 0.8839, "Precision": 0.6940, "Recall": 0.8324, "Macro-F1": 0.7487, "Weighted-F1": 0.8901, "Val Macro-F1": 0.7506},
    {"Paradigma": "Transfer Learning", "Kode": "B", "Model": "IndoBERT + LoRA", "Fitur / Mode": "LoRA (r=16, α=32)", "Dataset": "Back Translation",   "Test Accuracy": 0.8635, "Precision": 0.6608, "Recall": 0.8285, "Macro-F1": 0.7221, "Weighted-F1": 0.8725, "Val Macro-F1": 0.7172},
    {"Paradigma": "Transfer Learning", "Kode": "C", "Model": "IndoBERT + LoRA", "Fitur / Mode": "LoRA (r=16, α=32)", "Dataset": "Semantic Insertion", "Test Accuracy": 0.8984, "Precision": 0.7283, "Recall": 0.8558, "Macro-F1": 0.7808, "Weighted-F1": 0.9030, "Val Macro-F1": 0.7724},
    {"Paradigma": "Transfer Learning", "Kode": "D", "Model": "IndoBERT + LoRA", "Fitur / Mode": "LoRA (r=16, α=32)", "Dataset": "Random Deletion",    "Test Accuracy": 0.8888, "Precision": 0.7062, "Recall": 0.8311, "Macro-F1": 0.7568, "Weighted-F1": 0.8941, "Val Macro-F1": 0.7575},
])

# Tabel Hyperparameter Tahap 4, 5, dan 6
DL_HYPERPARAMS = pd.DataFrame([
    {"Komponen": "Vocabulary (MAX_VOCAB)", "Nilai": "20.000", "Keterangan": "Indeks 0 = padding, indeks 1 = <OOV>"},
    {"Komponen": "Embedding (EMB_DIM)", "Nilai": "128", "Keterangan": "Embedding dilatih dari awal (tanpa pretrained), mask_zero=True"},
    {"Komponen": "Unit Recurrent", "Nilai": "64", "Keterangan": "SimpleRNN(64) atau LSTM(64)"},
    {"Komponen": "Dense & Output", "Nilai": "64 (ReLU) → 4 (Softmax)", "Keterangan": "Klasifikasi 4 kelas sentimen"},
    {"Komponen": "Dropout", "Nilai": "SpatialDropout1D 0,3; Dropout 0,4", "Keterangan": "Setelah Embedding & setelah layer recurrent"},
    {"Komponen": "Optimizer & LR", "Nilai": "Adam, lr=1e-3, clipnorm=1,0", "Keterangan": "Gradient clipping menjaga stabilitas SimpleRNN"},
    {"Komponen": "Fungsi Loss & Bobot", "Nilai": "sparse_categorical_crossentropy", "Keterangan": "class_weight='balanced' dari distribusi kelas data latih"},
    {"Komponen": "Batch, Epoch & EarlyStop", "Nilai": "Batch 64, maks 30 epoch", "Keterangan": "EarlyStopping(val_loss, patience=4, restore_best_weights=True)"},
])

INDOBERT_HYPERPARAMS = pd.DataFrame([
    {"Komponen": "Model Pretrained", "Nilai": "indobenchmark/indobert-base-p1", "Keterangan": "AutoModelForSequenceClassification (4 kelas, 124.444.420 parameter)"},
    {"Komponen": "Format Input & Tokenisasi", "Nilai": "Pasangan (aspek, ulasan)", "Keterangan": "AutoTokenizer IndoBERT (vocab 30.521), truncation='only_second'"},
    {"Komponen": "Panjang Maksimum Token", "Nilai": "88 (A, C, D) dan 80 (B)", "Keterangan": "Persentil ke-95 panjang token train tiap kondisi (kelipatan 8, batas 32–128)"},
    {"Komponen": "Optimizer & Weight Decay", "Nilai": "AdamW, weight_decay = 0,01", "Keterangan": "Weight decay tidak diterapkan pada bias & LayerNorm.weight"},
    {"Komponen": "Learning Rate & Scheduler", "Nilai": "2e-5, Linear Warmup (10%)", "Keterangan": "Gradient clipping max_grad_norm = 1,0 untuk kestabilan fine-tuning"},
    {"Komponen": "Loss & Bobot Kelas", "Nilai": "CrossEntropyLoss (balanced)", "Keterangan": "Bobot kelas dihitung dari distribusi kelas data latih tiap kondisi"},
    {"Komponen": "Batch, Epoch & Precision", "Nilai": "32 (train), 128 (eval), 4 epoch", "Keterangan": "Automatic Mixed Precision (FP16) pada GPU, SEED = 42"},
    {"Komponen": "Seleksi & Early Stopping", "Nilai": "val_macro_f1, patience = 2", "Keterangan": "Bobot dengan validation Macro-F1 terbaik dipulihkan di akhir pelatihan"},
])

LORA_HYPERPARAMS = pd.DataFrame([
    {"Komponen": "Model Pretrained", "Nilai": "indobenchmark/indobert-base-p1", "Keterangan": "AutoModelForSequenceClassification (4 kelas), bobot utama dibekukan"},
    {"Komponen": "Konfigurasi LoRA", "Nilai": "r = 16, lora_alpha = 32, dropout = 0,1", "Keterangan": "peft_type = LORA, task_type = SEQ_CLS, bias = none"},
    {"Komponen": "Target Modul LoRA", "Nilai": "query, key, value", "Keterangan": "Modul classifier, score, dan pre_classifier turut disimpan"},
    {"Komponen": "Parameter Dilatih", "Nilai": "887.812 / 125.332.232 (0,7084%)", "Keterangan": "Ukuran berkas adaptor ~3,56 MB per eksperimen"},
    {"Komponen": "Format Input & Tokenisasi", "Nilai": "Pasangan (aspek, ulasan)", "Keterangan": "max_len = 88 (A, C, D) dan 80 (B)"},
    {"Komponen": "Optimizer & Learning Rate", "Nilai": "AdamW, lr = 2e-4", "Keterangan": "Batch size = 32, 4 epoch, SEED = 42"},
    {"Komponen": "Kriteria Model Terbaik", "Nilai": "val_macro_f1 tertinggi", "Keterangan": "Pemilihan bobot terbaik berdasarkan validation set (tanpa bias test set)"},
])


# -----------------------------------------------------------------------------
# HEADER & SIDEBAR
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="page-header">
        <h1>ABSA Ulasan Kafe — Jawa Timur</h1>
        <p>Aspect-Based Sentiment Analysis 7 Aspek · Machine Learning Klasik, Deep Learning (RNN/LSTM), &amp; Transfer Learning (IndoBERT Full + LoRA)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

df_all = load_dataset()

with st.sidebar:
    st.markdown("#### Menu Navigasi")
    halaman = st.radio(
        "Pilih Halaman",
        [
            "Overview & Analitik Kafe",
            "Rekomendasi Kafe",
            "Pipeline Data & Anotasi",
            "Benchmark & Evaluasi Model",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    if df_all is not None:
        st.caption(
            f"Data terhubung: **{len(df_all):,}** ulasan unik bersih dari **{df_all['nama_cafe'].nunique():,}** kafe "
            f"(295 manual + 29.087 model)."
        )
    else:
        st.warning("File `hasil_absa_semua_data.csv` belum ditemukan.")

    st.divider()
    st.markdown("#### Tim Penyusun")
    for m in TEAM_MEMBERS:
        st.markdown(
            f'<div class="team-chip"><strong>{m["Nama"]}</strong><span>{m["NIM"]}</span></div>',
            unsafe_allow_html=True,
        )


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
    hdr_l, hdr_r = st.columns([3, 1.1])
    with hdr_l:
        st.subheader("Daftar Ulasan Pelanggan")
    with hdr_r:
        mode_ulasan = st.radio(
            "Mode Tampilan Ulasan",
            ["Kartu", "Tabel"],
            horizontal=True,
            label_visibility="collapsed",
            key="mode_ulasan_overview",
        )

    e1, e2, e3 = st.columns([1.2, 1.2, 2])
    asp_map = {nama: kode for kode, nama, _ in ASPEK_LIST}
    sel_asp_nama = e1.selectbox("Aspek", list(asp_map.keys()))
    sel_sent = e2.selectbox("Sentimen", ["negatif", "positif", "netral", "tidak terkategori"])
    keyword = e3.text_input("Cari kata kunci", placeholder="ramah, mahal, parkir, wifi...")

    kode_f = asp_map[sel_asp_nama]
    df_exp = df_view[df_view[f"s_{kode_f}"] == sel_sent]
    if keyword.strip():
        df_exp = df_exp[df_exp["ulasan"].str.contains(keyword.strip(), case=False, na=False)]

    tampil = df_exp[["nama_cafe", "wilayah", "ulasan", f"s_{kode_f}", f"c_{kode_f}"]].head(100).rename(
        columns={
            "nama_cafe": "Nama Kafe",
            "wilayah": "Wilayah",
            "ulasan": "Teks Ulasan",
            f"s_{kode_f}": "Sentimen",
            f"c_{kode_f}": "Confidence",
        }
    ).reset_index(drop=True)

    if tampil.empty:
        st.info("Tidak ada ulasan yang cocok dengan filter ini.")
    elif mode_ulasan == "Kartu":
        per_hal = 10
        tot_hal = max(1, math.ceil(len(tampil) / per_hal))
        c_cap, c_pag = st.columns([3, 1])
        hal_aktif = (
            c_pag.number_input("Halaman", min_value=1, max_value=tot_hal, value=1, step=1, key="pag_ulasan")
            if tot_hal > 1
            else 1
        )
        start_i = (int(hal_aktif) - 1) * per_hal
        end_i = min(start_i + per_hal, len(tampil))
        c_cap.caption(
            f"Menampilkan ulasan **{start_i + 1}–{end_i}** dari **{len(tampil):,}** teratas "
            f"(total **{len(df_exp):,}** ulasan cocok)."
        )
        for _, row in tampil.iloc[start_i:end_i].iterrows():
            render_review_card(
                row["Nama Kafe"],
                row["Wilayah"],
                row["Teks Ulasan"],
                row["Sentimen"],
                row["Confidence"],
            )
    else:
        st.caption(
            f"Menampilkan {len(tampil):,} dari {len(df_exp):,} ulasan. "
            "Klik salah satu baris untuk membaca teks ulasan penuh di bawah tabel."
        )
        ev_ulasan = st.dataframe(
            tampil,
            width="stretch",
            hide_index=True,
            row_height=68,
            on_select="rerun",
            selection_mode="single-row",
            key="tbl_ulasan_overview",
            column_config={
                "Nama Kafe": st.column_config.TextColumn("Nama Kafe", width="medium"),
                "Wilayah": st.column_config.TextColumn("Wilayah", width="small"),
                "Teks Ulasan": st.column_config.TextColumn("Teks Ulasan", width="large"),
                "Sentimen": st.column_config.TextColumn("Sentimen", width="small"),
                "Confidence": st.column_config.NumberColumn("Confidence", format="%.2f", width="small"),
            },
        )
        sel_rows = ev_ulasan.selection.rows if ev_ulasan and ev_ulasan.selection else []
        if sel_rows:
            r_sel = tampil.iloc[sel_rows[0]]
            st.markdown("##### Detail Ulasan Terpilih")
            render_review_card(
                r_sel["Nama Kafe"],
                r_sel["Wilayah"],
                r_sel["Teks Ulasan"],
                r_sel["Sentimen"],
                r_sel["Confidence"],
            )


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
# HALAMAN 3 — PIPELINE DATA & ANOTASI
# =============================================================================
elif halaman == "Pipeline Data & Anotasi":
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Dataset Mentah", "31.702", "Ulasan Google Maps kafe Jawa Timur")
    with k2:
        render_kpi("Korpus Unik Bersih", "29.382", "−2.320 (−7,32%) · 295 manual + 29.087 model")
    with k3:
        render_kpi("Fleiss' Kappa Gabungan", "0.6070", "3 anotator × 300 ulasan × 7 aspek (moderat–substansial)")
    with k4:
        render_kpi("Total Baris Format Long", "205.674", "Split 80/10/10 per id_review (SEED = 42)")

    st.markdown("")
    p_gold, p_silver, p_split = st.tabs([
        "Anotasi & Fleiss' Kappa",
        "Pembersihan & Pelabelan",
        "Split & Augmentasi",
    ])

    # ---- TAB 1: ANOTASI & FLEISS' KAPPA ----
    with p_gold:
        g1, g2 = st.columns([1.35, 1])
        with g1:
            st.subheader("Reliabilitas Anotasi: Fleiss' Kappa per Aspek")
            fig_fk = px.bar(
                FLEISS_KAPPA_ASPEK.sort_values("Fleiss' Kappa", ascending=True),
                x="Fleiss' Kappa",
                y="Aspek",
                orientation="h",
                text="Fleiss' Kappa",
                color="Fleiss' Kappa",
                color_continuous_scale=["#F87171", "#FBBF24", "#A78BFA", "#34D399"],
                height=360,
            )
            fig_fk.add_vline(
                x=0.6070,
                line_dash="dash",
                line_color="#F5F3FF",
                annotation_text="Gabungan = 0,6070",
                annotation_position="top right",
            )
            fig_fk.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            fig_fk.update_layout(
                xaxis_range=[0, 0.82],
                coloraxis_showscale=False,
                margin=dict(l=10, r=20, t=16, b=10),
            )
            st.plotly_chart(style_fig(fig_fk), width="stretch")

        with g2:
            st.subheader("Distribusi Label Gold (2.100 Pasangan)")
            fig_gd = px.pie(
                GOLD_LABEL_DIST,
                names="Kelas",
                values="Jumlah",
                hole=0.52,
                color="Kelas",
                color_discrete_map=SENTIMENT_COLORS,
                height=360,
            )
            fig_gd.update_traces(textinfo="label+value+percent", textfont_size=11)
            fig_gd.update_layout(margin=dict(l=10, r=10, t=16, b=10), showlegend=False)
            st.plotly_chart(style_fig(fig_gd), width="stretch")

        kh_l, kh_r = st.columns([3, 1.1])
        with kh_l:
            st.subheader("Cuplikan Kasus Konflik Tiga Arah")
        with kh_r:
            mode_konflik = st.radio(
                "Mode Tampilan Konflik",
                ["Kartu", "Tabel"],
                horizontal=True,
                label_visibility="collapsed",
                key="mode_konflik_view",
            )
        if mode_konflik == "Kartu":
            for _, row in KONFLIK_SAMPLE.iterrows():
                render_conflict_card(row)
        else:
            st.caption("Klik salah satu baris untuk membaca teks ulasan lengkap di bawah tabel.")
            ev_konflik = st.dataframe(
                KONFLIK_SAMPLE,
                width="stretch",
                hide_index=True,
                row_height=76,
                on_select="rerun",
                selection_mode="single-row",
                key="tbl_konflik",
                column_config={
                    "id_review": st.column_config.NumberColumn("ID", width="small"),
                    "Aspek": st.column_config.TextColumn("Aspek", width="small"),
                    "jel (fallback)": st.column_config.TextColumn("jel (fallback)", width="small"),
                    "tia": st.column_config.TextColumn("tia", width="small"),
                    "arda": st.column_config.TextColumn("arda", width="small"),
                    "Teks Ulasan": st.column_config.TextColumn("Teks Ulasan", width="large"),
                },
            )
            sel_k = ev_konflik.selection.rows if ev_konflik and ev_konflik.selection else []
            if sel_k:
                st.markdown("##### Detail Kasus Konflik Terpilih")
                render_conflict_card(KONFLIK_SAMPLE.iloc[sel_k[0]])

    # ---- TAB 2: PEMBERSIHAN & PELABELAN ----
    with p_silver:
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            render_kpi("Held-Out Accuracy", "0.7119", "Pelabel Acuan (60 ulasan held-out)")
        with s2:
            render_kpi("Held-Out Macro-F1", "0.4660", "TF-IDF (1,2-gram) + LogReg balanced")
        with s3:
            render_kpi("Cohen's Kappa", "0.3829", "Retrain penuh 300 gold sebelum full labeling")
        with s4:
            render_kpi("Confidence Rendah (10%)", "2.909", "conf_rata2 0,3430–0,3870 (audit)")

        st.markdown("")
        sc1, sc2 = st.columns([1.15, 1])
        with sc1:
            st.subheader("Pembersihan Korpus & Komposisi Sumber Label")
            df_clean_bar = pd.DataFrame([
                {"Proses": "Dataset Mentah", "Jumlah Ulasan": 31702, "Kategori": "Mentah"},
                {"Proses": "Ulasan Unik Bersih", "Jumlah Ulasan": 29382, "Kategori": "Bersih"},
                {"Proses": "Label Model (Silver)", "Jumlah Ulasan": 29087, "Kategori": "Model (99%)"},
                {"Proses": "Confidence Rendah (10%)", "Jumlah Ulasan": 2909, "Kategori": "Audit"},
                {"Proses": "Label Manual (Gold)", "Jumlah Ulasan": 295, "Kategori": "Manual (1%)"},
            ])
            fig_cl = px.bar(
                df_clean_bar,
                x="Proses",
                y="Jumlah Ulasan",
                text="Jumlah Ulasan",
                color="Kategori",
                color_discrete_sequence=["#64748B", "#8B5CF6", "#A78BFA", "#FBBF24", "#34D399"],
                height=340,
            )
            fig_cl.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_cl.update_layout(yaxis_range=[0, 36500], showlegend=False, margin=dict(l=10, r=10, t=12, b=10))
            st.plotly_chart(style_fig(fig_cl), width="stretch")

        with sc2:
            st.markdown(
                """
                <div class="info-panel">
                    <h4>Mekanisme Pelabelan Gabungan</h4>
                    <ul>
                        <li><strong>Netralitas Pelabel Acuan:</strong> Memakai <code>TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)</code> + <code>LogisticRegression(max_iter=2000, class_weight='balanced')</code> agar tidak bias terhadap model eksperimen utama (DT, RNN/LSTM, IndoBERT).</li>
                        <li><strong>Prioritas Label Manual:</strong> Ulasan yang cocok dengan data gold memakai label manual dengan <code>conf = 1.0</code> dan <code>sumber_label = 'manual'</code> (295 ulasan / 1,00%).</li>
                        <li><strong>Label Model (Silver):</strong> 29.087 ulasan (99,00%) diprediksi beserta skor probabilitas maksimum per aspek (<code>conf_&lt;aspek&gt;</code>).</li>
                        <li><strong>Pembersihan Duplikat:</strong> Eliminasi teks kosong &amp; duplikat menurunkan 31.702 → 29.382 ulasan bersih (−2.320 / −7,32%).</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.subheader("Ringkasan Perubahan Pipeline Data (Before vs. After)")
        st.caption("Klik salah satu baris untuk membaca perbandingan lengkap di bawah tabel.")
        ev_pipe = st.dataframe(
            PIPELINE_STAGES_SUMMARY,
            width="stretch",
            hide_index=True,
            row_height=68,
            on_select="rerun",
            selection_mode="single-row",
            key="tbl_pipeline_summary",
            column_config={
                "Proses": st.column_config.TextColumn("Proses", width="medium"),
                "Before": st.column_config.TextColumn("Before", width="large"),
                "After": st.column_config.TextColumn("After", width="large"),
            },
        )
        sel_p = ev_pipe.selection.rows if ev_pipe and ev_pipe.selection else []
        if sel_p:
            rp = PIPELINE_STAGES_SUMMARY.iloc[sel_p[0]]
            render_before_after_card(rp["Proses"], rp["Before"], rp["After"])

    # ---- TAB 3: SPLIT & AUGMENTASI ----
    with p_split:
        st.subheader("Distribusi 4 Kelas Sentimen pada 6 Berkas Split")
        df_split_m = SPLIT_CLASS_DIST.melt(
            id_vars="Berkas",
            value_vars=["positif", "negatif", "netral", "tidak terkategori"],
            var_name="Kelas",
            value_name="Jumlah Baris",
        )
        fig_sp = px.bar(
            df_split_m,
            x="Berkas",
            y="Jumlah Baris",
            color="Kelas",
            barmode="stack",
            color_discrete_map=SENTIMENT_COLORS,
            height=360,
        )
        fig_sp.update_layout(margin=dict(l=10, r=10, t=12, b=10), legend_title_text="")
        st.plotly_chart(style_fig(fig_sp), width="stretch")

        sp1, sp2 = st.columns([1.25, 1])
        with sp1:
            st.markdown("##### Rincian Jumlah Baris per Berkas (Format Long ×7 Aspek)")
            st.dataframe(SPLIT_CLASS_DIST, width="stretch", hide_index=True)
            st.caption(
                "Catatan: Pada pemodelan Deep Learning (RNN/LSTM) dan Transfer Learning (IndoBERT & LoRA), "
                "7 baris kosong (NaN) pada `test.csv` dibuang sehingga jumlah uji bersih menjadi **20.566 baris** "
                "(sedangkan Decision Tree mengevaluasi 20.573 baris)."
            )

        with sp2:
            st.markdown("##### Pemeriksaan Overlap Review + Aspek Train vs. Val/Test")
            st.dataframe(OVERLAP_TABLE, width="stretch", hide_index=True)
            st.caption(
                "Overlap sebesar 0,8–1,3% berasal dari ulasan sangat pendek yang menjadi identik "
                "setelah normalisasi huruf kecil & spasi; dicatat sebagai keterbatasan evaluasi ringan."
            )

        st.divider()
        ah_l, ah_r = st.columns([3, 1.1])
        with ah_l:
            st.subheader("Perbandingan Contoh Teks Sebelum & Sesudah Augmentasi")
        with ah_r:
            mode_aug_ex = st.radio(
                "Mode Tampilan Contoh Augmentasi",
                ["Kartu", "Tabel"],
                horizontal=True,
                label_visibility="collapsed",
                key="mode_aug_ex_view",
            )
        if mode_aug_ex == "Kartu":
            for _, row in AUGMENTASI_EXAMPLES.iterrows():
                render_before_after_card(
                    f"Ulasan ID #{int(row['id'])}",
                    row["Before (review_text ori)"],
                    row["After (review_text augmentasi)"],
                    badge_txt=row["Teknik / Label"],
                    before_lbl="Before (Original)",
                    after_lbl="After (Augmentasi)",
                )
        else:
            st.caption("Klik salah satu baris untuk membaca teks Before & After lengkap di bawah tabel.")
            ev_aug = st.dataframe(
                AUGMENTASI_EXAMPLES,
                width="stretch",
                hide_index=True,
                row_height=72,
                on_select="rerun",
                selection_mode="single-row",
                key="tbl_aug_ex",
                column_config={
                    "id": st.column_config.NumberColumn("ID", width="small"),
                    "Before (review_text ori)": st.column_config.TextColumn("Before (Original)", width="large"),
                    "After (review_text augmentasi)": st.column_config.TextColumn("After (Augmentasi)", width="large"),
                    "Teknik / Label": st.column_config.TextColumn("Teknik / Label", width="medium"),
                },
            )
            sel_a = ev_aug.selection.rows if ev_aug and ev_aug.selection else []
            if sel_a:
                ra = AUGMENTASI_EXAMPLES.iloc[sel_a[0]]
                render_before_after_card(
                    f"Ulasan ID #{int(ra['id'])}",
                    ra["Before (review_text ori)"],
                    ra["After (review_text augmentasi)"],
                    badge_txt=ra["Teknik / Label"],
                    before_lbl="Before (Original)",
                    after_lbl="After (Augmentasi)",
                )


# =============================================================================
# HALAMAN 4 — BENCHMARK & EVALUASI MODEL
# =============================================================================
elif halaman == "Benchmark & Evaluasi Model":
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Model Terbaik (Full)", "C_IndoBERT", "Macro-F1 0.8320 · Acc 92,78% · W-F1 0.9282")
    with k2:
        render_kpi("Terbaik Efisien (LoRA)", "C_IndoBERT_LoRA", "Macro-F1 0.7808 · 0,7084% param (3,56 MB)")
    with k3:
        render_kpi("Terbaik Deep Learning", "A_LSTM", "Macro-F1 0.7317 · Acc 87,45% · Val F1 0.7247")
    with k4:
        render_kpi("Terbaik Klasik (DT)", "DT + TF-IDF (a)", "Macro-F1 0.6728 · Acc 87,03% · W-F1 0.8674")

    st.markdown("")
    t_all, t_aug, t_dt, t_dl, t_tl_full, t_tl_lora = st.tabs([
        "Ringkasan & 28 Eksperimen",
        "Dampak Augmentasi",
        "Decision Tree",
        "RNN & LSTM",
        "IndoBERT Full",
        "IndoBERT + LoRA",
    ])

    # ---- TAB 1: RINGKASAN 5 PENDEKATAN & 28 EKSPERIMEN ----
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
        fig_cmp.update_layout(yaxis_range=[0, 1.07], margin=dict(l=10, r=10, t=42, b=10), legend_title_text="")
        st.plotly_chart(style_fig(fig_cmp), width="stretch")

        r_left, r_right = st.columns([1.45, 1])
        with r_left:
            st.subheader("Perbandingan Macro-F1 & Selisih Lintas Pendekatan")
            st.dataframe(COMPARISON_MATRIX_TABLE, width="stretch", hide_index=True)

        with r_right:
            st.subheader("Rata-Rata Performa Lintas 4 Kondisi")
            rata = (
                BENCHMARK_ALL.groupby("Model")[["Test Accuracy", "Macro-F1", "Weighted-F1"]]
                .mean()
                .sort_values("Macro-F1", ascending=False)
                .round(4)
                .reset_index()
            )
            st.dataframe(rata, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Rekapitulasi Lengkap 28 Eksperimen")
        f_col1, f_col2 = st.columns([1.5, 1.5])
        pilih_paradigma = f_col1.multiselect(
            "Filter Paradigma",
            ["Machine Learning (Klasik)", "Deep Learning", "Transfer Learning"],
            default=["Machine Learning (Klasik)", "Deep Learning", "Transfer Learning"],
        )
        pilih_kondisi_28 = f_col2.multiselect(
            "Filter Kondisi Dataset",
            ["Original", "Back Translation", "Semantic Insertion", "Random Deletion"],
            default=["Original", "Back Translation", "Semantic Insertion", "Random Deletion"],
        )
        df_28_view = REKAP_28_PERCOBAAN[
            REKAP_28_PERCOBAAN["Paradigma"].isin(pilih_paradigma)
            & REKAP_28_PERCOBAAN["Dataset"].isin(pilih_kondisi_28)
        ]
        st.caption(f"Menampilkan **{len(df_28_view)}** dari 28 eksperimen (12 Klasik + 8 Deep Learning + 8 Transfer Learning).")
        st.dataframe(df_28_view, width="stretch", hide_index=True)

        st.markdown(
            """
            <div class="info-panel">
                <h4>Kesimpulan Utama &amp; Keterbatasan Penelitian</h4>
                <ul>
                    <li><strong>Keunggulan IndoBERT Full:</strong> Meraih rata-rata Macro-F1 <code>0,8131</code> (Acc <code>0,9176</code>), mengungguli IndoBERT + LoRA (<code>+0,0610</code>), LSTM (<code>+0,0960</code>), Decision Tree terbaik (<code>+0,1445</code>), dan RNN (<code>+0,3152</code>).</li>
                    <li><strong>Model Terbaik Keseluruhan:</strong> <code>C_IndoBERT</code> (Full Fine-Tuning + Semantic Insertion) dengan Test Macro-F1 <strong>0,8320</strong>, Test Accuracy <strong>92,78%</strong>, dan Val Macro-F1 <strong>0,8186</strong>.</li>
                    <li><strong>Efisiensi PEFT (LoRA):</strong> Dengan hanya melatih <strong>0,7084% parameter</strong> (887.812 param, adaptor 3,56 MB, GPU peak ~1,6 GB), <code>C_IndoBERT_LoRA</code> mencapai Macro-F1 <strong>0,7808</strong> — jauh di atas LSTM dan Decision Tree.</li>
                    <li><strong>Keterbatasan:</strong> Eksperimen dijalankan dengan satu seed (<code>SEED = 42</code>) sehingga selisih tipis (&lt;0,01 Macro-F1) tidak dapat ditafsirkan sebagai perbedaan absolut, serta terdapat overlap ringan 168–259 pasangan ulasan–aspek (0,8–1,3%) antara train dan val/test.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---- TAB 2: DAMPAK AUGMENTASI ----
    with t_aug:
        a1, a2 = st.columns([1.05, 1.35])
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
            fig_aug_sz.update_layout(yaxis_range=[0, 390000], margin=dict(l=10, r=10, t=12, b=10))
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

        st.markdown(
            """
            <div class="info-panel">
                <h4>Temuan Dampak Augmentasi Lintas Paradigma</h4>
                <ul>
                    <li><strong>Semantic Insertion (Masked LM):</strong> Paling efektif pada Transformer — meningkatkan Macro-F1 sebesar <strong>+0,0186</strong> pada IndoBERT Full (<code>0,8320</code> vs <code>0,8134</code>) dan <strong>+0,0321</strong> pada IndoBERT + LoRA (<code>0,7808</code> vs <code>0,7487</code>).</li>
                    <li><strong>Random Deletion (p = 0,10):</strong> Memberikan kenaikan tipis pada IndoBERT Full (<code>+0,0038</code>), LoRA (<code>+0,0081</code>), dan RNN (<code>+0,0200</code>), namun sedikit turun pada LSTM (<code>−0,0085</code>) dan DT.</li>
                    <li><strong>Back Translation (ID → JP → ID):</strong> Konsisten menurunkan Macro-F1 pada LSTM (<code>−0,0405</code>), IndoBERT Full (<code>−0,0236</code>), dan LoRA (<code>−0,0266</code>) akibat pergeseran makna atau hilangnya frasa kunci ulasan saat penerjemahan dua tahap.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Rekapitulasi 4 Kondisi Dataset Latih")
        st.dataframe(AUGMENTASI_SUMMARY, width="stretch", hide_index=True)

    # ---- TAB 3: DECISION TREE ----
    with t_dt:
        dt1, dt2 = st.columns([1.15, 1])
        with dt1:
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

        with dt2:
            df_dt_cls_m = DT_PER_CLASS.melt(
                id_vars="Eksperimen",
                value_vars=["Positif", "Negatif", "Netral", "Tidak Terkategori"],
                var_name="Kelas",
                value_name="F1-Score",
            )
            fig_dt_cls = px.bar(
                df_dt_cls_m,
                x="Kelas",
                y="F1-Score",
                color="Eksperimen",
                barmode="group",
                height=380,
                title="F1-Score Per Kelas — 7 Eksperimen Kunci Decision Tree",
            )
            fig_dt_cls.update_layout(yaxis_range=[0, 1.05], margin=dict(l=10, r=10, t=42, b=10), legend_title_text="")
            st.plotly_chart(style_fig(fig_dt_cls), width="stretch")

        st.markdown(
            """
            <div class="info-panel">
                <h4>Ringkasan Evaluasi Decision Tree (Test Set: 20.573 Baris)</h4>
                <ul>
                    <li><strong>Macro-F1 Tertinggi:</strong> Eksperimen <code>a</code> (DT + TF-IDF + Ori; <code>max_depth=40, min_samples_leaf=1, class_weight=None</code>) mencapai <strong>Macro-F1 0,6728</strong> dan Accuracy 0,8703, unggul tipis atas <code>k</code> (BoW + Semantic Insertion, 0,6685) dan <code>i</code> (BoW + Ori, 0,6680).</li>
                    <li><strong>Akurasi Tertinggi:</strong> Eksperimen <code>d</code> (TF-IDF + Random Deletion, <code>depth=20</code>) mencapai Accuracy <strong>0,8745</strong> (Weighted-F1 0,8685), namun Macro-F1 turun ke 0,6559 karena recall kelas negatif (0,3443) dan netral (0,4279) lebih rendah.</li>
                    <li><strong>Kelemahan N-gram (n=2):</strong> Eksperimen <code>e–h</code> menghasilkan 208.577–265.350 fitur bigram yang sangat jarang (<em>sparse</em>), menurunkan Macro-F1 ke 0,5409–0,5529.</li>
                    <li><strong>Efek class_weight='balanced':</strong> Pada eksperimen <code>c</code>, recall negatif (0,6367) dan netral (0,6693) naik, tetapi precision turun sehingga akurasi turun menjadi 0,8386.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Rekap 12 Eksperimen Decision Tree (Kode a–l)")
        st.dataframe(DT_ALL_12, width="stretch", hide_index=True)

        with st.expander("Rincian F1-Score Per Kelas & Konfigurasi Grid Hyperparameter"):
            st.dataframe(DT_PER_CLASS, width="stretch", hide_index=True)
            st.caption(
                "Grid pencarian seragam (24 kombinasi/eksperimen): `max_depth ∈ [None, 10, 20, 40]`, "
                "`min_samples_leaf ∈ [1, 2, 5]`, `class_weight ∈ [None, 'balanced']`. Input menyisipkan token "
                "awalan `asp_<nama_aspek>` dan vectorizer hanya di-fit pada data latih (anti data leakage)."
            )

    # ---- TAB 4: RNN & LSTM ----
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
                title="Macro-F1 (Test): SimpleRNN vs. LSTM (20.566 Baris)",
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
            fig_dl_t.update_layout(yaxis_range=[0, 1260], margin=dict(l=10, r=10, t=42, b=10), legend_title_text="")
            st.plotly_chart(style_fig(fig_dl_t), width="stretch")

        p1, p2 = st.columns([1.15, 1])
        with p1:
            df_pr_dl = DL_ALL_8.melt(
                id_vars=["Kode", "Arsitektur"],
                value_vars=["Precision (macro)", "Recall (macro)"],
                var_name="Metrik",
                value_name="Skor",
            )
            fig_pr_dl = px.bar(
                df_pr_dl,
                x="Kode",
                y="Skor",
                color="Metrik",
                barmode="group",
                text="Skor",
                color_discrete_sequence=["#A78BFA", "#34D399"],
                height=340,
                title="Precision (macro) vs. Recall (macro): Mengapa Accuracy RNN Rendah?",
            )
            fig_pr_dl.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig_pr_dl.update_layout(yaxis_range=[0, 0.96], margin=dict(l=10, r=10, t=42, b=10), legend_title_text="")
            st.plotly_chart(style_fig(fig_pr_dl), width="stretch")

        with p2:
            st.subheader("Perbandingan LSTM vs. Decision Tree")
            st.dataframe(DL_VS_DT, width="stretch", hide_index=True)
            st.markdown(
                """
                <div class="info-panel">
                    <h4>Analisis Kunci Deep Learning</h4>
                    <ul>
                        <li><strong>LSTM vs. RNN:</strong> Rata-rata Macro-F1 LSTM (<code>0,7171</code>) jauh melampaui RNN (<code>0,4979</code>). Pada RNN, recall macro tinggi (<code>0,63–0,70</code>) tetapi precision rendah (<code>0,46–0,48</code>) karena over-prediksi kelas minoritas akibat bobot kelas seimbang.</li>
                        <li><strong>Model DL Terbaik:</strong> <code>A_LSTM</code> (Val Macro-F1 <code>0,7247</code>, Test Macro-F1 <strong>0,7317</strong>), sedangkan akurasi tertinggi pada <code>D_LSTM</code> (<code>0,8755</code>).</li>
                        <li><strong>Vs. Klasik:</strong> LSTM mengungguli DT terbaik pada seluruh kondisi (<code>+0,0245</code> s.d. <code>+0,0589</code>), sedangkan RNN berada di bawah DT.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.subheader("Rekap 8 Eksperimen RNN & LSTM + Dinamika Pelatihan")
        st.dataframe(DL_ALL_8, width="stretch", hide_index=True)

        with st.expander("Konfigurasi Arsitektur & Hyperparameter RNN / LSTM"):
            st.dataframe(DL_HYPERPARAMS, width="stretch", hide_index=True)

    # ---- TAB 5: INDOBERT FULL ----
    with t_tl_full:
        c1, c2 = st.columns([1.15, 1])
        with c1:
            st.subheader("F1-Score Per Kelas — 4 Eksperimen IndoBERT Full")
            df_ib_m = INDOBERT_PER_CLASS.melt(
                id_vars="Eksperimen",
                value_vars=["Positif", "Negatif", "Netral", "Tidak Terkategori"],
                var_name="Kelas",
                value_name="F1-Score",
            )
            fig_ib_cls = px.bar(
                df_ib_m,
                x="Kelas",
                y="F1-Score",
                color="Eksperimen",
                barmode="group",
                text="F1-Score",
                color_discrete_sequence=["#8B5CF6", "#F87171", "#34D399", "#60A5FA"],
                height=360,
            )
            fig_ib_cls.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fig_ib_cls.update_layout(yaxis_range=[0, 1.09], margin=dict(l=10, r=10, t=12, b=10), legend_title_text="")
            st.plotly_chart(style_fig(fig_ib_cls), width="stretch")

        with c2:
            st.subheader("Confusion Matrix — C_IndoBERT")
            cm_mode_full = st.radio(
                "Tampilan Matriks (IndoBERT Full)",
                ["Absolut (Jumlah Baris)", "Ternormalisasi (Recall per Kelas)"],
                horizontal=True,
                key="cm_full_mode",
            )
            fig_cm_full = build_confusion_matrix_fig(
                CM_C_INDOBERT,
                "C_IndoBERT — Test Set (20.566 Baris)",
                normalized=("Ternormalisasi" in cm_mode_full),
            )
            st.plotly_chart(fig_cm_full, width="stretch")

        h1, h2 = st.columns([1.25, 1])
        with h1:
            st.subheader("Dinamika Pelatihan IndoBERT Full (4 Epoch)")
            sel_hist = st.selectbox("Pilih Eksperimen IndoBERT Full", list(INDOBERT_HISTORY.keys()), index=2)
            h = INDOBERT_HISTORY[sel_hist]
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Scatter(x=h["epoch"], y=h["train_acc"], mode="lines+markers", name="Train Accuracy", line=dict(color="#60A5FA", width=2.2)))
            fig_hist.add_trace(go.Scatter(x=h["epoch"], y=h["val_acc"], mode="lines+markers", name="Val Accuracy", line=dict(color="#34D399", width=2.2)))
            fig_hist.add_trace(go.Scatter(x=h["epoch"], y=h["val_macro_f1"], mode="lines+markers", name="Val Macro-F1", line=dict(color="#A78BFA", width=2.5, dash="dash")))
            fig_hist.update_layout(
                xaxis=dict(title="Epoch", tickvals=[1, 2, 3, 4]),
                yaxis=dict(title="Skor", range=[0.6, 1.02]),
                height=340,
                margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(style_fig(fig_hist), width="stretch")

        with h2:
            st.markdown(
                """
                <div class="info-panel" style="margin-top: 2.35rem;">
                    <h4>Analisis Konvergensi &amp; Kelas Minoritas (C_IndoBERT)</h4>
                    <ul>
                        <li><strong>F1 Tertinggi di Semua 4 Kelas:</strong> Positif <code>0,8652</code>, Negatif <code>0,7403</code> (P=0,7384, R=0,7422), Netral <code>0,7634</code> (P=0,7683, R=0,7586), dan Tidak Terkategori <code>0,9589</code>.</li>
                        <li><strong>Konvergensi 4 Epoch:</strong> Seluruh eksperimen berjalan penuh 4 epoch tanpa early stopping dan mencapai puncak Val Macro-F1 di epoch ke-4 (<code>C_IndoBERT</code>: <code>0,7449 → 0,7742 → 0,8098 → 0,8186</code>).</li>
                        <li><strong>Fenomena Loss pada Fine-Tuning Transformer:</strong> Training loss turun konsisten (<code>0,6413 → 0,0705</code>) dengan Train Acc naik (<code>82,77% → 98,07%</code>). Validation loss meningkat (<code>0,5079 → 1,0214</code>) akibat probabilitas prediksi makin tajam (<em>overconfident</em>), namun performa klasifikasi aktual tetap meningkat (Val Acc <code>87,07% → 92,76%</code>).</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.subheader("Rekap Lengkap 4 Eksperimen IndoBERT Full")
        st.dataframe(INDOBERT_PER_CLASS, width="stretch", hide_index=True)

        with st.expander("Konfigurasi Hyperparameter IndoBERT Full Fine-Tuning"):
            st.dataframe(INDOBERT_HYPERPARAMS, width="stretch", hide_index=True)

    # ---- TAB 6: INDOBERT + LORA ----
    with t_tl_lora:
        l1, l2 = st.columns([1.15, 1])
        with l1:
            st.subheader("F1-Score Per Kelas — 4 Eksperimen IndoBERT + LoRA")
            df_lr_m = LORA_PER_CLASS.melt(
                id_vars="Eksperimen",
                value_vars=["Positif", "Negatif", "Netral", "Tidak Terkategori"],
                var_name="Kelas",
                value_name="F1-Score",
            )
            fig_lr_cls = px.bar(
                df_lr_m,
                x="Kelas",
                y="F1-Score",
                color="Eksperimen",
                barmode="group",
                text="F1-Score",
                color_discrete_sequence=["#C084FC", "#F87171", "#34D399", "#60A5FA"],
                height=360,
            )
            fig_lr_cls.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fig_lr_cls.update_layout(yaxis_range=[0, 1.09], margin=dict(l=10, r=10, t=12, b=10), legend_title_text="")
            st.plotly_chart(style_fig(fig_lr_cls), width="stretch")

        with l2:
            st.subheader("Confusion Matrix — C_IndoBERT_LoRA")
            cm_mode_lora = st.radio(
                "Tampilan Matriks (IndoBERT + LoRA)",
                ["Absolut (Jumlah Baris)", "Ternormalisasi (Recall per Kelas)"],
                horizontal=True,
                key="cm_lora_mode",
            )
            fig_cm_lora = build_confusion_matrix_fig(
                CM_C_LORA,
                "C_IndoBERT_LoRA — Test Set (20.566 Baris)",
                normalized=("Ternormalisasi" in cm_mode_lora),
            )
            st.plotly_chart(fig_cm_lora, width="stretch")

        e_left, e_right = st.columns([1.15, 1])
        with e_left:
            st.subheader("Efisiensi Waktu Latih: Full Fine-Tuning vs. LoRA (menit)")
            df_time_cmp = pd.DataFrame([
                {"Kondisi": "A (Original)",           "Metode": "IndoBERT Full",   "Waktu (menit)": 57.4},
                {"Kondisi": "B (Back Translation)",   "Metode": "IndoBERT Full",   "Waktu (menit)": 108.1},
                {"Kondisi": "C (Semantic Insertion)", "Metode": "IndoBERT Full",   "Waktu (menit)": 111.6},
                {"Kondisi": "D (Random Deletion)",    "Metode": "IndoBERT Full",   "Waktu (menit)": 61.1},
                {"Kondisi": "A (Original)",           "Metode": "IndoBERT + LoRA", "Waktu (menit)": 38.4},
                {"Kondisi": "B (Back Translation)",   "Metode": "IndoBERT + LoRA", "Waktu (menit)": 67.4},
                {"Kondisi": "C (Semantic Insertion)", "Metode": "IndoBERT + LoRA", "Waktu (menit)": 75.0},
                {"Kondisi": "D (Random Deletion)",    "Metode": "IndoBERT + LoRA", "Waktu (menit)": 67.9},
            ])
            fig_time = px.bar(
                df_time_cmp,
                x="Kondisi",
                y="Waktu (menit)",
                color="Metode",
                barmode="group",
                text="Waktu (menit)",
                color_discrete_map={"IndoBERT Full": "#8B5CF6", "IndoBERT + LoRA": "#34D399"},
                height=340,
            )
            fig_time.update_traces(texttemplate="%{text:.1f}m", textposition="outside")
            fig_time.update_layout(yaxis_range=[0, 128], margin=dict(l=10, r=10, t=12, b=10), legend_title_text="")
            st.plotly_chart(style_fig(fig_time), width="stretch")

        with e_right:
            st.markdown(
                """
                <div class="info-panel" style="margin-top: 2.35rem;">
                    <h4>Trade-Off Efisiensi vs. Performa (PEFT LoRA)</h4>
                    <ul>
                        <li><strong>Hanya 0,7084% Parameter Dilatih:</strong> <code>887.812</code> dari <code>125.332.232</code> parameter, ukuran bobot adaptor hanya <strong>3,56 MB</strong> per eksperimen (~140× lebih kecil dari full model ~498 MB).</li>
                        <li><strong>Efisiensi Memori &amp; Waktu:</strong> Puncak memori GPU ditekan ke <strong>1.543,2–1.603,5 MB (~1,6 GB)</strong> dengan waktu latih <strong>38–75 menit</strong> (vs. 57–112 menit pada full fine-tuning).</li>
                        <li><strong>Performa Kelas Minoritas C_IndoBERT_LoRA:</strong> Recall sangat tinggi di seluruh kelas (<code>81,31%–91,01%</code>: positif 87,85%, negatif 81,31%, netral 82,13%, tidak terkategori 91,01%), dengan precision minoritas 0,5595 (negatif) dan 0,5968 (netral).</li>
                        <li><strong>Posisi Kompetitif:</strong> Rata-rata Macro-F1 LoRA (<code>0,7521</code>) mengungguli LSTM (<code>+0,0350</code>), Decision Tree (<code>+0,0835</code>), dan RNN (<code>+0,2542</code>), terpaut <code>−0,0610</code> di bawah Full Fine-Tuning.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.subheader("Perbandingan Ringkas: IndoBERT Full vs. IndoBERT + LoRA")
        eff_df = pd.DataFrame([
            {"Metode": "IndoBERT Full", "Parameter Dilatih": "124.444.420 (100%)", "Ukuran Bobot": "~498 MB / model", "GPU Peak / Waktu Latih": "57–112 menit", "Rata-rata Macro-F1": 0.8131, "Terbaik (Macro-F1)": "0.8320 (C_IndoBERT)"},
            {"Metode": "IndoBERT + LoRA", "Parameter Dilatih": "887.812 / 125.332.232 (0,7084%)", "Ukuran Bobot": "3,56 MB / adaptor", "GPU Peak / Waktu Latih": "1.543–1.604 MB (~1,6 GB) · 38–75 menit", "Rata-rata Macro-F1": 0.7521, "Terbaik (Macro-F1)": "0.7808 (C_IndoBERT_LoRA)"},
        ])
        st.dataframe(eff_df, width="stretch", hide_index=True)

        st.subheader("Rekap Lengkap 4 Eksperimen IndoBERT + LoRA")
        st.dataframe(LORA_PER_CLASS, width="stretch", hide_index=True)

        with st.expander("Konfigurasi Adaptor LoRA & Hyperparameter"):
            st.dataframe(LORA_HYPERPARAMS, width="stretch", hide_index=True)
