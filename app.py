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
# DATA BENCHMARK RESMI (TAHAP 3, 4, DAN 5)
# -----------------------------------------------------------------------------
BENCHMARK_ALL = pd.DataFrame([
    {"Kondisi": "A (Original)", "Model": "Decision Tree", "Varian": "TF-IDF (a)", "Test Accuracy": 0.8703, "Macro-F1": 0.6728, "Weighted-F1": 0.8674},
    {"Kondisi": "A (Original)", "Model": "RNN",           "Varian": "SimpleRNN",  "Test Accuracy": 0.6706, "Macro-F1": 0.4886, "Weighted-F1": 0.7173},
    {"Kondisi": "A (Original)", "Model": "LSTM",          "Varian": "LSTM-64",    "Test Accuracy": 0.8745, "Macro-F1": 0.7317, "Weighted-F1": 0.8797},
    {"Kondisi": "A (Original)", "Model": "IndoBERT",      "Varian": "indobert-base-p1", "Test Accuracy": 0.9182, "Macro-F1": 0.8134, "Weighted-F1": 0.9206},

    {"Kondisi": "B (Back Translation)", "Model": "Decision Tree", "Varian": "BoW (j)", "Test Accuracy": 0.8670, "Macro-F1": 0.6667, "Weighted-F1": 0.8645},
    {"Kondisi": "B (Back Translation)", "Model": "RNN",           "Varian": "SimpleRNN", "Test Accuracy": 0.6594, "Macro-F1": 0.4901, "Weighted-F1": 0.7045},
    {"Kondisi": "B (Back Translation)", "Model": "LSTM",          "Varian": "LSTM-64", "Test Accuracy": 0.8471, "Macro-F1": 0.6912, "Weighted-F1": 0.8572},
    {"Kondisi": "B (Back Translation)", "Model": "IndoBERT",      "Varian": "indobert-base-p1", "Test Accuracy": 0.9046, "Macro-F1": 0.7898, "Weighted-F1": 0.9079},

    {"Kondisi": "C (Semantic Insertion)", "Model": "Decision Tree", "Varian": "BoW (k)", "Test Accuracy": 0.8670, "Macro-F1": 0.6685, "Weighted-F1": 0.8651},
    {"Kondisi": "C (Semantic Insertion)", "Model": "RNN",           "Varian": "SimpleRNN", "Test Accuracy": 0.7015, "Macro-F1": 0.5044, "Weighted-F1": 0.7376},
    {"Kondisi": "C (Semantic Insertion)", "Model": "LSTM",          "Varian": "LSTM-64", "Test Accuracy": 0.8728, "Macro-F1": 0.7223, "Weighted-F1": 0.8784},
    {"Kondisi": "C (Semantic Insertion)", "Model": "IndoBERT",      "Varian": "indobert-base-p1", "Test Accuracy": 0.9278, "Macro-F1": 0.8320, "Weighted-F1": 0.9282},

    {"Kondisi": "D (Random Deletion)", "Model": "Decision Tree", "Varian": "BoW (l)", "Test Accuracy": 0.8676, "Macro-F1": 0.6665, "Weighted-F1": 0.8648},
    {"Kondisi": "D (Random Deletion)", "Model": "RNN",           "Varian": "SimpleRNN", "Test Accuracy": 0.7179, "Macro-F1": 0.5086, "Weighted-F1": 0.7425},
    {"Kondisi": "D (Random Deletion)", "Model": "LSTM",          "Varian": "LSTM-64", "Test Accuracy": 0.8755, "Macro-F1": 0.7232, "Weighted-F1": 0.8820},
    {"Kondisi": "D (Random Deletion)", "Model": "IndoBERT",      "Varian": "indobert-base-p1", "Test Accuracy": 0.9196, "Macro-F1": 0.8172, "Weighted-F1": 0.9210},
])

INDOBERT_PER_CLASS = pd.DataFrame([
    {"Eksperimen": "A_IndoBERT (Original)",           "Positif": 0.8594, "Negatif": 0.7195, "Netral": 0.7217, "Tidak Terkategori": 0.9527, "Test Acc": 0.9182, "Macro-F1": 0.8134, "Val Macro-F1": 0.8091, "Waktu (menit)": 57.4},
    {"Eksperimen": "B_IndoBERT (Back Translation)",   "Positif": 0.8341, "Negatif": 0.6891, "Netral": 0.6911, "Tidak Terkategori": 0.9448, "Test Acc": 0.9046, "Macro-F1": 0.7898, "Val Macro-F1": 0.7854, "Waktu (menit)": 108.1},
    {"Eksperimen": "C_IndoBERT (Semantic Insertion)", "Positif": 0.8652, "Negatif": 0.7403, "Netral": 0.7634, "Tidak Terkategori": 0.9589, "Test Acc": 0.9278, "Macro-F1": 0.8320, "Val Macro-F1": 0.8186, "Waktu (menit)": 111.6},
    {"Eksperimen": "D_IndoBERT (Random Deletion)",    "Positif": 0.8544, "Negatif": 0.7285, "Netral": 0.7320, "Tidak Terkategori": 0.9539, "Test Acc": 0.9196, "Macro-F1": 0.8172, "Val Macro-F1": 0.8102, "Waktu (menit)": 61.1},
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
        <h1>ABSA Ulasan Kafe — Malang & Jawa Timur</h1>
        <p>Analisis Sentimen Berbasis 7 Aspek · Decision Tree, RNN, LSTM, dan IndoBERT</p>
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
# HALAMAN 3 — BENCHMARK & EVALUASI MODEL
# =============================================================================
elif halaman == "Benchmark & Evaluasi Model":
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Model Terbaik", "C_IndoBERT", "IndoBERT + Semantic Insertion")
    with k2:
        render_kpi("Test Macro-F1", "0.8320", "+0.1003 di atas LSTM terbaik")
    with k3:
        render_kpi("Test Accuracy", "92.78%", "Weighted-F1: 0.9282")
    with k4:
        render_kpi("Val Macro-F1", "0.8186", "Dasar pemilihan model")

    st.markdown("")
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
            "IndoBERT": "#A78BFA",
        },
        height=410,
        title=f"Perbandingan {metrik_pilihan} (Test Set)",
    )
    fig_cmp.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig_cmp.update_layout(yaxis_range=[0, 1.05], margin=dict(l=10, r=10, t=42, b=10), legend_title_text="")
    st.plotly_chart(style_fig(fig_cmp), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("F1-Score Per Kelas (IndoBERT)")
        df_cls_m = INDOBERT_PER_CLASS.melt(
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
            height=360,
        )
        fig_cls.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_cls.update_layout(yaxis_range=[0, 1.08], margin=dict(l=10, r=10, t=12, b=10), legend_title_text="")
        st.plotly_chart(style_fig(fig_cls), width="stretch")

    with c2:
        st.subheader("Dinamika Pelatihan IndoBERT")
        sel_hist = st.selectbox("Eksperimen", list(INDOBERT_HISTORY.keys()), index=2)
        h = INDOBERT_HISTORY[sel_hist]
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Scatter(x=h["epoch"], y=h["train_acc"], mode="lines+markers", name="Train Accuracy", line=dict(color="#60A5FA", width=2)))
        fig_hist.add_trace(go.Scatter(x=h["epoch"], y=h["val_acc"], mode="lines+markers", name="Val Accuracy", line=dict(color="#34D399", width=2)))
        fig_hist.add_trace(go.Scatter(x=h["epoch"], y=h["val_macro_f1"], mode="lines+markers", name="Val Macro-F1", line=dict(color="#A78BFA", width=2.5, dash="dash")))
        fig_hist.update_layout(
            xaxis=dict(title="Epoch", tickvals=[1, 2, 3, 4]),
            yaxis=dict(title="Skor", range=[0.6, 1.02]),
            height=305,
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(style_fig(fig_hist), width="stretch")

    st.divider()
    st.subheader("Rekap 4 Eksperimen IndoBERT")
    st.dataframe(INDOBERT_PER_CLASS, width="stretch", hide_index=True)

    st.subheader("Rata-Rata Lintas 4 Kondisi Dataset")
    rata = (
        BENCHMARK_ALL.groupby("Model")[["Test Accuracy", "Macro-F1", "Weighted-F1"]]
        .mean()
        .sort_values("Macro-F1", ascending=False)
        .round(4)
        .reset_index()
    )
    st.dataframe(rata, width="stretch", hide_index=True)
