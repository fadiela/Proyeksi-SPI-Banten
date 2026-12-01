# Dashboard satu halaman: proyeksi SPI Banten 2026-2100 (hasil downscaling ke grid CHIRPS 0,05 derajat).
# Membaca hanya folder results/ (tidak ada pelatihan model saat aplikasi berjalan).
# Metode: downscaling statistik tanpa perfect prognosis (GLM, RF, XGBoost, NN, dan ensemble rata-ratanya), CMCC-ESM2 SSP370 -> CHIRPS 0,05 derajat. Kontrak data: lihat Tahap 14.
# Tampilan utama = NILAI SPI (peta per sel, garis waktu, per kab/kota). Frekuensi bulan kering (SPI <= -1) jadi ringkasan pendukung.
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="Proyeksi SPI Banten", page_icon="🌧️", layout="wide", initial_sidebar_state="collapsed")

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" if (ROOT / "results").exists() else Path.cwd() / "results"
REF, UJI = (1981, 2014), (2015, 2025)
JEND = {"2026-2050": (2026, 2050), "2051-2075": (2051, 2075), "2076-2100": (2076, 2100)}
RENT = {"1981-2014": REF, "2015-2025": UJI, **JEND}          # urutan kolom tabel bulan kering
SKALA = {1: "cepat", 3: "musiman", 6: "menengah", 9: "agak panjang", 12: "panjang"}
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
# token warna: data (model, GCM, CHIRPS) dan status; semua teks gelap di atas latar terang (kontras >= 4,5:1)
COL = {"chirps": "#1E3A5F", "model": "#0F766E", "gcm": "#D9480F", "ok": "#15803D", "warn": "#B45309", "bad": "#B91C1C", "info": "#64748B", "abu": "#CBD5E1", "ink": "#12263F"}
# skala SPI: kering = oranye-merah, basah = biru, tengah hampir putih (kontras lebih jelas daripada kuning)
SPI_SCALE = [[0, "#7F1D1D"], [0.15, "#C2410C"], [0.35, "#FDBA74"], [0.5, "#F8FAFC"], [0.65, "#93C5FD"], [0.85, "#2563EB"], [1, "#1E3A8A"]]
NORMAL_KERING = 15.87      # P(Z <= -1) x 100: porsi bulan kering bila iklim tidak berubah
FONT = "Fira Sans, Segoe UI, sans-serif"
CFG = {"displayModeBar": False, "responsive": True}
VER = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Sans:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stApp button, .stApp input, .stApp p {font-family: 'Fira Sans', 'Segoe UI', sans-serif;}
.stApp {background: #F3F6FA;}
.block-container {padding: 0.5rem 1.2rem 0.2rem 1.2rem; max-width: 100%;}
header[data-testid="stHeader"] {height: 0; visibility: hidden;}
footer {visibility: hidden;}
div[data-testid="stVerticalBlock"] {gap: 0.5rem;}
div[data-testid="stMarkdownContainer"] {margin-bottom: 0 !important;}
div[data-testid="stVerticalBlockBorderWrapper"] {padding: 0.5rem 0.75rem 0.2rem 0.75rem; border-radius: 14px; background: #fff; border: 1px solid #DCE4EE; box-shadow: 0 1px 3px rgba(18,38,63,.06);}
[data-testid="stWidgetLabel"] p {font-size: 10.5px; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: .05em; margin: 0;}
[data-testid="stWidgetLabel"] {min-height: 0; margin-bottom: 2px;}
div[data-baseweb="select"] > div {min-height: 34px; border-radius: 10px; cursor: pointer; font-size: 13.5px;}
/* header: judul di tengah, garis oranye di bawah */
.hdr {text-align: center; border-bottom: 3px solid #F26B1D; padding: 0 0 6px 0; margin-bottom: 2px;}
.judul {font-size: 22px; font-weight: 800; line-height: 1.2; color: #12263F;}
.sub {font-size: 12px; color: #475569;}
/* bar kontrol navy */
.st-key-kontrol {background: #0B2447; border-radius: 14px; padding: 8px 14px 10px 14px; box-shadow: 0 2px 6px rgba(11,36,71,.25);}
.st-key-kontrol [data-testid="stWidgetLabel"] p {color: #B6C6E0;}
.st-key-kontrol div[data-baseweb="select"] > div {background: #13315C; border: 1px solid #2A5A9E; color: #fff;}
.st-key-kontrol div[data-baseweb="select"] div, .st-key-kontrol div[data-baseweb="select"] span {color: #fff;}
.st-key-kontrol div[data-baseweb="select"] svg {fill: #fff;}
.banner {background: #fff; border: 1px solid #DCE4EE; border-left: 5px solid #0F766E; border-radius: 12px; padding: 6px 12px; font-size: 13.2px; line-height: 1.35; color: #12263F;}
/* kartu KPI: aksen warna di sisi atas, latar tipis */
.kpi {border: 1px solid #DCE4EE; border-radius: 12px; padding: 6px 12px; height: 72px; box-shadow: 0 1px 3px rgba(18,38,63,.06); transition: box-shadow .2s;}
.kpi:hover {box-shadow: 0 3px 10px rgba(18,38,63,.12);}
.kpi .l {font-size: 11px; color: #475569; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.kpi .v {font-size: 22px; font-weight: 800; line-height: 1.2; color: #12263F; white-space: nowrap;}
.kpi .s {font-size: 11px; color: #475569; line-height: 1.15; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
/* judul panel: diberi jarak dari border */
.ph {display: flex; justify-content: space-between; align-items: center; gap: 8px; margin: 8px 0 4px 0;}
.tt {font-size: 14px; font-weight: 700; color: #12263F; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.chip {font-size: 10.5px; font-weight: 600; color: #334155; background: #EEF2F7; border-radius: 999px; padding: 2px 9px; white-space: nowrap; flex-shrink: 0;}
.meter {display: flex; gap: 4px; margin: 2px 0 6px 0;} .meter span {flex: 1; height: 7px; border-radius: 4px;}
.dt {border-left: 4px solid #64748B; background: #F8FAFC; border-radius: 8px; padding: 6px 10px; margin-top: 4px; line-height: 1.3;}
.dt b {display: block; font-size: 13.5px; color: #12263F;} .dt span {font-size: 12px; color: #475569;}
/* bar info bawah */
.info {display: flex; align-items: center; gap: 12px; background: #fff; border: 1px solid #DCE4EE; border-radius: 12px; padding: 6px 12px; font-size: 11.5px; color: #475569; line-height: 1.3;}
.info .pill {background: #0B2447; color: #fff; border-radius: 999px; padding: 3px 12px; font-weight: 600; white-space: nowrap;}
/* pilihan chip: yang aktif navy */
div[data-testid="stButtonGroup"] button {cursor: pointer; transition: background .15s, border-color .15s; font-size: 12.5px;}
div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-pillsActive"] {background: #0B2447 !important; border-color: #0B2447 !important;}
div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-pillsActive"] p {color: #fff !important;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data
def _csv(path, **kw):
    try:
        return pd.read_csv(path, **kw)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def muat():
    d = np.load(R / "data.npz", allow_pickle=False)
    D = {k: d[k] for k in d.files}
    S = json.loads((R / "summary.json").read_text(encoding="utf-8"))
    try:
        gj = json.loads((R / "batas.geojson").read_text(encoding="utf-8"))
    except Exception:
        gj = None
    return D, S, gj, _csv(R / "t12" / "perubahan_kekeringan.csv"), _csv(R / "t08" / "metrik_ensemble.csv", index_col=0)


if not (R / "data.npz").exists() or not (R / "summary.json").exists():
    st.error("Folder results/ belum lengkap (data.npz atau summary.json tidak ditemukan). Jalankan Tahap 14, lalu kirim results/ ke repo.")
    st.stop()

D, SUM, GJ, TAB_CHG, EV = muat()
OPSI = {m: s for m, s in (("Ensemble", "ensemble"), ("RF", "rf")) if f"pr_{s}" in D}      # model downscaling yang tersedia di data.npz
if not OPSI:
    st.error("data.npz tidak memuat deret hasil downscaling (pr_ensemble atau pr_rf). Jalankan ulang Tahap 14.")
    st.stop()
KAB, LAT, LON, N = D["kabkota"].astype(str), D["lat"], D["lon"], len(D["lat"])
YR_C = 1981 + np.arange(D["pr_chirps"].shape[0]) // 12


def p(x, d=1, plus=False):
    """Format angka gaya Indonesia (koma desimal)."""
    s = f"{x:+,.{d}f}" if plus else f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def kat(v):
    """Bahasa awam untuk SPI rata-rata periode (dibaca relatif terhadap 1981-2014, yang nilainya sekitar 0)."""
    if not np.isfinite(v):
        return "tidak ada data"
    for batas, nama in ((-2, "kering ekstrem"), (-1.5, "sangat kering"), (-1, "kering"), (-0.5, "agak kering"), (-0.15, "sedikit lebih kering")):
        if v <= batas:
            return nama
    if v < 0.15:
        return "mendekati normal"
    return "sedikit lebih basah" if v < 0.5 else "agak basah" if v < 1 else "basah"


def tahunan(P, cells):
    return P[:, cells].astype("float64").mean(1).reshape(-1, 12).sum(1)


def tahunan_gcm(cells):
    return D["pr_gcm"][:, D["grid_gcm"][cells]].astype("float64").mean(1).reshape(-1, 12).sum(1)


@st.cache_data(show_spinner=False)
def kering_sel(seri, k):
    """% bulan kering (SPI <= -1) per sel untuk tiap rentang di RENT -> (N, 5); NaN bila rentang tidak tercakup penuh oleh deret."""
    X, yrs = D[f"spi{k}_{seri}"], (YR_C if seri == "chirps" else YR_M)
    out = np.full((X.shape[1], len(RENT)), np.nan)
    for j, (a, b) in enumerate(RENT.values()):
        m = (yrs >= a) & (yrs <= b)
        if m.any() and yrs[m].max() == b:
            x = X[m].astype("float32"); v = np.isfinite(x); n = v.sum(0)
            out[:, j] = np.where(n > 0, 100.0 * ((x <= -1.0) & v).sum(0) / np.maximum(n, 1), np.nan)
    return out


@st.cache_data(show_spinner=False)
def spi_rata(seri, k, a, b):
    """SPI rata-rata per sel pada tahun a..b -> (N,); NaN bila tidak ada data."""
    X, yrs = D[f"spi{k}_{seri}"], (YR_C if seri == "chirps" else YR_M)
    m = (yrs >= a) & (yrs <= b)
    if not m.any():
        return np.full(X.shape[1], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(X[m].astype("float32"), axis=0)


def spi_tahunan(seri, yrs, cells):
    """SPI rata-rata wilayah per tahun (antar sel terpilih dan antar bulan). None bila deret tidak ada atau bukan grid 396 sel."""
    kunci = f"spi{K}_{seri}"
    if kunci not in D or D[kunci].shape[1] != N:
        return None
    x = pd.DataFrame(D[kunci][:, cells].astype("float32")).mean(axis=1)       # NaN awal (k-1 bulan) diabaikan
    return x.groupby(np.asarray(yrs)[: len(x)]).mean()


def garis_batas(gj):
    xs, ys = [], []
    if gj is None:
        return xs, ys

    def cincin(c):
        a = np.asarray(c, dtype=float)
        xs.extend(a[:, 0].tolist() + [None]); ys.extend(a[:, 1].tolist() + [None])

    def geom(g):
        if g["type"] == "Polygon":
            for c in g["coordinates"]: cincin(c)
        elif g["type"] == "MultiPolygon":
            for poly in g["coordinates"]:
                for c in poly: cincin(c)
        elif g["type"] == "GeometryCollection":
            for x in g["geometries"]: geom(x)

    if gj["type"] == "FeatureCollection":
        for f in gj["features"]: geom(f["geometry"])
    elif gj["type"] == "Feature":
        geom(gj["geometry"])
    else:
        geom(gj)
    return xs, ys


def kisi(z, cells=None):
    """Nilai per sel -> matriks (lat x lon) untuk heatmap; sel di luar `cells` jadi NaN."""
    la0, lo0 = LAT.min(), LON.min()
    i, j = np.rint((LAT - la0) / 0.05).astype(int), np.rint((LON - lo0) / 0.05).astype(int)
    Z = np.full((i.max() + 1, j.max() + 1), np.nan)
    ok = np.ones(N, bool) if cells is None else np.isin(np.arange(N), cells)
    Z[i[ok], j[ok]] = np.asarray(z)[ok]
    return Z, la0 + 0.05 * np.arange(Z.shape[0]), lo0 + 0.05 * np.arange(Z.shape[1]), (i, j)


def tampil(fig, key):
    if VER >= (1, 50):
        st.plotly_chart(fig, key=key, config=CFG, width="stretch")
    else:
        st.plotly_chart(fig, key=key, config=CFG, use_container_width=True)


def rapikan(fig, h, legenda=True, top=None):
    t = top if top is not None else (30 if legenda else 8)
    fig.update_layout(height=h, margin=dict(l=44, r=10, t=t, b=34), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT, size=11, color="#334155"),
                      showlegend=legenda, legend=dict(orientation="h", y=1.0, x=0, yanchor="bottom", font=dict(size=11)), hoverlabel=dict(font_size=12, font_family=FONT))
    fig.update_xaxes(gridcolor="#EEF2F7", zeroline=False)
    fig.update_yaxes(gridcolor="#EEF2F7", zeroline=False)
    return fig


def judul(t, chip=""):
    c = f'<span class="chip">{chip}</span>' if chip else ""
    st.markdown(f'<div class="ph"><div class="tt">{t}</div>{c}</div>', unsafe_allow_html=True)


def pilih(opsi, key, default):
    """Pilihan tunggal berbentuk chip; radio horizontal bila Streamlit lama."""
    if hasattr(st, "pills"):
        return st.pills("pilih", opsi, selection_mode="single", default=default, key=key, label_visibility="collapsed") or default
    return st.radio("pilih", opsi, index=opsi.index(default), horizontal=True, key=key, label_visibility="collapsed")


def galat(nama, e):
    st.error(f"Panel {nama} gagal dimuat: {e}")


# ---------------------------------------------------------------- header dan kontrol
st.markdown(f'<div class="hdr"><div class="judul">Dashboard Proyeksi SPI Banten 2026–2100</div><div class="sub">Downscaling statistik CMCC-ESM2 SSP370 → CHIRPS 0,05° · SPI-1 sampai SPI-12 · {int(SUM.get("n_sel", N))} sel</div></div>', unsafe_allow_html=True)
with st.container(key="kontrol"):
    cm, c1, c2, c3 = st.columns([1.2, 1.2, 2.2, 1.5], gap="small")
    with cm:
        MODEL = st.selectbox("Model", list(OPSI), index=0)
    with c1:
        K = st.selectbox("Skala SPI", list(SKALA), index=1, format_func=lambda k: f"SPI-{k} ({SKALA[k]})")
    with c2:
        WIL = st.selectbox("Wilayah", ["Seluruh Banten"] + sorted(set(KAB)),
                           format_func=lambda x: x if x == "Seluruh Banten" else f"{x} ({int((KAB == x).sum())} sel)")
    with c3:
        WIN = st.selectbox("Periode proyeksi", list(JEND), index=2, format_func=lambda w: w.replace("-", "–"))
SER = OPSI[MODEL]                                                          # nama deret di data.npz: "ensemble" atau "rf"
YR_M = 1981 + np.arange(D[f"pr_{SER}"].shape[0]) // 12
SPI_VALID = bool(SUM.get("spi_valid_ensemble" if SER == "ensemble" else "spi_valid", False))

CELLS = np.arange(N) if WIL == "Seluruh Banten" else np.where(KAB == WIL)[0]
NAMA_WIL = "Banten" if WIL == "Seluruh Banten" else WIL
W = WIN.replace("-", "–")
A_W, B_W = JEND[WIN]
J_W = 2 + list(JEND).index(WIN)                                            # kolom periode terpilih di tabel bulan kering

# ---------------------------------------------------------------- angka utama
yil = np.arange(1981, 2101)
a_c, a_m, a_g = tahunan(D["pr_chirps"], CELLS), tahunan(D[f"pr_{SER}"], CELLS), tahunan_gcm(CELLS)
ref_i, win_i = (yil >= REF[0]) & (yil <= REF[1]), (yil >= A_W) & (yil <= B_W)
d_m, d_g = 100 * (a_m[win_i].mean() / a_m[ref_i].mean() - 1), 100 * (a_g[win_i].mean() / a_g[ref_i].mean() - 1)
KM, KC = kering_sel(SER, K), kering_sel("chirps", K)
f0, f1 = float(np.nanmean(KM[CELLS, 0])), float(np.nanmean(KM[CELLS, J_W])); df_ = f1 - f0
S_CELL = spi_rata(SER, K, A_W, B_W)                                        # SPI rata-rata periode proyeksi per sel
s1 = float(np.nanmean(S_CELL[CELLS]))
teruskan = (abs(d_m) >= 0.8 * abs(d_g) and d_m * d_g > 0) if abs(d_g) >= 1 else None     # sinyal GCM sampai ke hasil downscaling

# validasi uji 2015-2025 (deterministik): KS D model, GCM mentah, dan klimatologi sel x bulan
NAMA_EV = {"ensemble": "Ensemble rata-rata", "rf": "RF (penuh)"}[SER]
ks_m = ks_g = ks_1 = None
if EV is not None and {NAMA_EV, "R0 GCM mentah", "R1 klimatologi"} <= set(EV.index):
    ks_m, ks_g, ks_1 = (float(EV.loc[n, "KS_D"]) for n in (NAMA_EV, "R0 GCM mentah", "R1 klimatologi"))

kata = "lebih kering" if d_g < 0 else "lebih basah"
kalimat_m = "meneruskan sinyal itu" if teruskan else "memberi sinyal yang lebih kecil atau berbeda" if teruskan is False else "memberi perubahan kecil"
banner = (f"<b>Intinya:</b> SPI-{K} rata-rata {NAMA_WIL} pada {W} = <b>{p(s1, 2, True)}</b> ({kat(s1)} dibanding 1981–2014). Bulan kering (SPI ≤ −1) <b>{'naik' if df_ > 0 else 'turun'}</b> "
          f"dari {p(f0, 0)}% ke {p(f1, 0)}% ({p(df_, 0, True)} pp). GCM mentah memproyeksikan hujan <b>{kata}</b> ({p(d_g, 1, True)}%); {MODEL} {kalimat_m} ({p(d_m, 1, True)}%)."
          + ("" if SPI_VALID else " SPI belum lolos uji distribusi: baca sebagai indikasi."))
st.markdown(f'<div class="banner">{banner}</div>', unsafe_allow_html=True)


def _tint(hexc, a=0.07):
    h = hexc.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a})"


def kpi(col, label, nilai, sub, warna):
    col.markdown(f'<div class="kpi" style="border-top:4px solid {warna};background:{_tint(warna)}"><div class="l">{label}</div><div class="v">{nilai}</div><div class="s">{sub}</div></div>', unsafe_allow_html=True)


k1, k2, k3, k4 = st.columns(4, gap="small")
kpi(k1, f"SPI-{K} rata-rata {W}", f"{p(s1, 2, True)}", f"{kat(s1)} · acuan 1981–2014 = 0 · {MODEL}", COL["bad"] if s1 <= -0.15 else COL["info"] if s1 < 0.15 else COL["chirps"])
kpi(k2, f"Bulan kering (SPI-{K} ≤ −1)", f"{p(f1, 0)}%", f"dari {p(f0, 0)}% pada 1981–2014 ({p(df_, 0, True)} pp) · normal {p(NORMAL_KERING, 1)}%", COL["bad"] if df_ > 0 else COL["ok"])
kpi(k3, f"Perubahan hujan {W}", f"{MODEL} {p(d_m, 1, True)}% · GCM {p(d_g, 1, True)}%", f"vs 1981–2014 · CHIRPS {p(a_c.mean(), 0)} mm/th", COL["ok"] if teruskan else COL["warn"])
if ks_m is not None:
    kpi(k4, "Kecocokan sebaran (uji 2015–2025)", f"KS D {p(ks_m, 2)}", f"GCM mentah {p(ks_g, 2)} · klimatologi {p(ks_1, 2)} · 0 = sama", COL["ok"] if ks_m < ks_1 else COL["warn"])
else:
    kpi(k4, "Kecocokan sebaran", "—", "tabel validasi belum diekspor", COL["info"])

# ---------------------------------------------------------------- tata letak: peta besar di kiri; grafik di tengah dan kanan
HB, HMAP, HKY = 246, 316, 176      # tinggi kotak (px): kolom kiri 316 + 8 + 176 = kolom lain 246 + 8 + 246
CB, CMAP = 196, 232                # tinggi grafik di dalam kotak


def kotak(h):
    return st.container(border=True, height=h)


colA, colB, colC = st.columns([1.45, 1.2, 1.0], gap="small")

# ---- kolom kiri: peta SPI (hasil utama) + tingkat keyakinan
with colA:
    with kotak(HMAP):
        modo = st.session_state.get("mode_peta") or "Rata-rata"
        th0, bl0 = st.session_state.get(f"th_{WIN}", A_W), st.session_state.get("bl_peta", 1)
        judul(f"Peta SPI-{K} per sel 0,05°", f"{BULAN[bl0 - 1]} {th0} · contoh iklim" if modo == "Satu bulan" else f"rata-rata {W}")
        try:
            cm_, cy_, cb_ = st.columns([1.5, 1, 1], gap="small")
            with cm_:
                mode = pilih(["Rata-rata", "Satu bulan"], "mode_peta", "Rata-rata")
            bar_tick = {}
            if mode == "Satu bulan":
                with cy_:
                    th = st.selectbox("Tahun", list(range(A_W, B_W + 1)), key=f"th_{WIN}", label_visibility="collapsed")
                with cb_:
                    bl = st.selectbox("Bulan", list(range(1, 13)), format_func=lambda m: BULAN[m - 1], key="bl_peta", label_visibility="collapsed")
                z = D[f"spi{K}_{SER}"][(th - 1981) * 12 + (bl - 1)].astype("float32")
                zmin, zmax = -2.5, 2.5                                                                 # skala tetap: kategori SPI terbaca langsung
                bar_tick = dict(tickvals=[-2, -1, 0, 1, 2], ticktext=["−2", "−1", "0", "1", "2"])
            else:
                z = S_CELL
                m = max(0.3, float(np.ceil(np.nanmax(np.abs(z[CELLS])) * 10) / 10))                     # skala menyesuaikan: rata-rata periode bernilai kecil
                zmin, zmax = -m, m
            Z, la, lo, (ii, jj) = kisi(z, CELLS)
            T = np.full(Z.shape, "", dtype=object); T[ii, jj] = KAB
            bx, by = garis_batas(GJ)
            fig = go.Figure()
            if WIL != "Seluruh Banten":
                Zb, _, _, _ = kisi(np.ones(N))
                fig.add_trace(go.Heatmap(x=lo, y=la, z=Zb, colorscale=[[0, "#E3E7EB"], [1, "#E3E7EB"]], showscale=False, hoverinfo="skip"))
            fig.add_trace(go.Heatmap(x=lo, y=la, z=Z, text=T, colorscale=SPI_SCALE, zmin=zmin, zmax=zmax, xgap=1, ygap=1,
                                     hovertemplate="%{text}<br>SPI %{z:+.2f}<extra></extra>",
                                     colorbar=dict(title=dict(text="SPI", side="top"), thickness=10, len=0.95, x=1.0, tickfont=dict(size=10), **bar_tick)))
            fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", line=dict(color="#334155", width=1), hoverinfo="skip", showlegend=False))
            fig.update_xaxes(visible=False); fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
            rapikan(fig, CMAP, legenda=False)
            fig.update_layout(margin=dict(l=0, r=0, t=2, b=0))
            tampil(fig, "peta")
        except Exception as e:
            galat("peta", e)

    with kotak(HKY):
        judul("Tingkat keyakinan")
        if ks_m is None:
            sebaran = (COL["info"], "Belum ada", "Hasil uji belum diekspor")
        elif ks_m < ks_1:
            sebaran = (COL["ok"], "Lebih baik dari klimatologi", f"KS D {p(ks_m, 2)} vs klimatologi {p(ks_1, 2)}")
        elif ks_m < ks_g:
            sebaran = (COL["warn"], "Lebih baik dari GCM mentah", f"Belum melampaui klimatologi (KS D {p(ks_m, 2)} vs {p(ks_1, 2)})")
        else:
            sebaran = (COL["bad"], "Belum lolos", f"KS D {p(ks_m, 2)} tidak lebih baik dari GCM mentah ({p(ks_g, 2)})")
        ITEM = {
            "Sinyal": (COL["ok"] if teruskan else COL["warn"], "Searah GCM" if teruskan else "Berbeda dari GCM" if teruskan is False else "Sinyal kecil",
                       f"{MODEL} {p(d_m, 1, True)}% vs GCM {p(d_g, 1, True)}%"),
            "Sebaran": sebaran,
            "SPI": (COL["ok"] if SPI_VALID else COL["bad"], "Lolos uji" if SPI_VALID else "Belum lolos", "Distribusi cocok" if SPI_VALID else "Baca sebagai indikasi"),
            "Waktu": (COL["warn"], "Terbatas", "Urutan bulan ikut GCM: baca frekuensi, bukan bulan tertentu"),
            "Cakupan": (COL["info"], "Satu lintasan", "1 GCM · SSP370 · 1 anggota, tanpa rentang ketidakpastian"),
        }
        pick = pilih(list(ITEM), "yakin", "Sinyal")
        st.markdown('<div class="meter">' + "".join(f'<span style="background:{w};opacity:{1 if n == pick else .35}"></span>' for n, (w, _, _) in ITEM.items()) + '</div>', unsafe_allow_html=True)
        w, h, t = ITEM[pick]
        st.markdown(f'<div class="dt" style="border-left-color:{w}"><b>{h}</b><span>{t}</span></div>', unsafe_allow_html=True)

# ---- kolom tengah: SPI tahunan (batang kering/basah + garis halus) + frekuensi bulan kering
with colB:
    with kotak(HB):
        judul("SPI dari waktu ke waktu", f"SPI-{K} · rata-rata {NAMA_WIL}" + ("" if SPI_VALID else " · indikasi"))
        try:
            s_m = spi_tahunan(SER, YR_M, CELLS)
            if s_m is None or s_m.dropna().empty:
                raise ValueError(f"deret spi{K} tidak ditemukan di data.npz")
            garis = {"CHIRPS": (spi_tahunan("chirps", YR_C, CELLS), COL["chirps"]), f"{MODEL} (halus 5 th)": (s_m, COL["model"]),
                     "GCM mentah": (spi_tahunan("gcm", 1981 + np.arange(D[f"spi{K}_gcm"].shape[0]) // 12, CELLS) if f"spi{K}_gcm" in D else None, COL["gcm"])}
            fig = go.Figure()
            fig.add_vrect(x0=2025.5, x1=2100.5, fillcolor="#94A3B8", opacity=0.10, line_width=0)           # periode proyeksi
            fig.add_hline(y=-1, line_dash="dash", line_color=COL["bad"], line_width=1)                      # ambang bulan kering
            fig.add_hline(y=0, line_color="#94A3B8", line_width=1)
            fig.add_trace(go.Bar(x=s_m.index, y=s_m.values, name="Tahunan: kering / basah", marker_color=["rgba(234,88,12,.55)" if v < 0 else "rgba(59,130,246,.55)" for v in s_m.values],
                                 hovertemplate="%{x}: %{y:+.2f}<extra>SPI tahunan</extra>", showlegend=False))
            for nm, (s, c) in garis.items():
                if s is None or s.dropna().empty:
                    continue
                sm = s.rolling(5, center=True, min_periods=3).mean()
                fig.add_trace(go.Scatter(x=sm.index, y=sm.values, mode="lines", name=nm, line=dict(color=c, width=2.5), hovertemplate="%{x}: %{y:+.2f}<extra>" + nm + "</extra>"))
            fig.add_annotation(x=1981, y=-1, text="ambang bulan kering −1", showarrow=False, xanchor="left", yanchor="top", font=dict(size=10, color=COL["bad"]))
            fig.add_annotation(x=2027, xref="x", y=0.02, yref="paper", text="proyeksi", showarrow=False, xanchor="left", yanchor="bottom", font=dict(size=10, color="#64748B"))
            lo_, hi_ = float(s_m.min()), float(s_m.max())
            fig.update_layout(bargap=0.15)
            fig.update_yaxes(title_text="SPI", range=[min(-1.3, lo_ - 0.1), max(0.8, hi_ + 0.1)])
            fig.update_xaxes(range=[1980, 2101])
            tampil(rapikan(fig, CB), "spi_tren")
        except Exception as e:
            galat("SPI", e)

    with kotak(HB):
        judul("Seberapa sering bulan kering", f"SPI-{K} ≤ −1 · {NAMA_WIL}")
        try:
            lab = [f"{w.replace('-', '–')}" for w in RENT]
            mv = [float(np.nanmean(KM[CELLS, j])) for j in range(len(RENT))]
            cv = [float(np.nanmean(KC[CELLS, j])) if np.isfinite(KC[CELLS, j]).any() else None for j in range(len(RENT))]
            gv = [None] * len(RENT)
            if WIL == "Seluruh Banten" and TAB_CHG is not None:
                try:
                    t = TAB_CHG[(TAB_CHG["deret"] == "GCM mentah") & (TAB_CHG["skala"] == K)].set_index("jendela")
                    if len(t):
                        gv[0] = float(t["kering_ref_%"].iloc[0])
                        for i, w in enumerate(RENT):
                            if w in t.index: gv[i] = float(t.loc[w, "kering_jendela_%"])
                except Exception:
                    gv = [None] * len(RENT)
            fig = go.Figure()
            fig.add_hrect(y0=0, y1=NORMAL_KERING, fillcolor="#94A3B8", opacity=0.10, line_width=0)           # zona "normal"
            fig.add_hline(y=NORMAL_KERING, line_dash="dash", line_color="#64748B", line_width=1, annotation_text=f"normal {p(NORMAL_KERING, 1)}%", annotation_position="top left", annotation_font_size=10)
            fig.add_trace(go.Bar(x=lab, y=mv, name=MODEL, marker_color=COL["model"], text=[f"{v:.0f}%" for v in mv], textposition="outside", cliponaxis=False, textfont=dict(size=12, color=COL["ink"])))
            if any(v is not None for v in gv):
                fig.add_trace(go.Bar(x=lab, y=gv, name="GCM mentah", marker_color=COL["gcm"], text=[f"{v:.0f}%" if v is not None else "" for v in gv], textposition="outside", cliponaxis=False, textfont=dict(size=12, color=COL["ink"])))
            fig.add_trace(go.Scatter(x=lab, y=cv, mode="markers", name="CHIRPS", marker=dict(symbol="diamond", size=11, color=COL["chirps"], line=dict(color="white", width=1.5)), connectgaps=False))
            fig.update_layout(barmode="group", bargap=0.22); fig.update_yaxes(range=[0, max([v for v in mv + gv if v is not None] + [NORMAL_KERING]) * 1.3], title_text="% bulan")
            tampil(rapikan(fig, CB), "kering")
        except Exception as e:
            galat("kekeringan", e)

# ---- kolom kanan: per kab/kota + validasi
with colC:
    with kotak(HB):
        judul("SPI per kab/kota", f"SPI-{K} · {W}")
        try:
            from plotly.colors import sample_colorscale
            t = pd.DataFrame({"kab": KAB, "s": S_CELL, "d": KM[:, J_W] - KM[:, 0]}).groupby("kab").agg(s=("s", "mean"), d=("d", "mean"), n=("s", "size")).sort_values("s")
            lemah, pil = (t["n"] < 10).to_numpy(), (t.index == WIL)
            mm = max(0.6, float(t["s"].abs().max()))                                                        # warna batang memakai skala yang sama dengan peta
            warna = [COL["info"] if l else sample_colorscale(SPI_SCALE, [float(np.clip(0.5 + v / (2 * mm), 0, 1))])[0] for l, v in zip(lemah, t["s"])]
            fig = go.Figure(go.Bar(x=t["s"], y=[f"{k}{'*' if l else ''}" for k, l in zip(t.index, lemah)], orientation="h",
                                   marker=dict(color=warna, line=dict(color=[COL["ink"] if s else "rgba(18,38,63,.25)" for s in pil], width=[2 if s else 0.8 for s in pil])),
                                   text=[p(v, 2, True) for v in t["s"]], textposition="outside", cliponaxis=False, textfont=dict(size=12, color=COL["ink"]),
                                   customdata=t["d"], hovertemplate="%{y}: SPI %{x:+.2f}<br>bulan kering %{customdata:+.1f} pp<extra></extra>"))
            fig.add_vline(x=0, line_color="#94A3B8", line_width=1)
            lim = max(0.3, float(t["s"].abs().max()))
            fig.update_layout(bargap=0.25)
            fig.update_xaxes(range=[-lim * 1.5, lim * 1.5], title_text="SPI rata-rata (0 = acuan 1981–2014)"); fig.update_yaxes(automargin=True)
            tampil(rapikan(fig, CB, legenda=False), "kabkota")
        except Exception as e:
            galat("kab/kota", e)

    with kotak(HB):
        judul("Validasi model", "uji 2015–2025")
        try:
            if EV is None:
                raise ValueError("results/t08/metrik_ensemble.csv belum diekspor")
            urut = [("R0 GCM mentah", "GCM mentah", COL["gcm"]), ("R1 klimatologi", "Klimatologi", COL["chirps"]), ("GLM (penuh)", "GLM", COL["abu"]), ("NN (penuh)", "NN", COL["abu"]),
                    ("RF (penuh)", "RF", COL["abu"]), ("XGB (penuh)", "XGB", COL["abu"]), ("Ensemble rata-rata", "Ensemble", COL["abu"])]
            urut = [(k, n + (" ★" if k == NAMA_EV else ""), COL["model"] if k == NAMA_EV else c) for k, n, c in urut if k in EV.index]
            nama = [u[1] for u in urut]; warna = [u[2] for u in urut]
            fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06, subplot_titles=("Beda sebaran (KS D)", "Galat kuantil (mm/bln)"))
            for c, (kol, d) in enumerate([("KS_D", 2), ("RMSE_kuantil", 0)], start=1):
                v = [float(EV.loc[u[0], kol]) for u in urut]
                fig.add_trace(go.Bar(y=nama, x=v, orientation="h", marker_color=warna, text=[p(x, d) for x in v], textposition="outside", cliponaxis=False, showlegend=False, hovertemplate="%{y}: %{x:.3f}<extra></extra>"), row=1, col=c)
                if "R1 klimatologi" in EV.index:                                                            # garis acuan: model harus berada di kirinya
                    fig.add_vline(x=float(EV.loc["R1 klimatologi", kol]), line_dash="dot", line_color=COL["chirps"], line_width=1.5, row=1, col=c)
                fig.update_xaxes(range=[0, max(v) * 1.35], row=1, col=c)
            fig.update_yaxes(autorange="reversed", automargin=True); fig.update_annotations(font_size=10)
            fig.update_layout(bargap=0.25)
            tampil(rapikan(fig, CB, legenda=False, top=26), "validasi")
        except Exception as e:
            galat("validasi", e)

st.markdown(f'<div class="info"><span class="pill">● SPI 1981–2100 · acuan 1981–2014</span><span>SPI bulanan: ≤ −2 kering ekstrem · −2 s.d. −1,5 sangat kering · −1,5 s.d. −1 kering · −1 s.d. +1 normal · ≥ +1 basah · bulan kering = SPI ≤ −1 · rata-rata periode dibaca relatif terhadap 1981–2014 (≈ 0) · pp = poin persen · * kurang dari 10 sel · Sumber: CHIRPS, CMCC-ESM2 SSP370, GADM · Diperbarui {str(SUM.get("dibuat_utc", ""))[:10]}</span></div>', unsafe_allow_html=True)
