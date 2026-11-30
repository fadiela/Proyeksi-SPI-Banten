# Dashboard satu halaman: proyeksi kekeringan (SPI) Banten 2026-2100.
# Membaca hanya folder results/ (tidak ada pelatihan model saat aplikasi berjalan).
# Metode: downscaling deterministik QDM, CMCC-ESM2 SSP370 -> CHIRPS 0,05 derajat. Kontrak data: lihat Tahap 14.
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="Proyeksi Kekeringan Banten", page_icon="🌧️", layout="wide", initial_sidebar_state="collapsed")

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" if (ROOT / "results").exists() else Path.cwd() / "results"
REF, UJI = (1981, 2014), (2015, 2025)
JEND = {"2026-2050": (2026, 2050), "2051-2075": (2051, 2075), "2076-2100": (2076, 2100)}
RENT = {"1981-2014": REF, "2015-2025": UJI, **JEND}          # urutan kolom tabel bulan kering
SKALA = {1: "1 bulan: kekeringan cepat", 3: "3 bulan: musiman, pertanian", 6: "6 bulan: menengah", 9: "9 bulan: menengah-panjang", 12: "12 bulan: panjang, air tanah dan waduk"}
COL = {"chirps": "#264653", "model": "#2a9d8f", "gcm": "#e76f51", "ok": "#2a9d8f", "warn": "#e9c46a", "bad": "#e76f51", "info": "#8d99ae", "abu": "#ced4da", "ink": "#1d3557"}
NORMAL_KERING = 15.87      # P(Z <= -1) x 100: porsi bulan kering bila iklim tidak berubah
H1, H2 = 250, 232          # tinggi grafik baris 1 dan 2 (px); total halaman muat di layar 1080p
CFG = {"displayModeBar": False, "responsive": True}
VER = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])

st.markdown("""
<style>
.block-container {padding: 0.7rem 1.3rem 0.2rem 1.3rem; max-width: 100%;}
header[data-testid="stHeader"] {height: 0; visibility: hidden;}
footer {visibility: hidden;}
div[data-testid="stVerticalBlockBorderWrapper"] {padding: 0.3rem 0.6rem 0.05rem 0.6rem; border-radius: 12px;}
div[data-testid="stVerticalBlock"] {gap: 0.55rem;}
.judul {font-size: 25px; font-weight: 800; line-height: 1.12; color: #1d3557;}
.sub {font-size: 12.5px; color: #5b6472;}
.lbl {font-size: 11px; font-weight: 700; color: #5b6472; text-transform: uppercase; letter-spacing: .05em; margin-bottom: -12px;}
.banner {background: linear-gradient(90deg, #e8f4f3 0%, #f4f9f9 100%); border-left: 6px solid #2a9d8f; border-radius: 10px; padding: 7px 14px; font-size: 14.5px; line-height: 1.35; color: #1d3557;}
.kpi {background: #fff; border: 1px solid #e6e9ef; border-radius: 12px; padding: 6px 12px; height: 84px; box-shadow: 0 1px 2px rgba(29,53,87,.05);}
.kpi .l {font-size: 11.5px; color: #5b6472;} .kpi .v {font-size: 23px; font-weight: 800; line-height: 1.15; color: #1d3557;} .kpi .s {font-size: 11px; color: #5b6472; line-height: 1.2;}
.tt {font-size: 14.5px; font-weight: 700; color: #1d3557; margin-bottom: 0;} .ts {font-size: 11.5px; color: #5b6472; margin-bottom: 0;}
.cf {font-size: 12.3px; line-height: 1.25; margin: 0 0 6px 0;} .dot {display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 6px; vertical-align: middle;}
.cap {font-size: 11.3px; color: #5b6472; margin-top: -4px;}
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
    return D, S, gj, _csv(R / "t12" / "perubahan_kekeringan.csv"), _csv(R / "t10" / "evaluasi_split.csv")


if not (R / "data.npz").exists() or not (R / "summary.json").exists():
    st.error("Folder results/ belum lengkap (data.npz atau summary.json tidak ditemukan). Jalankan Tahap 14, lalu kirim results/ ke repo.")
    st.stop()

D, SUM, GJ, TAB_CHG, EVAL = muat()
SER = "qdm" if "pr_qdm" in D else "rf"                                  # nama deret hasil downscaling di data.npz
MODEL = "QDM" if SER == "qdm" else str(SUM.get("model", "RF")).replace(" (penuh)", "")
KAB, LAT, LON, N = D["kabkota"].astype(str), D["lat"], D["lon"], len(D["lat"])
YR_M = 1981 + np.arange(D[f"pr_{SER}"].shape[0]) // 12
YR_C = 1981 + np.arange(D["pr_chirps"].shape[0]) // 12
SPI_VALID = bool(SUM.get("spi_valid", False))
LOLOS = SUM.get("qdm_mengalahkan_gcm_mentah", {})


def p(x, d=1, plus=False):
    """Format angka gaya Indonesia (koma desimal)."""
    s = f"{x:+,.{d}f}" if plus else f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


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


def rapikan(fig, h, legenda=True):
    fig.update_layout(height=h, margin=dict(l=44, r=8, t=6, b=30), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(size=11, color="#343a40"),
                      showlegend=legenda, legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom", font=dict(size=11)), hoverlabel=dict(font_size=12))
    fig.update_xaxes(gridcolor="#eceff3", zeroline=False)
    fig.update_yaxes(gridcolor="#eceff3", zeroline=False)
    return fig


def judul(t, s):
    st.markdown(f'<div class="tt">{t}</div><div class="ts">{s}</div>', unsafe_allow_html=True)


def galat(nama, e):
    st.error(f"Panel {nama} gagal dimuat: {e}")


# ---------------------------------------------------------------- kontrol
c0, c1, c2, c3 = st.columns([3.0, 2.0, 2.0, 2.2], gap="medium")
with c0:
    st.markdown(f'<div class="judul">Proyeksi Kekeringan Banten 2026–2100</div><div class="sub">Downscaling CMCC-ESM2 (SSP370) ke CHIRPS 0,05° dengan metode {MODEL} · {int(SUM.get("n_sel", N))} sel</div>', unsafe_allow_html=True)
with c1:
    st.markdown('<div class="lbl">Skala kekeringan (SPI)</div>', unsafe_allow_html=True)
    K = st.radio("Skala SPI", list(SKALA), index=1, horizontal=True, format_func=lambda k: f"SPI-{k}", label_visibility="collapsed")
    st.markdown(f'<div class="cap">{SKALA[K]}</div>', unsafe_allow_html=True)
with c2:
    st.markdown('<div class="lbl">Wilayah</div>', unsafe_allow_html=True)
    WIL = st.selectbox("Wilayah", ["Seluruh Banten"] + sorted(set(KAB)), label_visibility="collapsed",
                       format_func=lambda x: x if x == "Seluruh Banten" else f"{x} ({int((KAB == x).sum())} sel{', kurang kuat' if (KAB == x).sum() < 10 else ''})")
with c3:
    st.markdown('<div class="lbl">Periode proyeksi</div>', unsafe_allow_html=True)
    WIN = st.radio("Periode", list(JEND), index=2, horizontal=True, format_func=lambda w: w.replace("-", "–"), label_visibility="collapsed")
    st.markdown('<div class="cap">dibanding acuan 1981–2014</div>', unsafe_allow_html=True)

CELLS = np.arange(N) if WIL == "Seluruh Banten" else np.where(KAB == WIL)[0]
NAMA_WIL = "Banten" if WIL == "Seluruh Banten" else WIL
W = WIN.replace("-", "–")

# ---------------------------------------------------------------- angka utama
yil = np.arange(1981, 2101)
a_c, a_m, a_g = tahunan(D["pr_chirps"], CELLS), tahunan(D[f"pr_{SER}"], CELLS), tahunan_gcm(CELLS)
ref_i, win_i = (yil >= REF[0]) & (yil <= REF[1]), (yil >= JEND[WIN][0]) & (yil <= JEND[WIN][1])
d_m, d_g = 100 * (a_m[win_i].mean() / a_m[ref_i].mean() - 1), 100 * (a_g[win_i].mean() / a_g[ref_i].mean() - 1)
KM, KC = kering_sel(SER, K), kering_sel("chirps", K)
f0, f1 = float(np.nanmean(KM[CELLS, 0])), float(np.nanmean(KM[CELLS, 2 + list(JEND).index(WIN)])); df_ = f1 - f0
teruskan = (abs(d_m) >= 0.8 * abs(d_g) and d_m * d_g > 0) if abs(d_g) >= 1 else None     # sinyal GCM sampai ke hasil downscaling

ev = None
if EVAL is not None:
    try:
        ev = EVAL[EVAL["split"].str.startswith("S2")].set_index("metode")
    except Exception:
        ev = None

kata = "lebih kering" if d_g < 0 else "lebih basah"
kalimat_m = "meneruskan sinyal itu" if teruskan else "memberi sinyal yang lebih kecil atau berbeda" if teruskan is False else "memberi perubahan kecil"
banner = (f"<b>Intinya:</b> GCM memproyeksikan {NAMA_WIL} <b>{kata}</b> ({p(d_g, 1, True)}% hujan tahunan pada {W}). Hasil downscaling {MODEL} {kalimat_m} ({p(d_m, 1, True)}%), "
          f"dan bulan kering (SPI-{K}) <b>{'naik' if df_ > 0 else 'turun'}</b> dari {p(f0, 0)}% ke {p(f1, 0)}% ({p(df_, 0, True)} poin persen). "
          + ("" if SPI_VALID else "SPI belum lolos uji kecocokan distribusi: baca sebagai indikasi, bukan angka pasti."))
st.markdown(f'<div class="banner">{banner}</div>', unsafe_allow_html=True)


def kpi(col, label, nilai, sub, warna):
    col.markdown(f'<div class="kpi" style="border-left:6px solid {warna}"><div class="l">{label}</div><div class="v">{nilai}</div><div class="s">{sub}</div></div>', unsafe_allow_html=True)


k1, k2, k3, k4 = st.columns(4, gap="small")
kpi(k1, "Hujan tahunan (pengamatan)", f"{p(a_c.mean(), 0)} mm/th", f"rata-rata CHIRPS 1981–2025, {NAMA_WIL}", COL["chirps"])
kpi(k2, f"Perubahan hujan tahunan {W}", f"{MODEL} {p(d_m, 1, True)}% · GCM {p(d_g, 1, True)}%", "dibanding 1981–2014", COL["ok"] if teruskan else COL["warn"])
kpi(k3, f"Bulan kering (SPI-{K} ≤ −1)", f"{p(f1, 0)}%", f"dari {p(f0, 0)}% pada 1981–2014 ({p(df_, 0, True)} poin persen)", COL["bad"] if df_ > 0 else COL["ok"])
if ev is not None and {"QDM", "R0 GCM mentah"} <= set(ev.index):
    kpi(k4, "Kecocokan sebaran dengan CHIRPS (uji 2015–2025)", f"KS D {p(ev.loc['QDM', 'KS_D'], 2)}", f"GCM mentah {p(ev.loc['R0 GCM mentah', 'KS_D'], 2)}; 0 = sebaran sama", COL["ok"] if all(LOLOS.values()) else COL["warn"])
else:
    kpi(k4, "Kecocokan sebaran dengan CHIRPS", "—", "tabel validasi belum diekspor", COL["info"])

# ---------------------------------------------------------------- baris 1
b1, b2, b3 = st.columns([1.3, 1.15, 1.0], gap="small")
with b1, st.container(border=True):
    judul("① Apakah hujan berubah?", "Anomali hujan tahunan, rata-rata bergerak 11 tahun, terhadap rata-rata 1981–2014")
    try:
        fig = go.Figure()
        fig.add_vrect(x0=2025.5, x1=2100.5, fillcolor="#adb5bd", opacity=0.13, line_width=0)
        fig.add_hline(y=0, line_color="#adb5bd", line_width=1)
        for nm, (a, y, c) in {"Pengamatan CHIRPS": (a_c, np.arange(1981, 2026), COL["chirps"]), f"Downscaling {MODEL}": (a_m, yil, COL["model"]), "GCM mentah": (a_g, yil, COL["gcm"])}.items():
            an = 100 * (a / a[:34].mean() - 1)
            fig.add_trace(go.Scatter(x=y, y=an, mode="lines", line=dict(color=c, width=1), opacity=0.22, showlegend=False, hoverinfo="skip"))
            sm = pd.Series(an, index=y).rolling(11, center=True, min_periods=6).mean()
            fig.add_trace(go.Scatter(x=sm.index, y=sm.values, mode="lines", name=nm, line=dict(color=c, width=3), hovertemplate="%{x}: %{y:+.1f}%<extra>" + nm + "</extra>"))
        fig.add_annotation(x=2063, y=1.0, yref="paper", yanchor="top", text="proyeksi SSP370", showarrow=False, font=dict(size=11, color="#6c757d"))
        fig.add_annotation(x=2003, y=1.0, yref="paper", yanchor="top", text="pengamatan", showarrow=False, font=dict(size=11, color="#6c757d"))
        fig.update_yaxes(title_text="% vs 1981–2014"); fig.update_xaxes(range=[1980, 2101])
        tampil(rapikan(fig, H1), "hujan")
    except Exception as e:
        galat("hujan", e)

with b2, st.container(border=True):
    judul(f"② Apakah kekeringan makin sering? (SPI-{K})", f"% bulan dengan SPI ≤ −1, rata-rata {NAMA_WIL}; garis putus = tanpa perubahan iklim")
    try:
        lab = [f"{w.replace('-', '–')}<br>{t}" for w, t in zip(RENT, ["acuan", "uji", "proyeksi", "proyeksi", "proyeksi"])]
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
        fig.add_hline(y=NORMAL_KERING, line_dash="dash", line_color="#6c757d", line_width=1)
        fig.add_trace(go.Bar(x=lab, y=mv, name=f"Downscaling {MODEL}", marker_color=COL["model"], text=[f"{v:.0f}%" for v in mv], textposition="outside", cliponaxis=False))
        if any(v is not None for v in gv):
            fig.add_trace(go.Bar(x=lab, y=gv, name="GCM mentah", marker_color=COL["gcm"], text=[f"{v:.0f}%" if v is not None else "" for v in gv], textposition="outside", cliponaxis=False))
        fig.add_trace(go.Scatter(x=lab, y=cv, mode="markers", name="Pengamatan CHIRPS", marker=dict(symbol="diamond", size=11, color=COL["chirps"], line=dict(color="white", width=1)), connectgaps=False))
        fig.update_layout(barmode="group", bargap=0.25); fig.update_yaxes(range=[0, max([v for v in mv + gv if v is not None] + [NORMAL_KERING]) * 1.22], title_text="% bulan kering")
        tampil(rapikan(fig, H1), "kering")
    except Exception as e:
        galat("kekeringan", e)

with b3, st.container(border=True):
    judul(f"③ Di bagian mana? (SPI-{K}, {W})", "Perubahan % bulan kering per sel (poin persen); merah = lebih sering kering")
    try:
        dz = KM[:, 2 + list(JEND).index(WIN)] - KM[:, 0]
        Z, la, lo, (ii, jj) = kisi(dz, CELLS)
        T = np.full(Z.shape, "", dtype=object); T[ii, jj] = KAB
        m = max(5.0, float(np.nanmax(np.abs(dz))))
        bx, by = garis_batas(GJ)
        fig = go.Figure()
        if WIL != "Seluruh Banten":
            Zb, _, _, _ = kisi(np.ones(N))
            fig.add_trace(go.Heatmap(x=lo, y=la, z=Zb, colorscale=[[0, "#e3e7eb"], [1, "#e3e7eb"]], showscale=False, hoverinfo="skip"))
        fig.add_trace(go.Heatmap(x=lo, y=la, z=Z, text=T, colorscale="RdYlBu_r", zmin=-m, zmax=m, hovertemplate="%{text}<br>%{z:+.1f} poin persen<extra></extra>", colorbar=dict(title="pp", thickness=10, len=0.85, x=1.0)))
        fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", line=dict(color="#343a40", width=1), hoverinfo="skip", showlegend=False))
        fig.update_xaxes(visible=False); fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
        tampil(rapikan(fig, H1, legenda=False), "peta")
    except Exception as e:
        galat("peta", e)

# ---------------------------------------------------------------- baris 2
e1, e2, e3 = st.columns([1.3, 1.15, 1.0], gap="small")
with e1, st.container(border=True):
    judul(f"④ Kab/kota mana paling terdampak? (SPI-{K}, {W})", "Perubahan % bulan kering vs 1981–2014 (poin persen); abu-abu = kurang dari 10 sel, kurang kuat")
    try:
        t = pd.DataFrame({"kab": KAB, "d": KM[:, 2 + list(JEND).index(WIN)] - KM[:, 0]}).groupby("kab").agg(d=("d", "mean"), n=("d", "size")).sort_values("d")
        lemah, pil = (t["n"] < 10).to_numpy(), (t.index == WIL)
        fig = go.Figure(go.Bar(x=t["d"], y=[f"{k}{'*' if l else ''}" for k, l in zip(t.index, lemah)], orientation="h",
                               marker=dict(color=[COL["info"] if l else COL["bad"] for l in lemah], line=dict(color=[COL["ink"] if s else "rgba(0,0,0,0)" for s in pil], width=2)),
                               text=[p(v, 1, True) for v in t["d"]], textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:+.1f} pp<extra></extra>"))
        fig.update_xaxes(range=[min(0, t["d"].min()) * 1.15, max(1.0, t["d"].max()) * 1.25], title_text="poin persen"); fig.update_yaxes(automargin=True)
        tampil(rapikan(fig, H2, legenda=False), "kabkota")
    except Exception as e:
        galat("kab/kota", e)

with e2, st.container(border=True):
    judul("⑤ Seberapa mirip dengan pengamatan?", "Validasi pada 2015–2025, kalibrasi 1981–2014. Batang lebih pendek = lebih baik")
    try:
        urut = [("R0 GCM mentah", "GCM mentah", COL["gcm"]), ("Delta change", "Delta change", COL["abu"]), ("EQM", "EQM", COL["abu"]), ("QDM", "QDM ★", COL["model"])]
        if ev is None:
            raise ValueError("results/t10/evaluasi_split.csv belum diekspor")
        urut = [u for u in urut if u[0] in ev.index]
        nama = [u[1] for u in urut]; warna = [u[2] for u in urut]
        fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.05, subplot_titles=("Beda sebaran (KS D)", "Galat kuantil (mm/bulan)"))
        for c, (kol, d) in enumerate([("KS_D", 2), ("RMSE_kuantil_mm", 0)], start=1):
            v = [float(ev.loc[u[0], kol]) for u in urut]
            fig.add_trace(go.Bar(y=nama, x=v, orientation="h", marker_color=warna, text=[p(x, d) for x in v], textposition="outside", cliponaxis=False, showlegend=False, hovertemplate="%{y}: %{x:.3f}<extra></extra>"), row=1, col=c)
            fig.update_xaxes(range=[0, max(v) * 1.28], row=1, col=c)
        fig.update_yaxes(autorange="reversed", automargin=True); fig.update_annotations(font_size=11.5)
        tampil(rapikan(fig, H2 - 24, legenda=False), "validasi")
        if "QDM" in ev.index and "R0 GCM mentah" in ev.index:
            st.markdown(f'<div class="cap">QDM memangkas beda sebaran GCM mentah dari {p(ev.loc["R0 GCM mentah", "KS_D"], 2)} ke {p(ev.loc["QDM", "KS_D"], 2)}. Ini perbaikan <b>sebaran</b>, bukan ketepatan bulan tertentu.</div>', unsafe_allow_html=True)
    except Exception as e:
        galat("validasi", e)

with e3, st.container(border=True):
    judul("⑥ Seberapa yakin kita?", "Baca ini sebelum memakai angka di samping")

    def baris(w, h, t):
        st.markdown(f'<div class="cf"><span class="dot" style="background:{w}"></span><b>{h}</b><br>{t}</div>', unsafe_allow_html=True)

    baris(COL["ok"] if teruskan else COL["warn"], "Sinyal perubahan",
          f"{MODEL} meneruskan perubahan GCM ({p(d_m, 1, True)}% vs {p(d_g, 1, True)}%)." if teruskan else f"{MODEL} tidak sebanding dengan GCM ({p(d_m, 1, True)}% vs {p(d_g, 1, True)}%); periksa panel ①." if teruskan is False else "Sinyal GCM di wilayah ini sangat kecil.")
    baris(COL["ok"] if LOLOS and all(LOLOS.values()) else COL["warn"] if LOLOS else COL["info"], "Validasi sebaran",
          "Lebih dekat ke CHIRPS daripada GCM mentah di semua uji (2000–2014 dan 2015–2025)." if LOLOS and all(LOLOS.values()) else "Tidak semua uji mengalahkan GCM mentah; lihat panel ⑤." if LOLOS else "Hasil uji belum diekspor.")
    baris(COL["ok"] if SPI_VALID else COL["bad"], "SPI hasil model", "Lolos uji kecocokan distribusi." if SPI_VALID else "Belum lolos uji kecocokan distribusi; baca sebagai indikasi.")
    baris(COL["warn"], "Urutan waktu", "Urutan bulan mengikuti GCM, bukan kejadian nyata. Baca frekuensi dan durasi kekeringan, bukan prakiraan bulan tertentu.")
    baris(COL["info"], "Cakupan", "Satu GCM, satu skenario (SSP370), satu anggota ensemble: satu lintasan, bukan rentang ketidakpastian.")

st.markdown(f'<div class="cap" style="text-align:center">SPI ≤ −1 = bulan kering (acuan 1981–2014) · pp = poin persen · Sumber: CHIRPS, CMCC-ESM2 SSP370, GADM · Diperbarui {str(SUM.get("dibuat_utc", ""))[:10]} · F11 = layar penuh</div>', unsafe_allow_html=True)
