# Dashboard satu halaman: proyeksi kekeringan (SPI) Banten 2026-2100.
# Membaca hanya folder results/ (tidak ada pelatihan model saat aplikasi berjalan).
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Proyeksi Kekeringan Banten", page_icon="🌧️", layout="wide", initial_sidebar_state="collapsed")

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" if (ROOT / "results").exists() else Path.cwd() / "results"
REF, UJI = (1981, 2014), (2015, 2025)
JEND = {"2026-2050": (2026, 2050), "2051-2075": (2051, 2075), "2076-2100": (2076, 2100)}
SKALA = {1: "1 bulan: kekeringan cepat", 3: "3 bulan: musiman, pertanian", 6: "6 bulan: menengah", 9: "9 bulan: menengah-panjang", 12: "12 bulan: panjang, air tanah dan waduk"}
COL = {"chirps": "#264653", "rf": "#2a9d8f", "gcm": "#e76f51", "ok": "#2a9d8f", "warn": "#e9c46a", "bad": "#e76f51", "info": "#8d99ae", "abu": "#adb5bd"}
NORMAL_KERING = 15.87      # P(Z <= -1) x 100: porsi bulan kering bila iklim tidak berubah
CFG = {"displayModeBar": False, "responsive": True}
VER = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])

st.markdown("""
<style>
.block-container {padding-top: 1.1rem; padding-bottom: 0.3rem; padding-left: 1.4rem; padding-right: 1.4rem; max-width: 100%;}
header[data-testid="stHeader"] {height: 0; visibility: hidden;}
footer {visibility: hidden;}
div[data-testid="stVerticalBlockBorderWrapper"] {padding: 0.35rem 0.6rem 0.1rem 0.6rem;}
.judul {font-size: 26px; font-weight: 800; line-height: 1.15; color: #1d3557;}
.sub {font-size: 13px; color: #5b6472;}
.lbl {font-size: 11px; font-weight: 700; color: #5b6472; text-transform: uppercase; letter-spacing: .04em; margin-bottom: -10px;}
.banner {background: #eef6f7; border-left: 6px solid #2a9d8f; border-radius: 8px; padding: 8px 14px; font-size: 15px; line-height: 1.35; color: #1d3557;}
.kpi {background: #fff; border: 1px solid #e6e9ef; border-radius: 10px; padding: 6px 12px; height: 92px;}
.kpi .l {font-size: 12px; color: #5b6472;} .kpi .v {font-size: 25px; font-weight: 800; line-height: 1.15; color: #1d3557;} .kpi .s {font-size: 11.5px; color: #5b6472; line-height: 1.2;}
.tt {font-size: 15px; font-weight: 700; color: #1d3557; margin-bottom: 0;} .ts {font-size: 11.5px; color: #5b6472; margin-bottom: 0;}
.cf {font-size: 12.5px; line-height: 1.25; margin: 0 0 7px 0;} .dot {display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 6px; vertical-align: middle;}
.cap {font-size: 11.5px; color: #5b6472; margin-top: -4px;}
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
    gj = json.loads((R / "batas.geojson").read_text(encoding="utf-8"))
    return D, S, gj, _csv(R / "t12" / "perubahan_kekeringan.csv"), _csv(R / "t12" / "kabkota_kekeringan.csv"), _csv(R / "t08" / "metrik_keseluruhan.csv", index_col=0)


D, SUM, GJ, TAB_CHG, TAB_KAB, TAB_MET = muat()
KAB, LAT, LON, N = D["kabkota"].astype(str), D["lat"], D["lon"], len(D["lat"])
MODEL_KEY = str(SUM.get("model", "RF (penuh)")); MODEL = MODEL_KEY.replace(" (penuh)", "")
YR_RF = 1981 + np.arange(D["pr_rf"].shape[0]) // 12
YR_C = 1981 + np.arange(D["pr_chirps"].shape[0]) // 12


def p(x, d=1, plus=False):
    """Format angka gaya Indonesia (koma desimal)."""
    s = f"{x:+,.{d}f}" if plus else f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def tahunan(P, cells):
    return P[:, cells].astype("float64").mean(1).reshape(-1, 12).sum(1)


def tahunan_gcm(cells):
    return D["pr_gcm"][:, D["grid_gcm"][cells]].astype("float64").mean(1).reshape(-1, 12).sum(1)


def kering(S, yrs, rentang, cells, thr=-1.0):
    """Persen bulan kering (SPI <= thr) per sel pada rentang tahun; bulan tanpa SPI diabaikan."""
    X = S[(yrs >= rentang[0]) & (yrs <= rentang[1])][:, cells].astype("float32")
    v = np.isfinite(X)
    n = v.sum(0)
    return np.where(n > 0, 100.0 * ((X <= thr) & v).sum(0) / np.maximum(n, 1), np.nan)


def garis_batas(gj):
    xs, ys = [], []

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
    """Susun nilai per sel menjadi matriks (lat x lon) untuk heatmap; sel di luar `cells` jadi NaN."""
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


# ---------------------------------------------------------------- kontrol
c0, c1, c2, c3 = st.columns([3.0, 2.0, 2.0, 2.2], gap="medium")
with c0:
    st.markdown(f'<div class="judul">Proyeksi Kekeringan Banten 2026–2100</div><div class="sub">Downscaling statistik CMCC-ESM2 (SSP370) ke CHIRPS 0,05° · {int(SUM.get("n_sel", N))} sel · model {MODEL}</div>', unsafe_allow_html=True)
with c1:
    st.markdown('<div class="lbl">Skala kekeringan (SPI)</div>', unsafe_allow_html=True)
    K = st.radio("Skala SPI", list(SKALA), index=1, horizontal=True, format_func=lambda k: f"SPI-{k}", label_visibility="collapsed")
    st.markdown(f'<div class="cap">{SKALA[K]}</div>', unsafe_allow_html=True)
with c2:
    st.markdown('<div class="lbl">Wilayah</div>', unsafe_allow_html=True)
    nama_kab = sorted(set(KAB))
    pilihan = ["Seluruh Banten"] + nama_kab
    WIL = st.selectbox("Wilayah", pilihan, label_visibility="collapsed",
                       format_func=lambda x: x if x == "Seluruh Banten" else f"{x} ({int((KAB == x).sum())} sel{', kurang kuat' if (KAB == x).sum() < 10 else ''})")
with c3:
    st.markdown('<div class="lbl">Periode proyeksi</div>', unsafe_allow_html=True)
    WIN = st.radio("Periode", list(JEND), index=2, horizontal=True, format_func=lambda w: w.replace("-", "–"), label_visibility="collapsed")
    st.markdown('<div class="cap">dibanding acuan 1981–2014</div>', unsafe_allow_html=True)

CELLS = np.arange(N) if WIL == "Seluruh Banten" else np.where(KAB == WIL)[0]
ALL = np.arange(N)

# ---------------------------------------------------------------- angka utama
yil = np.arange(1981, 2101)
a_c, a_rf, a_gcm = tahunan(D["pr_chirps"], CELLS), tahunan(D["pr_rf"], CELLS), tahunan_gcm(CELLS)
ref_i = (yil >= REF[0]) & (yil <= REF[1]); win_i = (yil >= JEND[WIN][0]) & (yil <= JEND[WIN][1])
d_rf, d_gcm = 100 * (a_rf[win_i].mean() / a_rf[ref_i].mean() - 1), 100 * (a_gcm[win_i].mean() / a_gcm[ref_i].mean() - 1)
f0 = np.nanmean(kering(D[f"spi{K}_rf"], YR_RF, REF, CELLS)); f1 = np.nanmean(kering(D[f"spi{K}_rf"], YR_RF, JEND[WIN], CELLS)); df_ = f1 - f0
skor = None
for t in SUM.get("alasan_model", []):
    m = re.search(r"skor .*? = ([\d.]+) \(CI95 ([\d.]+) sampai ([\d.]+)\)", t)
    if m: skor = tuple(float(x) for x in m.groups())
RF_NYATA = bool(SUM.get("rf_nyata_lebih_baik", False)); SPI_VALID = bool(SUM.get("spi_valid", False))

# arah RF dan GCM mentah sama (jendela terjauh, semua skala) dari tabel Tahap 12
arah_sama = None
if TAB_CHG is not None:
    try:
        t = TAB_CHG[TAB_CHG["jendela"] == "2076-2100"]; a = t[t["deret"] == "RF"].set_index("skala")["beda_pp"]; g = t[t["deret"] == "GCM mentah"].set_index("skala")["beda_pp"]
        arah_sama = bool((np.sign(a) == np.sign(g.reindex(a.index))).all())
    except Exception:
        arah_sama = None

kata_hujan = "lebih kering" if d_gcm < 0 else "lebih basah"
banner = (f"<b>Intinya:</b> GCM memproyeksikan {WIL if WIL != 'Seluruh Banten' else 'Banten'} <b>{kata_hujan}</b> ({p(d_gcm, 1, True)}% hujan tahunan pada {WIN.replace('-', '–')}). "
          f"Model downscaling {MODEL} memberi sinyal {'lebih kecil' if abs(d_rf) < abs(d_gcm) else 'yang berbeda'} ({p(d_rf, 1, True)}%), dan bulan kering (SPI-{K}) <b>{'naik' if df_ > 0 else 'turun'}</b> "
          f"dari {p(f0, 0)}% ke {p(f1, 0)}% ({p(df_, 0, True)} poin persen). " + ("" if RF_NYATA else "Arahnya konsisten, besarnya <b>bersyarat</b> karena model belum nyata lebih baik dari rata-rata iklim."))
st.markdown(f'<div class="banner">{banner}</div>', unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4, gap="small")
def kpi(col, label, nilai, sub, warna):
    col.markdown(f'<div class="kpi" style="border-left:6px solid {warna}"><div class="l">{label}</div><div class="v">{nilai}</div><div class="s">{sub}</div></div>', unsafe_allow_html=True)
kpi(k1, "Hujan tahunan (pengamatan)", f"{p(a_c.mean(), 0)} mm/th", "rata-rata CHIRPS 1981–2025", COL["chirps"])
kpi(k2, f"Perubahan hujan tahunan {WIN.replace('-', '–')}", f"RF {p(d_rf, 1, True)}% · GCM {p(d_gcm, 1, True)}%", "dibanding 1981–2014; RF meredam sinyal GCM", COL["warn"])
kpi(k3, f"Bulan kering (SPI-{K} ≤ −1)", f"{p(f1, 0)}%", f"dari {p(f0, 0)}% pada 1981–2014 ({p(df_, 0, True)} poin persen)", COL["bad"] if df_ > 0 else COL["ok"])
kpi(k4, "Kemampuan model vs rata-rata iklim", "Lebih baik" if RF_NYATA else "Setara", (f"skor {p(skor[0], 2)} (CI95 {p(skor[1], 2)}–{p(skor[2], 2)}); 1 = sama" if skor else "belum nyata lebih baik" if not RF_NYATA else "nyata lebih baik"), COL["ok"] if RF_NYATA else COL["warn"])

# ---------------------------------------------------------------- baris 1
b1, b2, b3 = st.columns([1.3, 1.15, 1.0], gap="small")
with b1, st.container(border=True):
    judul("① Apakah hujan berubah?", "Anomali hujan tahunan, rata-rata bergerak 11 tahun, terhadap rata-rata 1981–2014")
    try:
        fig = go.Figure()
        fig.add_vrect(x0=2025.5, x1=2100.5, fillcolor="#adb5bd", opacity=0.13, line_width=0)
        fig.add_hline(y=0, line_color="#adb5bd", line_width=1)
        for nm, (a, y, c) in {"Pengamatan CHIRPS": (a_c, np.arange(1981, 2026), COL["chirps"]), f"Downscaling {MODEL}": (a_rf, yil, COL["rf"]), "GCM mentah": (a_gcm, yil, COL["gcm"])}.items():
            an = 100 * (a / a[:34].mean() - 1)
            fig.add_trace(go.Scatter(x=y, y=an, mode="lines", line=dict(color=c, width=1), opacity=0.25, showlegend=False, hoverinfo="skip"))
            sm = pd.Series(an, index=y).rolling(11, center=True, min_periods=6).mean()
            fig.add_trace(go.Scatter(x=sm.index, y=sm.values, mode="lines", name=nm, line=dict(color=c, width=3), hovertemplate="%{x}: %{y:+.1f}%<extra>" + nm + "</extra>"))
        fig.add_annotation(x=2063, y=1.0, yref="paper", yanchor="top", text="proyeksi SSP370", showarrow=False, font=dict(size=11, color="#6c757d"))
        fig.add_annotation(x=2003, y=1.0, yref="paper", yanchor="top", text="pengamatan", showarrow=False, font=dict(size=11, color="#6c757d"))
        fig.update_yaxes(title_text="% vs 1981–2014"); fig.update_xaxes(range=[1980, 2101])
        tampil(rapikan(fig, 268), "hujan")
    except Exception as e:
        st.error(f"Panel hujan gagal: {e}")

with b2, st.container(border=True):
    judul(f"② Apakah kekeringan makin sering? (SPI-{K})", f"% bulan dengan SPI ≤ −1, rata-rata {'Banten' if WIL == 'Seluruh Banten' else WIL}")
    try:
        wins = [("1981-2014", REF, "acuan"), ("2015-2025", UJI, "uji")] + [(w, JEND[w], "proyeksi") for w in JEND]
        lab = [f"{w.replace('-', '–')}<br>{t}" for w, _, t in wins]
        rf_v = [float(np.nanmean(kering(D[f"spi{K}_rf"], YR_RF, r, CELLS))) for _, r, _ in wins]
        ch_v = [float(np.nanmean(kering(D[f"spi{K}_chirps"], YR_C, r, CELLS))) if r[1] <= 2025 else None for _, r, _ in wins]
        gcm_v = [None] * len(wins)
        if WIL == "Seluruh Banten" and TAB_CHG is not None:
            t = TAB_CHG[(TAB_CHG["deret"] == "GCM mentah") & (TAB_CHG["skala"] == K)].set_index("jendela")
            if len(t):
                gcm_v[0] = float(t["kering_ref_%"].iloc[0])
                for i, (w, _, _) in enumerate(wins):
                    if w in t.index: gcm_v[i] = float(t.loc[w, "kering_jendela_%"])
        fig = go.Figure()
        fig.add_hline(y=NORMAL_KERING, line_dash="dash", line_color="#6c757d", line_width=1)
        fig.add_trace(go.Bar(x=lab, y=rf_v, name=f"Downscaling {MODEL}", marker_color=COL["rf"], text=[f"{v:.0f}%" for v in rf_v], textposition="outside", cliponaxis=False))
        if any(v is not None for v in gcm_v):
            fig.add_trace(go.Bar(x=lab, y=gcm_v, name="GCM mentah (acuan arah)", marker_color=COL["gcm"], text=[f"{v:.0f}%" if v is not None else "" for v in gcm_v], textposition="outside", cliponaxis=False))
        fig.add_trace(go.Scatter(x=lab, y=ch_v, mode="markers", name="Pengamatan CHIRPS", marker=dict(symbol="diamond", size=11, color=COL["chirps"], line=dict(color="white", width=1)), connectgaps=False))
        top = max([v for v in rf_v + gcm_v if v is not None] + [NORMAL_KERING]) * 1.22
        fig.update_layout(barmode="group", bargap=0.25); fig.update_yaxes(range=[0, top], title_text="% bulan kering")
        fig.add_annotation(x=0, xref="paper", xanchor="left", y=NORMAL_KERING, text="≈16% bila iklim tidak berubah", showarrow=False, yshift=9, font=dict(size=10, color="#6c757d"))
        tampil(rapikan(fig, 268), "kering")
    except Exception as e:
        st.error(f"Panel kekeringan gagal: {e}")

with b3, st.container(border=True):
    judul(f"③ Di bagian mana? (SPI-{K}, {WIN.replace('-', '–')})", "Perubahan % bulan kering per sel (poin persen); merah = lebih sering kering")
    try:
        dz = kering(D[f"spi{K}_rf"], YR_RF, JEND[WIN], ALL) - kering(D[f"spi{K}_rf"], YR_RF, REF, ALL)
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
        tampil(rapikan(fig, 268, legenda=False), "peta")
    except Exception as e:
        st.error(f"Peta gagal: {e}")

# ---------------------------------------------------------------- baris 2
e1, e2, e3 = st.columns([1.3, 1.15, 1.0], gap="small")
with e1, st.container(border=True):
    judul(f"④ Kab/kota mana paling terdampak? (SPI-{K}, {WIN.replace('-', '–')})", "Perubahan % bulan kering vs 1981–2014 (poin persen); * = kurang dari 10 sel, kurang kuat")
    try:
        t = TAB_KAB[(TAB_KAB["skala"] == K) & (TAB_KAB["jendela"] == WIN)].sort_values("d_kering_pp")
        lemah = (t["n_sel"] < 10).to_numpy(); pil = (t["kabkota"] == WIL).to_numpy()
        warna = [COL["info"] if l else COL["bad"] for l in lemah]
        fig = go.Figure(go.Bar(x=t["d_kering_pp"], y=[f"{k}{'*' if l else ''}" for k, l in zip(t["kabkota"], lemah)], orientation="h", marker=dict(color=warna, line=dict(color=["#1d3557" if s else "rgba(0,0,0,0)" for s in pil], width=2)),
                               text=[p(v, 1, True) for v in t["d_kering_pp"]], textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:+.1f} pp<extra></extra>"))
        fig.update_xaxes(range=[min(0, t["d_kering_pp"].min()) * 1.1, max(1.0, t["d_kering_pp"].max()) * 1.2], title_text="poin persen"); fig.update_yaxes(automargin=True)
        tampil(rapikan(fig, 258, legenda=False), "kabkota")
    except Exception as e:
        st.error(f"Panel kab/kota gagal: {e}")

with e2, st.container(border=True):
    judul("⑤ Seberapa baik modelnya?", "Kesalahan pada data uji 2015–2025 (mm/bulan; lebih pendek = lebih baik)")
    try:
        nm_ = {"R0 GCM mentah": "GCM mentah", "R1 klimatologi": "Rata-rata iklim", "GLM (penuh)": "GLM", "NN (penuh)": "Neural net", "XGB (penuh)": "XGBoost", "RF (penuh)": "Random Forest"}
        mt = TAB_MET.loc[[k for k in nm_ if k in TAB_MET.index], ["MAE", "RMSE_kuantil"]]
        terpilih = MODEL_KEY
        nama = [nm_[k] + (" ★" if k == terpilih else "") for k in mt.index]
        fig = go.Figure()
        fig.add_trace(go.Bar(y=nama, x=mt["MAE"], orientation="h", name="Kesalahan rata-rata (MAE)", marker_color="#457b9d", text=[p(v, 0) for v in mt["MAE"]], textposition="outside", cliponaxis=False))
        fig.add_trace(go.Bar(y=nama, x=mt["RMSE_kuantil"], orientation="h", name="Kesalahan sebaran (RMSE kuantil)", marker_color="#2a9d8f", text=[p(v, 0) for v in mt["RMSE_kuantil"]], textposition="outside", cliponaxis=False))
        fig.update_layout(barmode="group", bargap=0.22); fig.update_xaxes(range=[0, float(mt["MAE"].max()) * 1.18]); fig.update_yaxes(automargin=True)
        tampil(rapikan(fig, 236), "model")
        if terpilih in mt.index:
            r0, r1, rm = mt.loc["R0 GCM mentah", "MAE"], mt.loc["R1 klimatologi", "MAE"], mt.loc[terpilih, "MAE"]
            st.markdown(f'<div class="cap">GCM mentah salah ±{p(r0 / rm, 1)}× lebih besar daripada model downscaling. Namun rata-rata iklim (tanpa GCM) sama baiknya: MAE {p(r1, 0)} vs {p(rm, 0)}. ★ = model terpilih.</div>', unsafe_allow_html=True)
    except Exception as e:
        st.error(f"Panel model gagal: {e}")

with e3, st.container(border=True):
    judul("⑥ Seberapa yakin kita?", "Baca ini sebelum memakai angka di samping")
    def baris(w, h, t):
        st.markdown(f'<div class="cf"><span class="dot" style="background:{w}"></span><b>{h}</b><br>{t}</div>', unsafe_allow_html=True)
    baris(COL["ok"] if arah_sama else COL["warn"], "Arah perubahan", "RF dan GCM mentah sama-sama menunjuk bulan kering lebih sering di semua skala SPI." if arah_sama else "Arah RF dan GCM mentah tidak selalu sama; periksa panel ②.")
    baris(COL["warn"], "Besaran perubahan", f"RF meredam sinyal GCM (hujan {p(d_rf, 1, True)}% vs {p(d_gcm, 1, True)}%). Anggap angka RF sebagai batas bawah perubahan hujan.")
    baris(COL["ok"] if RF_NYATA else COL["warn"], "Model vs rata-rata iklim", "RF nyata lebih baik dari rata-rata iklim." if RF_NYATA else "RF belum nyata lebih baik dari rata-rata iklim; GCM tidak menambah kemampuan di luar pola musim.")
    baris(COL["ok"] if SPI_VALID else COL["bad"], "SPI hasil model", "Lolos uji kecocokan distribusi." if SPI_VALID else "Belum lolos uji kecocokan; variabilitas RF kecil, jadi pergeseran kecil tampak besar pada SPI. Baca sebagai batas atas.")
    baris(COL["info"], "Cakupan", "Satu GCM, satu skenario (SSP370), satu anggota ensemble: satu lintasan, bukan rentang ketidakpastian.")

st.markdown(f'<div class="cap" style="text-align:center">SPI ≤ −1 = bulan kering (acuan 1981–2014) · pp = poin persen · Sumber: CHIRPS, CMCC-ESM2 SSP370, GADM · Diperbarui {str(SUM.get("dibuat_utc", ""))[:10]} · Tekan F11 untuk layar penuh</div>', unsafe_allow_html=True)
