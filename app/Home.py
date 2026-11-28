"""Dashboard satu layar. Hanya membaca results/ (dibuat notebook Tahap 14); tidak melatih model."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

R = Path(__file__).resolve().parents[1] / "results"
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
DASAR = (1981, 2014)
MIN_SEL = 10
# warna aman buta warna (Okabe-Ito); garis juga dibedakan dengan pola, tidak hanya warna
GAYA = {"CHIRPS": ("#000000", "solid"), "RF": ("#0072B2", "solid"), "GCM mentah": ("#D55E00", "dash")}
TINGGI_PETA, TINGGI_PANEL = 520, 480        # piksel, pas untuk layar 1920x1080; layar lebih kecil menggulung

st.set_page_config(page_title="SPI Banten", layout="wide")
st.markdown("""<style>
header[data-testid="stHeader"], footer {display: none;}
.block-container {max-width: 100%; padding: .6rem 1rem 0;}
h1 {font-size: 1.35rem !important; padding: 0 !important;}
</style>""", unsafe_allow_html=True)

if not (R / "summary.json").exists():
    st.error("Folder results/ belum ada. Jalankan notebooks/Tahap14_Dashboard.ipynb, lalu ekstrak results.zip di akar repo.")
    st.stop()


@st.cache_data
def js(nama):
    return json.loads((R / nama).read_text(encoding="utf-8"))


@st.cache_data
def csv(nama, **kw):
    return pd.read_csv(R / nama, **kw)


@st.cache_data
def data():
    with np.load(R / "data.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def per_sel(sumber):
    d = data()
    return d["pr_gcm"][:, d["grid_gcm"]] if sumber == "GCM mentah" else d["pr_chirps" if sumber == "CHIRPS" else "pr_rf"]


def bulanan(X):
    return pd.Series(X.mean(1), index=pd.date_range("1981-01-01", periods=len(X), freq="MS"))


def tata(f, judul, tinggi, **kw):
    f.update_layout(title=judul, height=tinggi, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.15), **kw)
    st.plotly_chart(f, width="stretch")


def garis(seri, judul, y, tinggi):
    f = go.Figure([go.Scatter(x=s.index, y=s, name=n, mode="lines", line=dict(color=GAYA[n][0], dash=GAYA[n][1], width=1.5)) for n, s in seri.items()])
    for x, teks in ((2015, "uji"), (2026, "proyeksi")):
        f.add_vline(x=pd.Timestamp(x, 1, 1), line=dict(color="#555555", dash="dot"), annotation_text=teks)
    tata(f, judul, tinggi, yaxis_title=y)


def peta(nilai, lat, lon, judul, skala, simetris):
    m = dict(color=nilai, colorscale=skala, symbol="square", size=12, colorbar=dict(thickness=12))
    if simetris:
        v = float(np.nanmax(np.abs(nilai))) or 1.0
        m.update(cmin=-v, cmax=v)
    f = go.Figure(go.Scatter(x=lon, y=lat, mode="markers", marker=m, text=[f"{x:.2f}" for x in nilai], hoverinfo="x+y+text", showlegend=False))
    if (R / "batas.geojson").exists():
        for ft in js("batas.geojson")["features"]:
            g = ft["geometry"]
            for pol in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
                xy = np.asarray(pol[0])
                f.add_trace(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="lines", line=dict(color="black", width=1), hoverinfo="skip", showlegend=False))
    tata(f, judul, TINGGI_PETA, yaxis=dict(scaleanchor="x"))


s, d = js("summary.json"), data()

# ---------- judul dan kendali ----------
k = st.columns([3, 2, 2, 3, 3])
k[0].title("Proyeksi hujan dan SPI Banten")
wil = k[1].selectbox("Wilayah", ["Banten"] + sorted(set(d["kabkota"].tolist())))
skala = k[2].selectbox("Skala SPI (bulan)", [1, 3, 6, 9, 12], index=1)
a, b = k[3].slider("Jendela proyeksi", 2026, 2100, (2076, 2100))
KERING = {"kering_%": "Frekuensi bulan kering (%)", "peristiwa_per_dekade": "Kejadian kering per dekade",
          "durasi_rata2": "Durasi kering (bulan)", "intensitas_rata2": "Intensitas kering"}
lapisan = k[4].selectbox("Lapisan peta", ["Perubahan hujan RF", "Perubahan hujan GCM", "Hujan CHIRPS", "Bias GCM mentah"] + list(KERING.values()))
mask = np.ones(len(d["kabkota"]), bool) if wil == "Banten" else d["kabkota"] == wil

catatan = []
if not s["spi_valid"]:
    catatan.append("SPI RF tidak lolos uji validitas (Tahap 11), jadi angka kekeringan RF bersyarat pada model dan cenderung terlalu besar.")
if not s["rf_nyata_lebih_baik"]:
    catatan.append("RF belum nyata lebih baik daripada klimatologi.")
if mask.sum() < MIN_SEL:
    catatan.append(f"{wil} hanya {int(mask.sum())} sel: hasil kurang kuat.")
if catatan:
    st.warning(" ".join(catatan))

# ---------- angka utama ----------
rata = lambda n, x, y: float(per_sel(n)[(x - 1981) * 12:(y - 1980) * 12][:, mask].mean())
spi = d[f"spi{skala}_rf"][:, mask].astype("float32")
kering = lambda x, y: float(100 * np.mean((v := spi[(x - 1981) * 12:(y - 1980) * 12])[np.isfinite(v)] <= -1))
m = st.columns(4)
m[0].metric(f"Perubahan hujan RF, {a}-{b}", f"{100 * (rata('RF', a, b) / rata('RF', *DASAR) - 1):+.1f}%")
m[1].metric(f"Perubahan hujan GCM, {a}-{b}", f"{100 * (rata('GCM mentah', a, b) / rata('GCM mentah', *DASAR) - 1):+.1f}%")
m[2].metric(f"Bulan kering SPI-{skala} RF, {a}-{b}", f"{kering(a, b):.1f}%", f"{kering(a, b) - kering(*DASAR):+.1f} poin vs 1981-2014", delta_color="inverse")
m[3].metric("Model", s["model"])

# ---------- peta dan panel ----------
kiri, kanan = st.columns([5, 7])
with kiri:
    lat, lon = d["lat"], d["lon"]
    if lapisan.startswith("Perubahan"):
        n = "RF" if lapisan.endswith("RF") else "GCM mentah"
        X = per_sel(n)
        v = 100 * (X[(a - 1981) * 12:(b - 1980) * 12].mean(0) / X[:34 * 12].mean(0) - 1)
        peta(v, lat, lon, f"{lapisan} (%), {a}-{b} vs 1981-2014", "RdBu", True)
    elif lapisan == "Hujan CHIRPS":
        peta(d["pr_chirps"].mean(0), lat, lon, "Hujan CHIRPS 1981-2025 (mm/bulan)", "Blues", False)
    elif lapisan == "Bias GCM mentah":
        peta((per_sel("GCM mentah")[:540] - d["pr_chirps"]).mean(0), lat, lon, "Bias GCM mentah 1981-2025 (mm/bulan)", "RdBu", True)
    else:
        kol = next(c for c, t in KERING.items() if t == lapisan)
        ps = csv("t12/metrik_kekeringan_per_sel_RF.csv.gz")
        ps = ps[ps["skala"] == skala]
        jendela = st.selectbox("Periode kekeringan", list(ps["jendela"].unique()))
        p = ps[ps["jendela"] == jendela]
        peta(p[kol].to_numpy(), lat[p["sel"]], lon[p["sel"]], f"{lapisan}, SPI-{skala} RF, {jendela}", "YlOrRd", False)

with kanan:
    tab = st.tabs(["Hujan", "SPI", "Kekeringan", "Model", "Evaluasi GCM", "Metode"])
    B = {n: bulanan(per_sel(n)[:, mask]) for n in GAYA}
    with tab[0]:
        garis({n: x.groupby(x.index.year).sum().set_axis(pd.date_range("1981-01-01", periods=len(x) // 12, freq="YS")) for n, x in B.items()},
              f"Total hujan tahunan, {wil}", "mm/tahun", 250)
        f = go.Figure()
        for n, x, y in (("CHIRPS", *DASAR), ("RF", a, b), ("GCM mentah", a, b)):
            t = B[n][str(x):str(y)]
            f.add_trace(go.Bar(x=BULAN, y=t.groupby(t.index.month).mean(), name=f"{n} {x}-{y}", marker_color=GAYA[n][0]))
        tata(f, "Klimatologi bulanan", 230, barmode="group", yaxis_title="mm/bulan")
    with tab[1]:
        S = {"CHIRPS": pd.DataFrame(d[f"spi{skala}_chirps"][:, mask].astype("float32")).mean(axis=1),
             "RF": pd.DataFrame(spi).mean(axis=1)}
        for x in S.values():
            x.index = pd.date_range("1981-01-01", periods=len(x), freq="MS")
        garis(S, f"SPI-{skala}, rata-rata sel {wil}", "SPI", 250)
        t = S["RF"].dropna()
        z = t.groupby([t.index.year, t.index.month]).mean().unstack()
        tata(go.Figure(go.Heatmap(z=z.values.T, x=z.index, y=BULAN, colorscale="RdBu", zmin=-3, zmax=3)), f"SPI-{skala} RF per bulan dan tahun", 230)
    with tab[2], st.container(height=TINGGI_PANEL):
        kb = csv("t12/kabkota_kekeringan.csv")
        st.caption("Per kabupaten/kota")
        st.dataframe(kb[(kb["skala"] == skala) & ((wil == "Banten") | (kb["kabkota"] == wil))], hide_index=True, width="stretch")
        for judul, f in (("Perubahan antarperiode", "perubahan_kekeringan"), ("Tren", "tren_kekeringan"), ("Pengaruh variabilitas RF", "sensitivitas_varians")):
            st.caption(judul)
            st.dataframe(csv(f"t12/{f}.csv"), hide_index=True, width="stretch")
    with tab[3], st.container(height=TINGGI_PANEL):
        mt = csv("t08/metrik_keseluruhan.csv", index_col=0)
        ukur = st.selectbox("Metrik uji 2015-2025", list(mt.columns))
        tata(go.Figure(go.Bar(x=mt.index, y=mt[ukur])), ukur, 260)
        for alasan in s["alasan_model"]:
            st.write("- " + alasan)
        st.dataframe(csv("t08/kriteria_skor.csv"), hide_index=True, width="stretch")
        st.caption("Permutation importance")
        st.dataframe(csv("t07/importance_permutasi.csv"), hide_index=True, width="stretch")
        st.json(js("t07/hiperparameter_terbaik.json"), expanded=False)
    with tab[4], st.container(height=TINGGI_PANEL):
        pb = csv("t03/baseline_per_bulan.csv")
        ukur = st.selectbox("Metrik per bulan", [c for c in pb.columns if c != "grup"])
        tata(go.Figure(go.Bar(x=pb["grup"], y=pb[ukur])), f"GCM mentah: {ukur}", 280)
        st.dataframe(csv("t03/baseline_per_kabkota.csv"), hide_index=True, width="stretch")
    with tab[5], st.container(height=TINGGI_PANEL):
        st.markdown("""
**Alur:** data CMCC-ESM2 (SSP370) dan CHIRPS, downscaling statistik ke 396 sel, SPI, analisis kekeringan.

- Model dilatih dan divalidasi pada 1981-2014, diuji pada 2015-2025. Koreksi bias tambahan tidak dipakai.
- SPI memakai distribusi Gamma per bulan dan sel, dengan parameter dari 1981-2014.
- Bulan kering: SPI <= -1. Kejadian kekeringan: minimal 2 bulan berturut-turut.

**Keterbatasan:** satu GCM, satu skenario, satu anggota ensemble, sehingga hasil ini satu lintasan dan bukan rentang ketidakpastian.
Hanya 4 sel GCM menutupi Banten. Sinyal perubahan GCM teredam oleh model. SPI wilayah adalah rata-rata SPI antar sel.
""")
