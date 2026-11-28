"""Dashboard satu layar untuk pembaca awam. Hanya membaca results/ (notebook Tahap 14); tidak melatih model."""
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

R = Path(__file__).resolve().parents[1] / "results"
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
DASAR = (1981, 2014)
PERIODE = {"2026 sampai 2050": (2026, 2050), "2051 sampai 2075": (2051, 2075), "2076 sampai 2100": (2076, 2100)}
JENIS = {"1 bulan (cuaca sesaat)": 1, "3 bulan (pertanian)": 3, "6 bulan (sungai)": 6, "9 bulan (sungai dan waduk)": 9, "12 bulan (air tanah dan waduk)": 12}
MIN_SEL = 10

st.set_page_config(page_title="Kekeringan Banten", layout="wide")
st.markdown("""<style>
header[data-testid="stHeader"], footer {display: none;}
.block-container {max-width: 100%; padding: .6rem 1.2rem 0;}
.judul {background: linear-gradient(90deg, #0b5394, #107c6f); color: #fff; border-radius: 14px; padding: 12px 20px; margin-bottom: 4px;}
.judul b {font-size: 1.5rem;} .judul div {font-size: 1.05rem; margin-top: 2px;}
.kartu {color: #fff; border-radius: 14px; padding: 12px 18px; min-height: 138px;}
.kartu small {font-size: .95rem;} .kartu strong {display: block; font-size: 1.9rem; line-height: 1.25; margin: 2px 0;}
</style>""", unsafe_allow_html=True)

if not (R / "summary.json").exists():
    st.error("Folder results/ belum ada. Jalankan notebooks/Tahap14_Dashboard.ipynb, lalu ekstrak results.zip di akar repo.")
    st.stop()


@st.cache_data
def js(nama):
    return json.loads((R / nama).read_text(encoding="utf-8"))


@st.cache_data
def data():
    with np.load(R / "data.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def potong(X, periode):
    return X[(periode[0] - 1981) * 12:(periode[1] - 1980) * 12]


def kering_per_10th(spi, periode):
    """Jumlah bulan kering (SPI <= -1) per 10 tahun untuk tiap sel."""
    v = potong(spi, periode)
    return 120 * (v <= -1).sum(0) / np.isfinite(v).sum(0)


def kartu(kolom, warna, atas, angka, bawah):
    kolom.markdown(f'<div class="kartu" style="background:{warna}"><small>{atas}</small><strong>{angka}</strong><small>{bawah}</small></div>', unsafe_allow_html=True)


def tata(f, judul, tinggi, **kw):
    f.update_layout(title=judul, height=tinggi, margin=dict(l=10, r=10, t=42, b=10), paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                    legend=dict(orientation="h", y=-0.18), font=dict(size=13), **kw)
    st.plotly_chart(f, width="stretch")


s, d = js("summary.json"), data()
atas = st.container()
c = st.columns(3)
wil = c[0].selectbox("Pilih daerah", ["Banten"] + sorted(set(d["kabkota"].tolist())))
masa = c[1].selectbox("Pilih masa depan", list(PERIODE), index=2)
jenis = c[2].selectbox("Lama kekeringan yang dilihat", list(JENIS), index=1)
per, k = PERIODE[masa], JENIS[jenis]
mask = np.ones(len(d["kabkota"]), bool) if wil == "Banten" else d["kabkota"] == wil

spi = d[f"spi{k}_rf"].astype("float32")
dulu_sel, nanti_sel = kering_per_10th(spi, DASAR), kering_per_10th(spi, per)
dulu, nanti = float(dulu_sel[mask].mean()), float(nanti_sel[mask].mean())
beda = round(nanti) - round(dulu)
arah = "lebih sering" if beda >= 2 else "lebih jarang" if beda <= -2 else "hampir sama seringnya"
hujan = lambda X, p: float(potong(X, p)[:, mask].mean())
ubah = 100 * (hujan(d["pr_rf"], per) / hujan(d["pr_rf"], DASAR) - 1)
gcm = d["pr_gcm"][:, d["grid_gcm"]]
ubah_gcm = 100 * (hujan(gcm, per) / hujan(gcm, DASAR) - 1)
kata = lambda x: "Hampir sama" if abs(x) < 2 else ("Naik" if x > 0 else "Turun")
yakin = "Rendah" if not (s["spi_valid"] and s["rf_nyata_lebih_baik"]) else "Sedang"

# ---------- jawaban utama ----------
atas.markdown(f'<div class="judul"><b>Apakah {html.escape(wil)} akan lebih sering kering?</b>'
              f'<div>Menurut model ini, pada {masa} bulan kering <u>{arah}</u> dibanding 1981 sampai 2014. Keyakinan: <u>{yakin.lower()}</u>.</div></div>', unsafe_allow_html=True)
m = st.columns(3)
kartu(m[0], "#a34100", "Bulan kering dalam 10 tahun (dari 120 bulan)", f"{dulu:.0f} → {nanti:.0f} bulan", "dulu (1981 sampai 2014) → nanti")
kartu(m[1], "#0b5394", "Jumlah hujan rata-rata", f"{kata(ubah)} ({ubah:+.1f}%)", f"Model iklim dunia sebelum diperinci: {ubah_gcm:+.1f}%")
alasan = "Gunakan sebagai gambaran awal, bukan ramalan." if yakin == "Rendah" else "Hanya satu model iklim dan satu skenario."
f_var = R / "t12" / "sensitivitas_varians.csv"
if wil == "Banten" and not s["spi_valid"] and f_var.exists():
    v = pd.read_csv(f_var)
    v = v[(v["skala"] == k) & (v["jendela"] == f"{per[0]}-{per[1]}")]
    if len(v):
        alasan = f"Hitungan pembanding memberi perubahan {1.2 * v['d_kering_normal_variabilitas_CHIRPS_pp'].iloc[0]:+.0f} bulan per 10 tahun."
kartu(m[2], "#5b2c83", "Seberapa bisa dipercaya?", yakin, alasan)
if mask.sum() < MIN_SEL:
    st.warning(f"Data {wil} hanya {int(mask.sum())} titik, jadi hasilnya kurang kuat.")

# ---------- peta dan grafik ----------
kiri, kanan = st.columns(2)
with kiri:
    z = (nanti_sel - dulu_sel)[mask]
    batas = float(np.nanmax(np.abs(z))) or 1.0
    f = go.Figure(go.Scatter(
        x=d["lon"][mask], y=d["lat"][mask], mode="markers", showlegend=False, hoverinfo="text",
        text=[f"{n}: {abs(v):.0f} bulan {'lebih banyak' if v >= 0 else 'lebih sedikit'} per 10 tahun" for n, v in zip(d["kabkota"][mask], z)],
        marker=dict(color=z, colorscale="RdBu_r", cmin=-batas, cmax=batas, symbol="square", size=12 if wil == "Banten" else 18, colorbar=dict(title="bulan", thickness=14))))
    if (R / "batas.geojson").exists():
        for ft in js("batas.geojson")["features"]:
            g = ft["geometry"]
            for pol in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
                xy = np.asarray(pol[0])
                f.add_trace(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="lines", line=dict(color="#333333", width=1), hoverinfo="skip", showlegend=False))
    tata(f, "Di mana berubah? Merah: makin kering, biru: berkurang", 440, yaxis=dict(scaleanchor="x", visible=False), xaxis=dict(visible=False))
with kanan:
    nama = ["1981-2014"] + [f"{a}-{b}" for a, b in PERIODE.values()]
    nilai = [float(kering_per_10th(spi, p)[mask].mean()) for p in [DASAR, *PERIODE.values()]]
    pilih = f"{per[0]}-{per[1]}"
    f = go.Figure(go.Bar(x=nama, y=nilai, text=[f"{v:.0f}" for v in nilai], textposition="outside", cliponaxis=False,
                         marker=dict(color=["#2a9d8f", "#e9c46a", "#f4a261", "#d1495b"], line=dict(color="#111111", width=[3 if n == pilih else 0 for n in nama]))))
    tata(f, "Bulan kering per 10 tahun", 220, yaxis=dict(visible=False, range=[0, max(nilai) * 1.25]))
    f = go.Figure()
    for label, p, warna in (("Dulu (1981-2014)", DASAR, "#2a9d8f"), (f"Nanti ({pilih})", per, "#e76f51")):
        f.add_trace(go.Bar(x=BULAN, y=potong(d["pr_rf"], p)[:, mask].reshape(-1, 12, int(mask.sum())).mean((0, 2)), name=label, marker_color=warna))
    tata(f, "Hujan tiap bulan (mm)", 220, barmode="group")

with st.expander("Cara membaca dan batas hasil ini"):
    st.markdown("""
- **Bulan kering** adalah bulan yang jauh lebih sedikit hujannya daripada biasanya untuk bulan itu (indeks SPI -1 atau lebih rendah).
- Angka masa depan berasal dari **satu model iklim** (CMCC-ESM2) dengan **skenario emisi tinggi** (SSP3-7.0), lalu diperinci dengan komputer memakai data hujan satelit dan stasiun (CHIRPS).
- Model rincian ini **belum terbukti lebih baik** daripada rata-rata hujan masa lalu, dan indeks kekeringannya **belum lolos uji mutu**. Perubahan bulan kering cenderung terlalu besar.
- Hasil ini membantu diskusi dan perencanaan awal. Ini bukan ramalan untuk tahun tertentu.
""" if yakin == "Rendah" else """
- **Bulan kering** adalah bulan dengan indeks SPI -1 atau lebih rendah.
- Hasil berasal dari satu model iklim (CMCC-ESM2) dan satu skenario (SSP3-7.0). Ini bukan ramalan untuk tahun tertentu.
""")
