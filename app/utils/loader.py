"""Pembaca results/ (dibuat notebook Tahap 14) dan gambar bersama. Aplikasi tidak melatih model."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

R = Path(__file__).resolve().parents[2] / "results"
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
DASAR = (1981, 2014)
PERIODE = [(1981, 2014, "historis (latih)", "#bbbbbb"), (2015, 2025, "validasi (uji)", "#f2c14e"), (2026, 2100, "proyeksi SSP370", "#7fb2e5")]
MIN_SEL = 10


def mulai(judul):
    st.set_page_config(page_title=f"{judul} | SPI Banten", layout="wide")
    st.title(judul)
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


def tabel(judul, nama):
    st.subheader(judul)
    st.dataframe(csv(nama), hide_index=True, width="stretch")


def peringatan():
    s = js("summary.json")
    if not s["spi_valid"]:
        st.warning("SPI hasil downscaling RF TIDAK lolos gerbang validitas Tahap 11. Angka SPI dan kekeringan RF bersyarat pada model ini "
                   "dan cenderung membesar-besarkan perubahan. Bukan prakiraan kekeringan.")
    if not s["rf_nyata_lebih_baik"]:
        st.warning("Model terpilih belum nyata lebih baik daripada klimatologi sel x bulan (Tahap 8), dan sinyal perubahan GCM teredam (Tahap 10).")
    st.caption("Satu GCM (CMCC-ESM2), satu skenario (SSP370), satu anggota ensemble: satu lintasan, bukan rentang ketidakpastian.")


def pilih_wilayah(key):
    kab = data()["kabkota"]
    nama = st.selectbox("Wilayah", ["Banten"] + sorted(set(kab.tolist())), key=key)
    mask = np.ones(len(kab), bool) if nama == "Banten" else kab == nama
    if mask.sum() < MIN_SEL:
        st.info(f"{nama} hanya {int(mask.sum())} sel CHIRPS (< {MIN_SEL}): hasil kurang kuat.")
    return nama, mask


def waktu(n):
    return pd.date_range("1981-01-01", periods=n, freq="MS")


def deret(sumber, mask):
    """Rata-rata wilayah bulanan (mm). sumber: CHIRPS, RF, atau GCM mentah."""
    d = data()
    X = {"CHIRPS": lambda: d["pr_chirps"][:, mask], "RF": lambda: d["pr_rf"][:, mask],
         "GCM mentah": lambda: d["pr_gcm"][:, d["grid_gcm"][mask]]}[sumber]()
    return pd.Series(X.mean(1), index=waktu(len(X)))


def per_sel(sumber):
    d = data()
    return d["pr_gcm"][:, d["grid_gcm"]] if sumber == "GCM mentah" else d["pr_chirps" if sumber == "CHIRPS" else "pr_rf"]


def garis(df, judul, y, arsir=False):
    f = go.Figure([go.Scatter(x=df.index, y=df[c], name=str(c), mode="lines") for c in df])
    if arsir:
        for a, b, nama, warna in PERIODE:
            f.add_vrect(x0=pd.Timestamp(a, 1, 1), x1=pd.Timestamp(b, 12, 31), fillcolor=warna, opacity=0.12, line_width=0, annotation_text=nama)
    f.update_layout(title=judul, yaxis_title=y)
    st.plotly_chart(f, width="stretch")


def batang(df, judul, y):
    f = go.Figure([go.Bar(x=df.index, y=df[c], name=str(c)) for c in df])
    f.update_layout(title=judul, yaxis_title=y, barmode="group")
    st.plotly_chart(f, width="stretch")


def peta(nilai, judul, satuan, lat=None, lon=None, simetris=False, skala="Viridis"):
    d = data()
    lat, lon = (d["lat"], d["lon"]) if lat is None else (lat, lon)
    nilai = np.asarray(nilai, float)
    m = dict(color=nilai, colorscale=skala, symbol="square", size=13, colorbar=dict(title=satuan))
    if simetris:
        v = float(np.nanmax(np.abs(nilai))) or 1.0
        m.update(cmin=-v, cmax=v)
    f = go.Figure(go.Scatter(x=lon, y=lat, mode="markers", marker=m, text=[f"{x:.2f} {satuan}" for x in nilai], hoverinfo="x+y+text", showlegend=False))
    if (R / "batas.geojson").exists():
        for ft in js("batas.geojson")["features"]:
            g = ft["geometry"]
            for pol in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
                xy = np.asarray(pol[0])
                f.add_trace(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="lines", line=dict(color="black", width=1), hoverinfo="skip", showlegend=False))
    f.update_layout(title=judul, height=560, xaxis_title="bujur", yaxis=dict(title="lintang", scaleanchor="x"))
    st.plotly_chart(f, width="stretch")
