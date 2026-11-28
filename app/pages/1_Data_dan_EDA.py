import numpy as np
import pandas as pd
import streamlit as st
from utils.loader import BULAN, deret, mulai, per_sel, peta, pilih_wilayah, garis, batang, tabel

mulai("Data dan EDA")
sumber = st.selectbox("Dataset", ["CHIRPS", "GCM mentah", "RF"])
nama, mask = pilih_wilayah("eda")
akhir = 2025 if sumber == "CHIRPS" else 2100
a, b = st.slider("Periode", 1981, akhir, (1981, 2025))
s = deret(sumber, mask)
s = s[(s.index.year >= a) & (s.index.year <= b)]
st.dataframe(s.describe(percentiles=[0.05, 0.5, 0.95, 0.99]).round(1).rename("mm/bulan").to_frame().T)
garis(s.groupby(s.index.year).sum().rename(sumber).to_frame().set_axis(pd.to_datetime([f"{y}-01-01" for y in range(a, b + 1)])), f"Total tahunan, {nama}", "mm/tahun")
batang(s.groupby(s.index.month).mean().set_axis(BULAN).rename(sumber).to_frame(), f"Klimatologi bulanan, {nama}, {a}-{b}", "mm/bulan")
X = per_sel(sumber)
i = slice((a - 1981) * 12, (b - 1980) * 12)
peta(np.mean(X[i], 0), f"Rata-rata hujan bulanan {sumber}, {a}-{b}", "mm", skala="Blues")
tabel("Statistik deskriptif (Tahap 2)", "t02/statistik_deskriptif.csv")
tabel("Tren historis (Tahap 2)", "t02/tren.csv")
