import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from utils.loader import csv, data, garis, mulai, peringatan, peta, pilih_wilayah, tabel, waktu

mulai("Proyeksi SPI dan kekeringan")
peringatan()
d = data()
k = st.selectbox("Skala SPI (bulan)", [1, 3, 6, 9, 12], index=1)
nama, mask = pilih_wilayah("spi")
lok = st.selectbox("Lokasi", ["Rata-rata wilayah"] + [f"sel {i}: {d['lat'][i]:.3f}, {d['lon'][i]:.3f}" for i in np.where(mask)[0]])
idx = np.where(mask)[0] if lok == "Rata-rata wilayah" else [int(lok.split()[1][:-1])]
S = {}
for n, key in (("RF", "rf"), ("CHIRPS", "chirps")):
    X = d[f"spi{k}_{key}"][:, idx].astype("float32")
    S[n] = pd.DataFrame(X, index=waktu(len(X))).mean(axis=1)
garis(pd.DataFrame(S), f"SPI-{k}, {nama}, {lok}", "SPI", arsir=True)
if len(idx) > 1:
    st.caption("Deret wilayah = rata-rata SPI antar sel; variansinya lebih kecil daripada SPI satu sel.")
t = S["RF"].dropna()
z = t.groupby([t.index.year, t.index.month]).mean().unstack()
st.plotly_chart(go.Figure(go.Heatmap(z=z.values.T, x=z.index, y=z.columns, colorscale="RdBu", zmin=-3, zmax=3)).update_layout(title=f"SPI-{k} RF, bulan x tahun", yaxis_title="bulan"), width="stretch")
ps = csv("t12/metrik_kekeringan_per_sel_RF.csv.gz")
ps = ps[ps["skala"] == k]
j = st.selectbox("Jendela peta", list(ps["jendela"].unique()))
label = {"kering_%": "Frekuensi bulan kering (%)", "peristiwa_per_dekade": "Kejadian per dekade", "durasi_rata2": "Durasi rata-rata (bulan)", "intensitas_rata2": "Intensitas rata-rata"}
m = st.selectbox("Metrik kekeringan", list(label), format_func=label.get)
p = ps[ps["jendela"] == j].sort_values("sel")
peta(p[m], f"{label[m]}, SPI-{k} RF, {j}", "", lat=d["lat"][p["sel"]], lon=d["lon"][p["sel"]], skala="YlOrRd")
kb = csv("t12/kabkota_kekeringan.csv")
st.subheader("Per kab/kota")
st.dataframe(kb[(kb["skala"] == k) & ((nama == "Banten") | (kb["kabkota"] == nama))], hide_index=True, width="stretch")
tabel("Perubahan antarperiode (bootstrap, FDR)", "t12/perubahan_kekeringan.csv")
tabel("Tren frekuensi kering", "t12/tren_kekeringan.csv")
tabel("Sensitivitas terhadap variabilitas RF", "t12/sensitivitas_varians.csv")
