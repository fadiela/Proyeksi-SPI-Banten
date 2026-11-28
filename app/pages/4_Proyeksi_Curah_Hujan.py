import numpy as np
import pandas as pd
import streamlit as st
from utils.loader import BULAN, DASAR, batang, deret, garis, mulai, per_sel, peringatan, peta, pilih_wilayah, tabel

mulai("Proyeksi curah hujan SSP370")
peringatan()
nama, mask = pilih_wilayah("pr")
a, b = st.slider("Jendela proyeksi", 2026, 2100, (2076, 2100))
S = {n: deret(n, mask) for n in ("CHIRPS", "RF", "GCM mentah")}
thn = pd.DataFrame({n: s.groupby(s.index.year).sum() for n, s in S.items()})
thn.index = pd.to_datetime([f"{y}-01-01" for y in thn.index])
garis(thn, f"Total hujan tahunan, {nama}", "mm/tahun", arsir=True)
pilih = lambda s, x, y: s[(s.index.year >= x) & (s.index.year <= y)]
kl = pd.DataFrame({f"{n} {x}-{y}": pilih(S[n], x, y).groupby(pilih(S[n], x, y).index.month).mean()
                   for n, x, y in (("CHIRPS", *DASAR), ("RF", *DASAR), ("RF", a, b), ("GCM mentah", a, b))}).set_axis(BULAN)
batang(kl, f"Klimatologi historis dan proyeksi, {nama}", "mm/bulan")
sumber = st.radio("Peta perubahan dari", ["RF", "GCM mentah"], horizontal=True)
X = per_sel(sumber)
r = lambda x, y: X[(x - 1981) * 12:(y - 1980) * 12].mean(0)
peta(100 * (r(a, b) / r(*DASAR) - 1), f"Perubahan rata-rata {sumber} {a}-{b} vs {DASAR[0]}-{DASAR[1]}", "%", simetris=True, skala="RdBu")
st.metric(f"Perubahan rata-rata {nama}, {sumber}", f"{100 * (np.mean(r(a, b)[mask]) / np.mean(r(*DASAR)[mask]) - 1):+.1f}%")
tabel("Perubahan regional (Tahap 10)", "t10/perubahan_regional.csv")
tabel("Perubahan per kab/kota", "t10/perubahan_kabkota.csv")
tabel("Tren proyeksi (Mann-Kendall, Sen)", "t10/tren_proyeksi.csv")
