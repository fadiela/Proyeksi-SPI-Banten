import streamlit as st
from utils.loader import js, mulai, peringatan

mulai("Proyeksi Curah Hujan dan SPI Provinsi Banten")
s = js("summary.json")
st.write("Downscaling statistik CMCC-ESM2 (SSP370) ke grid CHIRPS, lalu SPI-1, 3, 6, 9, 12 dan analisis kekeringan.")
peringatan()
c = st.columns(4)
c[0].metric("Sel CHIRPS", s["n_sel"])
c[1].metric("Model terpilih", s["model"])
c[2].metric("Periode referensi SPI", "-".join(map(str, s["referensi_spi"])))
c[3].metric("SPI RF valid", "Ya" if s["spi_valid"] else "Tidak")
st.subheader("Perubahan rata-rata hujan vs 1981-2014 (%)")
for j, v in s["perubahan_hujan_RF_%"].items():
    a, b = st.columns(2)
    a.metric(f"{j} RF", f"{v:+.1f}%")
    b.metric(f"{j} GCM mentah", f"{s['perubahan_hujan_GCM_%'][j]:+.1f}%")
st.subheader("Perubahan frekuensi bulan kering 2076-2100 (poin persen)")
st.dataframe({"skala": list(s["d_kering_RF_pp"]), "RF": list(s["d_kering_RF_pp"].values()),
              "GCM mentah": list(s["d_kering_GCM_pp"].values())}, hide_index=True)
