import numpy as np
import plotly.graph_objects as go
import streamlit as st
from utils.loader import BULAN, csv, data, mulai, per_sel, peta, tabel

mulai("Evaluasi GCM mentah (1981-2025)")
d = data()
bulan = st.selectbox("Bulan", ["Semua"] + BULAN)
C, G = d["pr_chirps"], per_sel("GCM mentah")[: len(d["pr_chirps"])]
i = slice(None) if bulan == "Semua" else slice(BULAN.index(bulan), None, 12)
ukur = st.selectbox("Metrik peta", ["Bias (mm)", "PBias (%)", "MAE (mm)", "RMSE (mm)"])
e = G[i] - C[i]
v = {"Bias (mm)": lambda: e.mean(0), "PBias (%)": lambda: 100 * e.sum(0) / C[i].sum(0),
     "MAE (mm)": lambda: np.abs(e).mean(0), "RMSE (mm)": lambda: np.sqrt((e ** 2).mean(0))}[ukur]()
beda = ukur.startswith(("Bias", "PBias"))
peta(v, f"{ukur}, bulan: {bulan}", ukur.split("(")[1][:-1], simetris=beda, skala="RdBu" if beda else "Viridis")
st.caption("Pola mengikuti pembagian 4 sel GCM. Korelasi bulan-ke-bulan rendah itu wajar: GCM bukan prakiraan cuaca.")
pb = csv("t03/baseline_per_bulan.csv")
m = st.selectbox("Metrik musiman", [c for c in pb.columns if c != "grup"])
st.plotly_chart(go.Figure(go.Bar(x=pb["grup"], y=pb[m])).update_layout(title=f"{m} per bulan kalender"), width="stretch")
h = csv("t03/bias_kabkota_bulan.csv", index_col=0)
st.plotly_chart(go.Figure(go.Heatmap(z=h.values, x=h.columns, y=h.index, colorscale="RdBu", zmid=0)).update_layout(title="Bias kab/kota x bulan (tabel Tahap 3)"), width="stretch")
tabel("Ringkasan baseline", "t03/baseline_ringkas.csv")
tabel("Per kab/kota", "t03/baseline_per_kabkota.csv")
