import plotly.graph_objects as go
import streamlit as st
from utils.loader import R, csv, js, mulai, tabel

mulai("Statistical Downscaling dan pemilihan model")
s = js("summary.json")
st.success(f"Model terpilih: {s['model']}")
for a in s["alasan_model"]:
    st.write("- " + a)
periode = st.selectbox("Pembagian periode uji 2015-2025", ["Keseluruhan", "per_bulan", "per_musim", "per_kabkota"])
if periode == "Keseluruhan":
    df = csv("t08/metrik_keseluruhan.csv", index_col=0)
    m = st.selectbox("Metrik", list(df.columns))
    st.plotly_chart(go.Figure(go.Bar(x=df.index, y=df[m])).update_layout(title=m), width="stretch")
    st.dataframe(df.round(3))
else:
    df = csv(f"t08/metrik_{periode}.csv")
    g = df.columns[0]
    m = st.selectbox("Metrik", [c for c in df.columns if c not in (g, "model")])
    pilih = st.multiselect("Model", list(df["model"].unique()), default=list(df["model"].unique()))
    st.plotly_chart(go.Figure([go.Bar(x=x[g], y=x[m], name=n) for n, x in df[df["model"].isin(pilih)].groupby("model")]).update_layout(title=m, barmode="group"), width="stretch")
tabel("Skor multikriteria (1 = klimatologi, lebih kecil lebih baik)", "t08/kriteria_skor.csv")
tabel("Bootstrap skor", "t08/bootstrap_skor.csv")
st.subheader("Hyperparameter terbaik (Tahap 7)")
st.json(js("t07/hiperparameter_terbaik.json"), expanded=False)
for judul, f in (("Permutation importance", "t07/importance_permutasi.csv"), ("Kontribusi XGBoost (SHAP)", "t07/xgb_kontribusi.csv"), ("Koefisien GLM", "t07/glm_koefisien.csv")):
    if (R / f).exists():
        tabel(judul, f)
