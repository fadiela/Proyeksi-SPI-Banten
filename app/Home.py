# Ganti seluruh blok `with b1, st.container(border=True): ... ` (panel "Hujan tahunan")
# di app_dashboard_spi.py dengan blok di bawah ini. Bagian lain tidak diubah.

def spi_tahunan(seri, yrs):
    """SPI rata-rata wilayah per tahun (rata-rata antar sel terpilih dan antar bulan). None bila deret tidak ada / tidak cocok."""
    kunci = f"spi{K}_{seri}"
    if kunci not in D or D[kunci].shape[1] != N:          # deret GCM mentah bisa berada di grid GCM, bukan 396 sel
        return None
    x = pd.DataFrame(D[kunci][:, CELLS].astype("float32")).mean(axis=1)    # rata-rata antar sel; NaN awal (k-1 bulan) diabaikan
    return x.groupby(np.asarray(yrs)[: len(x)]).mean()


with b1, st.container(border=True):
    judul("Nilai SPI", f"SPI-{K} · rata-rata wilayah" + ("" if SPI_VALID else " · indikasi"))
    try:
        seri_spi = {"CHIRPS": (spi_tahunan("chirps", YR_C), COL["chirps"]),
                    MODEL: (spi_tahunan(SER, YR_M), COL["model"]),
                    "GCM mentah": (spi_tahunan("gcm", 1981 + np.arange(D["spi%d_gcm" % K].shape[0]) // 12) if f"spi{K}_gcm" in D else None, COL["gcm"])}
        fig = go.Figure()
        fig.add_vrect(x0=2025.5, x1=2100.5, fillcolor="#94A3B8", opacity=0.12, line_width=0)              # periode proyeksi
        fig.add_hrect(y0=-3, y1=-1, fillcolor=COL["bad"], opacity=0.07, line_width=0)                      # zona bulan kering (SPI <= -1)
        fig.add_hline(y=-1, line_dash="dash", line_color=COL["bad"], line_width=1)
        fig.add_hline(y=0, line_color="#94A3B8", line_width=1)
        nilai = []
        for nm, (s, c) in seri_spi.items():
            if s is None or s.dropna().empty:
                continue
            sm = s.rolling(5, center=True, min_periods=3).mean()                                          # halus 5 tahun
            nilai += sm.dropna().tolist()
            fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", line=dict(color=c, width=1), opacity=0.2, showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=sm.index, y=sm.values, mode="lines", name=nm, line=dict(color=c, width=3), hovertemplate="%{x}: %{y:+.2f}<extra>" + nm + "</extra>"))
        if not nilai:
            raise ValueError(f"deret spi{K} tidak ditemukan di data.npz")
        fig.add_annotation(x=1981, y=-1, text="bulan kering ≤ −1", showarrow=False, xanchor="left", yanchor="top", font=dict(size=10, color=COL["bad"]))
        fig.update_yaxes(title_text="SPI", range=[min(-1.3, min(nilai) - 0.15), max(0.8, max(nilai) + 0.15)])
        fig.update_xaxes(range=[1980, 2101])
        tampil(rapikan(fig, H1), "spi_tren")
    except Exception as e:
        galat("SPI", e)
