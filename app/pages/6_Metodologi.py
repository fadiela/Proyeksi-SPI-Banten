from utils.loader import mulai
import streamlit as st

mulai("Metodologi")
st.markdown("""
### Alur
QC dan harmonisasi, EDA, bias awal GCM, fitur, dataset, rancangan model, tuning, evaluasi, uji koreksi bias, proyeksi, SPI, kekeringan.

### Metode
- **Downscaling:** GLM, Random Forest, XGBoost, Neural Network; split temporal, latih dan validasi 1981-2014, uji 2015-2025.
- **Koreksi bias:** QM dan QDM diuji (Tahap 9), tidak dipakai.
- **SPI:** Gamma dengan peluang nol per bulan kalender dan sel; parameter dari 1981-2014 lalu dibekukan.
- **Kekeringan:** run theory (SPI <= -1, minimal 2 bulan), Mann-Kendall Hamed-Rao, Sen's slope, bootstrap blok, FDR.

### Definisi metrik
| Metrik | Arti |
|---|---|
| Bias, PBias | selisih rata-rata model dan CHIRPS (mm, %) |
| MAE, RMSE | rata-rata galat mutlak, akar rata-rata galat kuadrat |
| RMSE kuantil | RMSE antar kuantil 1-99 |
| rasio SD | simpangan baku model dibagi CHIRPS |
| Skor relatif R1 | 1 = setara klimatologi sel x bulan |

### Keterbatasan
- Satu GCM, satu skenario, satu anggota ensemble.
- Hanya 4 sel GCM menutupi Banten; pola spasial halus berasal dari fitur statis.
- Model pohon tidak mengekstrapolasi; sinyal perubahan teredam.
- CHIRPS produk satelit dan stasiun, bukan pengamatan stasiun.

### Referensi
McKee dkk. (1993); Funk dkk. (2015); Stagge dkk. (2015); Cannon dkk. (2015); Breiman (2001); Chen dan Guestrin (2016); Yevjevich (1967); Mann (1945), Kendall (1975), Sen (1968).
""")
