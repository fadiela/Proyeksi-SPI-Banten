# Proyeksi SPI Banten

Downscaling statistik CMCC-ESM2 SSP370 ke CHIRPS Banten, SPI, dan analisis kekeringan.

## Menjalankan dashboard
1. Jalankan `notebooks/Tahap14_Dashboard.ipynb` di Colab (membaca keluaran Tahap 1-13 di Drive).
2. Ekstrak `results.zip` di akar repo, sehingga ada `results/summary.json`.
3. `pip install -r requirements.txt`
4. `python tests/test_app.py` (harus `OK`).
5. `streamlit run app/Home.py`

Dashboard satu halaman untuk pembaca awam. Aplikasi hanya membaca `results/`; tidak ada pelatihan model dan tidak perlu API key.
