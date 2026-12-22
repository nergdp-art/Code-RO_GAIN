# Sept: Paper Replication & Novel Robust Imputation Suite
### Replikasi & Pengembangan GAIN (ICML 2018) & DMGAN (2025) untuk Penanganan Outlier + Missing Value Secara Simultan

---

## 📌 1. Latar Belakang & Motivasi Riset

- **Paper Referensi 1**: `GAIN18.pdf` — *Generative Adversarial Imputation Nets* (Jinsung Yoon et al., ICML 2018).
  - Memperkenalkan arsitektur GAN untuk imputasi data dengan mekanisme **Hint Vector ($H$)** yang membantu Discriminator mengenali pola observasi data.
- **Paper Referensi 2**: `DMGAN25.pdf` — *Dynamic Multiple GAN for Missing Data Imputation* (2025).
  - Melakukan pengelompokan atribut menggunakan **Mutual Information (MI)** dan **Completeness Rate (CR)** serta pre-imputasi berbasis **MWKNN**, lalu melatih beberapa generator secara bertahap (*progressive multi-generator*).
- **Masalah & Celah Riset (The Gap)**:
  - Pada dunia nyata, data sering kali mengalami dua masalah secara simultan: **Nilai Hilang (Missing Values)** dan **Pencilan Ekstrem (Outliers)**.
  - Model GAN standar (GAIN & DMGAN) menggunakan fungsi loss **Mean Squared Error ($L_2$)** pada proses rekonstruksi data yang diobservasi. Nilai outlier ekstrem menyebabkan gradien meledak (*gradient explosion/distortion*), menarik distribusi generator ke arah outlier, sehingga nilai imputasi pada data yang hilang menjadi bias dan rusak.
- **Solusi yang Diusulkan**:
  - **Adaptive Robust Huber Loss**: Membatasi gradien dari residu yang ekstrem.
  - **Inlier Reliability Weighting via MAD (Median Absolute Deviation)**: Memberikan bobot dinamis $W \in [0, 1]$ pada data yang diobservasi, sehingga data yang terindikasi outlier tidak merusak proses pembelajaran generator.

---

## 📁 2. Struktur Direktori Proyek

```text
D:\Experiment\Sept\
│
├── GAIN18.pdf                          # Dokumen paper asli GAIN (ICML 2018)
├── DMGAN25.pdf                         # Dokumen paper DMGAN (2025)
├── README.md                           # Panduan lengkap proyek ini
│
├── data/                               # Penyimpanan dataset
│   ├── raw/                            # Data mentah
│   └── processed/                      # Cache dataset (.npz) siap pakai
│
├── src/                                # Modul Python pendukung
│   ├── __init__.py
│   ├── datasets.py                     # Dataset loader (Credit, Spam, Breast, Concrete, dll) & Contamination
│   ├── metrics.py                      # RMSE_missing (paper standard), RMSE_all, MAE, Downstream AUC
│   ├── tracker.py                      # Checkpointing engine otomatis (skip fold selesai)
│   ├── baselines.py                    # Baseline statistik (Zero, Mean, MICE, KNN)
│   ├── models_gain.py                  # Arsitektur Standard GAIN (Yoon et al., 2018)
│   ├── models_dmgan.py                 # Arsitektur DMGAN (2025) dengan GPU MWKNN
│   └── models_proposed.py              # Arsitektur Usulan: Robust Outlier-Aware GAIN (RO-GAIN)
│
├── notebooks/                          # 4 Notebook Modular yang Saling Terhubung
│   ├── 01_Data_Exploration.ipynb       # [1] Murni EDA & Statistik Deskriptif (Numerik vs Kategorik, IQR, Korelasi)
│   ├── 02_Task_Imputation.ipynb        # [2] Formulasi Kontaminasi (Injeksi Missing/Outlier) & Verifikasi Arsitektur Model
│   ├── 03_Experiment_Scenario.ipynb    # [3] Orkestrasi Eksperimen Multi-Skenario & 5-Fold CrossVal
│   └── 04_Result_and_Analysis.ipynb    # [4] Visualisasi Kurva Degradasi, Tabel Publikasi, & Uji Statistik
│
└── results/                            # Output Eksperimen
    ├── checkpoints/                    # Model weights (.pt)
    ├── figures/                        # Grafik visualisasi publikasi
    ├── master_experiment_results.csv   # Master spreadsheet metrik
    └── master_experiment_results.pkl   # Master pickle dataframe
```

---

## 🚀 3. Alur Kerja (Workflow) 4 Modul Terstruktur

> 📄 **Dokumentasi Lengkap Poin Kunci**: Lihat [WORKFLOW_4_MODULAR.md](WORKFLOW_4_MODULAR.md)

Alur eksperimen dirancang modular, berurutan, dan terisolasi melalui 4 notebook utama:

1. **[01_Data_Exploration.ipynb](notebooks/01_Data_Exploration.ipynb)**:
   - **Karakterisasi Data**: Profiling statistik dataset UCI (pemisahan kontinu vs kategorik).
   - **Deteksi Natural Outliers**: Analisis IQR ($1.5\% - 8.5\%$ pencilan alami) dan sebaran *heavy-tailed*.
   - **Korelasi Multivariat**: Membuktikan dependensi antar fitur sebagai basis rekonstruksi GAN.

2. **[02_Task_Imputation.ipynb](notebooks/02_Task_Imputation.ipynb)**:
   - **Protokol Kontaminasi**: Injeksi MCAR ($10\% - 50\%$) & Outlier sintetis $\pm 5\sigma$ ($0\% - 10\%$).
   - **Formulasi Model & Novelty**: Verifikasi arsitektur GAIN (2018), DMGAN (2025), dan usulan **RO-GAIN** (*Adaptive Huber Loss* + *MAD Inlier-Weighting*).
   - **Sanity Check**: Pengujian forward-backward pass dan akselerasi GPU CUDA (RTX 5050).

3. **[03_Experiment_Scenario.ipynb](notebooks/03_Experiment_Scenario.ipynb)**:
   - **Validasi Ketat**: 5-Fold Stratified Cross-Validation bebas kebocoran data (*data leakage*).
   - **Grid Multi-Skenario**: Eksekusi otomatis Dataset $\times$ Missing Rate $\times$ Outlier Rate $\times$ Multi-Method.
   - **Checkpointing Cerdas (`tracker.py`)**: Otomatis melewati fold yang sudah selesai di `master_experiment_results.csv`.

4. **[04_Result_and_Analysis.ipynb](notebooks/04_Result_and_Analysis.ipynb)**:
   - **Evaluasi Komprehensif**: Pointwise ($RMSE, MAE$), Distribusi (*Wasserstein Distance*), Kovariansi (*Correlation Matrix Shift*), dan Hilir (*Downstream XGBoost AUC/R2*).
   - **Analisis Ketahanan Outlier**: Pembuktian stabilitas kurva RO-GAIN (+1.9% delta) vs MICE (+125.9% lonjakan error).
   - **Uji Signifikansi**: Wilcoxon Signed-Rank Test dan ekspor tabel publikasi format LaTeX/Markdown.

---

## ⚡ 4. Spesifikasi Lingkungan Komputasi

- **Python**: `3.14.5` (Environment: `D:\Experiment\.venv`)
- **PyTorch**: `2.12.0+cu130` (CUDA 13.0)
- **Akselerasi GPU**: NVIDIA GeForce RTX 5050 Laptop GPU
