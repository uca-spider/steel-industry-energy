# Dokumen Desain — Steel Industry Energy: Forecasting & Load Classification

28 Nov 2026 · Status: draf untuk disetujui · Versi live: https://claude.ai/artifact/FbgapoLp2fKBhwwe5CuW8q

## Ringkasan & keputusan

Kita membangun satu repo Python modular berstandar profesional. Isinya dua model dari data energi DAEWOO Steel 2018: forecast konsumsi listrik untuk 1 hari ke depan, dan klasifikasi `Load_Type`. Keduanya dievaluasi tanpa kebocoran data dan selalu dibandingkan dengan baseline yang jujur.

| Keputusan | Pilihan | Status |
| --- | --- | --- |
| Tujuan | Portofolio dengan standar engineering profesional | Diputuskan |
| Task | Forecast `Usage_kWh` + klasifikasi `Load_Type` | Diputuskan |
| Horizon forecast | Day-ahead: 96 nilai per 15 menit untuk hari D, dibuat pukul 23:45 hari D−1 | Diputuskan (konfirmasi 29 Nov 2026) |
| Bentuk hasil | Proyek modular + CLI, ditambah API dan dashboard demo | Diputuskan (API dan dashboard berupa usulan) |
| Demo | Docker lokal **+ hosting gratis** (Streamlit Community Cloud / HF Spaces), setelah M7 | Diputuskan (29 Nov 2026) |
| Bahasa kode, README, commit | Inggris (nama identifier tetap Inggris) | Diputuskan (29 Nov 2026) |
| Deep learning (N-HiTS/TFT) | **Dicoret** dari scope | Diputuskan (29 Nov 2026) |
| Target gate M3 (forecast) | **MAE ≤ 8,24** = 15% di bawah baseline terkuat terukur (9,698), bukan di bawah seasonal naive | Diputuskan (15 Des 2026) |
| Penyimpanan MLflow | SQLite lokal (`mlruns.db`); penyimpanan file `./mlruns` sudah dipensiunkan MLflow | Diputuskan (M2, 14 Des 2026) |
| Target gate M4 (klasifikasi) | **macro-F1 hari menyimpang ≥ 0,35** (dari 0,196), dengan macro-F1 keseluruhan tidak turun di bawah 0,938 | Diputuskan (16 Des 2026) |

"Daily" saya artikan sebagai forecast **day-ahead dengan resolusi 15 menit**, bukan total per hari. Alasannya, total harian hanya menghasilkan 365 baris data, terlalu sedikit untuk melatih dan menguji model secara serius. Total harian tetap dilaporkan sebagai metrik turunan.

## Ruang lingkup

Cakupannya setara pipeline ML produksi skala kecil, tapi tanpa infrastruktur yang hanya masuk akal untuk tim besar.

**Masuk:**

- Pipeline data: unduh dari UCI, validasi skema, data mentah tidak diubah.
- Dua model beserta baseline, backtest harian, dan prediction interval untuk forecast.
- Pencatatan eksperimen (MLflow) dan tuning (Optuna).
- CLI untuk `train`, `evaluate`, dan `predict`.
- REST API untuk prediksi batch dan dashboard demo.
- Tes, CI, Docker, README, serta model card.

**Tidak masuk:**

- Data streaming atau real-time, serta retraining otomatis terjadwal.
- Orkestrator (Airflow, Prefect), Kubernetes, feature store, dan deploy ke cloud berbayar.
- Monitoring drift di produksi. Cukup dijelaskan di README sebagai langkah lanjutan.
- Deep learning (N-HiTS/TFT, paket `darts`). **Dicoret dari scope** (keputusan 29 Nov 2026). LightGBM adalah model tercanggih di proyek ini.

## Definisi masalah & kriteria sukses

Kedua task punya ambang sukses yang dikunci sekarang, sebelum ada model, supaya target tidak digeser setelah melihat hasil.

|  | Task A: Forecast day-ahead | Task B: Klasifikasi `Load_Type` |
| --- | --- | --- |
| Pertanyaan bisnis | Berapa kWh per 15 menit besok, untuk perencanaan produksi dan pembelian listrik? | Di periode beban mana interval ini berada, dan kapan pola harian menyimpang dari jadwal tarif? |
| Input | Semua data s.d. 23:45 hari D−1 + kalender hari D | Kalender + pengukuran elektrikal pada interval yang sama |
| Output | 96 nilai kWh (P50) + interval P10–P90 | Light / Medium / Maximum per interval |
| Metrik utama | MAE (kWh per 15 menit) | Macro-F1 |
| Metrik pendamping | RMSE, WAPE, MAE total harian, coverage interval | Akurasi, F1 per kelas, F1 khusus hari menyimpang |
| Baseline yang harus dikalahkan | Baseline terkuat di validasi, **terukur di M2**: `forecast_average_profile_4w`, MAE 9,698 (bukan seasonal naive seperti dugaan awal) | Baseline terkuat di validasi, **terukur di M2**: `classify_schedule_holidays`, macro-F1 0,938 |
| Ambang sukses | MAE ≥ 15% lebih rendah dari baseline terkuat, yaitu **MAE ≤ 8,24** (diputuskan 15 Des 2026), coverage P10–P90 di 75–85% | **macro-F1 hari menyimpang ≥ 0,35** (diputuskan 16 Des 2026), dengan macro-F1 keseluruhan ≥ 0,938 |

MAPE tidak dipakai. Konsumsi malam hari sekitar 3 kWh per 15 menit, sehingga error persentase membesar tanpa arti.

> **Koreksi pasca-M2 (15 Des 2026).** Dokumen ini semula mengasumsikan baseline forecast terkuat
> adalah seasonal naive (~12,94 MAE menurut prototipe). Setelah baseline diukur sungguhan di M2,
> yang terkuat adalah rata-rata profil 4 minggu per jenis hari: **MAE 9,698** (CI 95% [7,58; 12,01]),
> sementara seasonal naive hanya 11,692. Aturannya tidak berubah — yang dibandingkan tetap baseline
> terkuat (aturan #3) — tapi angkanya jadi jauh lebih berat: target M3 adalah **MAE ≤ 8,24**, bukan
> ~11. Angka beku ada di `reports/baselines_validation.json`.

> **Koreksi gate M4 (16 Des 2026).** Gate semula berbunyi "macro-F1 di atas aturan jadwal + libur".
> Setelah baseline diukur di M2, aturan itu sudah mencapai **macro-F1 0,938** — ruang perbaikannya
> nyaris habis, dan menang tipis di angka itu tidak membuktikan apa pun. Sementara pada **hari
> menyimpang** (hari yang tidak mengikuti jadwal tarif) aturan yang sama hanya dapat **0,196**.
> Di situlah model punya alasan untuk ada: kalender sudah menangani hari normal. Gate dipindahkan ke
> macro-F1 hari menyimpang **≥ 0,35**, dengan syarat macro-F1 keseluruhan tidak turun di bawah 0,938
> supaya perbaikan hari sulit tidak dibayar dengan kemunduran di hari biasa. Subset "hari menyimpang"
> didefinisikan `evaluation/baseline_report.DEVIATING_MASK_SOURCE` dan sudah beku sejak M2.

Angka prototipe hanya jadi acuan kasar, bukan target. Prototipe mendapat MAE baseline mingguan 12,94 vs LightGBM 10,22 untuk forecast, dan akurasi 0,943 (aturan jadwal) vs 0,956 (LightGBM) untuk klasifikasi. Konfigurasi prototipe dipilih langsung dari data uji, jadi angkanya optimis.

Framing Task B sengaja jujur: label ini sebagian besar mengikuti jadwal tarif. Nilai tambah model terletak pada **mendeteksi hari yang menyimpang dari jadwal**, misalnya libur atau hari tidak berproduksi. Varian B2 memprediksi `Load_Type` hari esok hanya dari kalender + kalender libur, dan berguna untuk perencanaan tarif.

## Kontrak data

Data mentah diambil dari UCI dan tidak pernah diubah. Setiap kolom punya aturan pemakaian yang ditegakkan lewat kode dan tes, tidak hanya lewat kesepakatan.

**Sumber:** UCI Machine Learning Repository, dataset id 851 (DOI 10.24432/C52G8C), diunduh lewat `ucimlrepo`. Hash SHA-256 file dicatat di `data/raw/MANIFEST`. Mirror lain boleh dipakai hanya kalau hash-nya cocok.

**Validasi skema** (pandera, gagal = pipeline berhenti):

- Tepat 35.040 baris, timestamp unik, interval 15 menit tanpa celah.
- Nilai kWh dan kVarh ≥ 0, power factor 0–100, `Load_Type` hanya berisi 3 kelas.
- `WeekStatus` konsisten dengan `Day_of_week`, dan `NSM` konsisten dengan jam pada timestamp.
- Konvensi timestamp (sudah dicek): timestamp menandai akhir interval. Baris 00:00 di file bertanggal hari yang sama, padahal sebenarnya 24:00, jadi harus digeser +1 hari. Kalau tidak, semua fitur harian bergeser. Detail di `CLAUDE.md`.

**Aturan pemakaian kolom:**

| Kolom | Task A: Forecast | Task B: Klasifikasi | Alasan |
| --- | --- | --- | --- |
| `Usage_kWh` | Target; hanya lag ≤ waktu forecast | Boleh (nilai saat itu) | Diukur bersamaan dengan label |
| kVarh lagging/leading | Hanya lag ≤ waktu forecast | Boleh | Bersama PF, kWh bisa dihitung persis |
| Power factor lagging/leading | Hanya lag ≤ waktu forecast | Boleh | Idem |
| `CO2(tCO2)` | Dilarang | Dilarang | Hanya kWh × faktor emisi, dibulatkan |
| `NSM`, `Day_of_week`, `WeekStatus` | Boleh | Boleh | Kalender, sudah diketahui sebelumnya |
| `Load_Type` | Hanya periode tarif hasil aturan dari data latih | Target | Label aktual hari D belum diketahui saat forecast |

**Data tambahan:** kalender libur nasional Korea 2018 (paket `holidays`) dan tabel periode tarif yang diturunkan dari data latih. Keduanya disimpan sebagai file versi tetap di `data/external/`.

## Desain evaluasi

Data uji (Okt–Des) dikunci dan hanya dibuka **sekali**, lewat perintah `evaluate --final`. Semua pemilihan model dan tuning hanya memakai data sampai September.

| Bagian | Periode | Hari | Dipakai untuk |
| --- | --- | --- | --- |
| Latih | 1 Jan – 31 Agu 2018 | 243 | Fitting dan validasi silang |
| Validasi | 1 – 30 Sep 2018 | 30 | Pemilihan model dan tuning |
| Uji | 1 Okt – 31 Des 2018 | 92 | Laporan akhir, dijalankan sekali |

Untuk evaluasi akhir, model dilatih ulang pada Jan–Sep dengan konfigurasi yang sudah dipilih, lalu diuji pada Okt–Des.

**Backtest forecast (rolling origin):** setiap hari di periode validasi dan uji menjadi satu waktu forecast. Model memprediksi 96 interval hari itu hanya dari data sampai pukul 23:45 hari sebelumnya. Hasilnya 92 forecast independen di data uji. Validasi silang di data latih memakai expanding window dengan 4 fold, masing-masing 2 minggu.

**Baseline:**

| Task | Baseline | Definisi |
| --- | --- | --- |
| A | Kemarin | Nilai slot yang sama, hari D−1 |
| A | Minggu lalu | Nilai slot yang sama, hari D−7 |
| A | Profil rata-rata | Rata-rata slot yang sama per jenis hari, 4 minggu terakhir |
| B | Kelas mayoritas | Selalu Light_Load |
| B | Aturan jadwal | Modus label per musim × jenis hari × slot, dari data latih |
| B | Aturan jadwal + libur | Seperti di atas, dengan hari libur diperlakukan seperti hari Minggu |

**Uji statistik:** interval kepercayaan 95% dengan block bootstrap per hari (blok = 1 hari, untuk menjaga autokorelasi). Perbandingan forecast memakai uji Diebold–Mariano pada error harian.

**Analisis kesalahan wajib:** error per slot jam, per hari dalam seminggu, hari libur vs hari kerja, serta 10 hari terburuk beserta penjelasannya.

## Fitur & model

Model dibangun bertahap dari yang paling sederhana. Model yang lebih kompleks hanya dipertahankan kalau mengalahkan model sebelumnya di validasi.

**Fitur Task A** (semua berpatokan pada waktu forecast pukul 23:45 hari D−1):

- Kalender hari D: slot 15 menit (0–95), hari dalam seminggu, libur, musim tarif, periode tarif hasil aturan.
- Lag per slot: nilai slot yang sama pada D−1, D−2, D−7, dan D−14.
- Agregat harian D−1 dan D−7: total, puncak, jam mulai produksi, flag hari berproduksi.
- Agregat elektrikal D−1: rata-rata PF dan kVarh. Ini aman karena seluruhnya sudah terjadi sebelum waktu forecast.

Strateginya **direct, satu model global**: satu baris per interval target, dengan slot sebagai fitur. Semua fitur sudah diketahui pada waktu forecast, sehingga tidak ada rekursi dan error tidak menumpuk antar-horizon.

**Fitur Task B:** kalender + libur (B2, day-ahead), lalu ditambah pengukuran elektrikal pada interval yang sama (B1). Ablasi kelompok fitur dilaporkan supaya kontribusi masing-masing terlihat.

**Tangga model:**

| Tahap | Task A | Task B |
| --- | --- | --- |
| 0 | Baseline (lihat Desain evaluasi) | Aturan jadwal (+ libur) |
| 1 | Ridge dengan one-hot slot × jenis hari | Regresi logistik |
| 2 | LightGBM loss L1 | LightGBM |
| 3 | LightGBM kuantil P10/P50/P90 | Aturan jadwal + koreksi ML untuk hari menyimpang |
| 4 | Model dua tahap: P(hari berproduksi) × profil beban | — |

Model dua tahap ini menargetkan sumber error terbesar di prototipe: model salah menebak apakah besok pabrik beroperasi. Contohnya Minggu 11 Nov 2018.

**Tuning:** Optuna dengan TPE, maksimal 50 trial per model. Objektifnya rata-rata metrik di fold validasi silang. Seed tetap dan seluruh trial dicatat di MLflow.

**Interpretasi:** SHAP untuk model final, ditambah plot profil aktual vs prediksi untuk hari-hari terbaik dan terburuk.

## Arsitektur sistem & struktur repo

Training dan serving memakai modul fitur yang **sama persis**, sehingga tidak ada perbedaan perlakuan data antara saat melatih dan saat memprediksi (training–serving skew).

```mermaid
flowchart TB
  subgraph Data
    A[Sumber UCI<br/>data/raw + SHA-256] --> B[Validasi skema<br/>pandera] --> C[Pembangun fitur<br/>sama untuk latih & serving]
  end
  subgraph Training["Training & evaluasi"]
    D[Latih & tuning<br/>LightGBM, Optuna] --> E[Evaluasi & backtest<br/>uji dibuka sekali] --> F[(MLflow<br/>run, metrik, artefak)]
  end
  subgraph Serving
    G[CLI<br/>steel predict]
    H[REST API<br/>FastAPI]
    I[Dashboard<br/>Streamlit]
  end
  C --> D
  F --> G & H & I
```

Alurnya searah: data mentah divalidasi, diubah menjadi fitur, lalu dilatih dan dievaluasi. CLI, API, dan dashboard hanya membaca model yang sudah tercatat di MLflow.

```text
steel-energy/
├── configs/            # data.yaml, split.yaml, forecast.yaml, classify.yaml
├── data/
│   ├── raw/            # dari UCI, tidak pernah diubah + MANIFEST (hash)
│   ├── external/       # kalender libur, tabel periode tarif
│   └── processed/      # parquet hasil validasi
├── src/steel_energy/
│   ├── data/           # ingest.py, schema.py (pandera)
│   ├── features/       # calendar.py, lags.py, build.py
│   ├── models/         # baselines.py, forecast.py, classify.py
│   ├── evaluation/     # splits.py, backtest.py, metrics.py, stats.py
│   ├── serving/        # api.py (FastAPI), schemas.py
│   └── cli.py          # Typer: ingest, train, evaluate, predict
├── app/                # dashboard Streamlit
├── notebooks/          # 00_prototype (referensi), 01_eda, 02_error_analysis
├── tests/              # unit, integrasi, anti-kebocoran
├── reports/            # figur, tabel, final/ (hasil uji)
├── docs/               # model card, dokumen desain ini
├── Dockerfile, docker-compose.yml, Makefile
├── pyproject.toml, uv.lock
└── README.md
```

Notebook hanya untuk eksplorasi dan presentasi. Semua logika inti ada di `src/`, supaya bisa dites dan dipakai ulang oleh CLI, API, dan dashboard.

## Tech stack & praktik engineering

Semua alatnya gratis dan berjalan lokal. Setiap pilihan punya satu alasan yang bisa dijelaskan di wawancara.

| Area | Alat | Alasan |
| --- | --- | --- |
| Bahasa & dependensi | Python 3.11, `uv` + lockfile | Instalasi cepat dan bisa direproduksi persis |
| Data & validasi | pandas, pandera | Skema data sebagai kode, gagal lebih awal |
| Konfigurasi | YAML + pydantic-settings | Satu sumber kebenaran untuk split, fitur, dan model; tervalidasi tipe |
| Model | scikit-learn, LightGBM | Kuat untuk data tabular, cepat, didukung SHAP |
| Tuning | Optuna | Pencarian TPE dan pruning, terintegrasi dengan MLflow |
| Pencatatan eksperimen | MLflow (SQLite lokal, `mlruns.db`) | Parameter, metrik, artefak, dan git commit per run. MLflow sudah mempensiunkan penyimpanan file `./mlruns`, jadi backend lokalnya SQLite (diputuskan di M2) |
| Interpretasi | SHAP | Penjelasan per fitur dan per prediksi |
| CLI | Typer | `steel train`, `steel evaluate`, `steel predict` |
| API | FastAPI + uvicorn | Endpoint `/forecast` dan `/classify` dengan skema pydantic |
| Dashboard | Streamlit | Demo visual forecast dan error, mudah di-hosting gratis |
| Kualitas kode | ruff, mypy, pre-commit | Lint, format, dan cek tipe sebelum commit |
| Tes | pytest | Unit, integrasi, dan tes anti-kebocoran |
| CI | GitHub Actions | Lint + tes + smoke training pada sampel kecil di setiap push |
| Paket & jalankan | Docker multi-stage, Makefile | Satu perintah untuk menjalankan semuanya |

**Praktik wajib:**

- **Reproduksibilitas:** seed tetap, lockfile, hash data, dan git commit tercatat di setiap run MLflow.
- **Tes anti-kebocoran:** untuk setiap baris fitur Task A, tes memastikan tidak ada timestamp sumber yang lewat dari waktu forecast. Ini tes paling penting di repo.
- **Data uji terkunci:** `evaluate --final` menulis hasil ke `reports/final/` dan menolak dijalankan ulang tanpa flag `--force`.
- **Dokumentasi:** README dengan tabel hasil yang dibuat otomatis dari MLflow, model card per model, dan sitasi dataset.

## Rencana kerja per milestone

Ada delapan milestone berurutan. Masing-masing ditutup oleh gate yang bisa diperiksa, dan kita tidak lanjut sebelum gate-nya lolos. Perkiraan hari kerja di bawah masih kasar.

1. **M0: Kerangka repo** (½ hari). Struktur folder, `uv`, ruff/mypy/pre-commit, CI kosong yang hijau.
   - Gate: `make check` lolos di CI.
2. **M1: Lapisan data** (1 hari). Unduh dari UCI, manifest hash, skema pandera, kalender libur, koreksi timestamp 00:00.
   - Gate: validasi lolos dan konvensi timestamp terkunci oleh tes.
3. **M2: Harness evaluasi + baseline** (1 hari). Split, backtest rolling origin, metrik, bootstrap, dan semua baseline.
   - Gate: angka baseline di validasi tercatat di MLflow dan dibekukan.
4. **M3: Model forecast** (2–3 hari). Fitur, tes anti-kebocoran, tangga model tahap 1–4, tuning.
   - Gate: MAE validasi minimal 15% di bawah baseline terkuat, yaitu MAE ≤ 8,24 (lihat koreksi pasca-M2).
5. **M4: Model klasifikasi** (1–2 hari). B1 dan B2, ablasi fitur, analisis hari menyimpang.
   - Gate: **macro-F1 hari menyimpang ≥ 0,35** (baseline 0,196), dan macro-F1 keseluruhan tidak turun di bawah 0,938 — lihat "Koreksi gate M4".
6. **M5: Evaluasi final** (1 hari). Latih ulang pada Jan–Sep, buka data uji sekali, analisis kesalahan, SHAP, model card.
   - Gate: `reports/final/` lengkap dan hasilnya dilaporkan apa adanya.
7. **M6: Serving** (1–2 hari). CLI `predict`, FastAPI, dashboard Streamlit, Docker.
   - Gate: `docker compose up` menjalankan API dan dashboard dari repo bersih.
8. **M7: Finishing portofolio** (1 hari). README, tabel hasil otomatis, diagram, GIF demo, sitasi.
   - Gate: orang lain bisa mereproduksi hasil dengan 3 perintah.

Total sekitar 9–12 hari kerja. Hosting gratis (Streamlit Community Cloud / HF Spaces) dikerjakan setelah M7. Deep learning dicoret dari scope.

## Risiko & pertanyaan terbuka

Risiko terbesar adalah keterbatasan data: hanya ada satu tahun dan satu pabrik. Ini dimitigasi dengan desain evaluasi dan ditulis terang-terangan di README.

| Risiko | Dampak | Mitigasi |
| --- | --- | --- |
| Data hanya 1 tahun | Musiman tahunan tidak bisa dipelajari; pola musim dingin Okt–Des hanya pernah dilihat dari Jan–Feb | Fitur musim tarif eksplisit; keterbatasan ditulis di model card |
| Hari tidak berproduksi yang tak terduga | Mendominasi error forecast dan klasifikasi | Kalender libur, model dua tahap, analisis 10 hari terburuk |
| Overfitting ke data validasi karena tuning berulang | Skor uji turun dari validasi | Trial dibatasi 50, data uji dibuka sekali, selisih validasi–uji dilaporkan |
| Konvensi timestamp salah | Fitur harian bergeser satu hari | Sudah teridentifikasi; dikunci dengan tes di M1 |
| Scope creep | Proyek tidak pernah selesai | Ruang lingkup tertulis; pekerjaan tambahan (mis. hosting gratis) baru setelah M7 |

**Keputusan pra-M0 (terjawab 29 Nov 2026):**

- [x] Horizon: **day-ahead per 15 menit** (96 nilai/hari). Asumsi dikonfirmasi; total harian hanya metrik turunan.
- [x] Demo: **Docker lokal + hosting gratis** (Streamlit Community Cloud / HF Spaces), dikerjakan setelah M7.
- [x] Bahasa kode, README, dan commit: **Inggris**. Nama identifier tetap Inggris.
- [x] Deep learning (N-HiTS/TFT): **dicoret** dari scope.

## Sitasi dataset

V E, S., Shin, C., & Cho, Y. (2021). *Steel Industry Energy Consumption* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52G8C
