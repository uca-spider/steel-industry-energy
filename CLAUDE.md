# CLAUDE.md — steel-energy

Proyek portofolio skala profesional: forecast konsumsi listrik **day-ahead** dan klasifikasi `Load_Type`
untuk data DAEWOO Steel 2018 (UCI id 851, DOI 10.24432/C52G8C).

**Sumber kebenaran desain: `docs/design.md`.** Baca seluruhnya sebelum menulis kode. Kalau ada konflik
antara permintaan dan dokumen desain, tanyakan ke user, jangan memutuskan diam-diam.
Temuan dan angka prototipe ada di `docs/prototype_findings.md`.

## Status

*Terakhir diperbarui: 17 Des 2026, setelah M4 di-merge (PR #7, `2813cf9`).*

- **Selesai dan ada di `main`:** M0 (kerangka repo), M1 (data layer), M2 (evaluation harness),
  M3 (fitur + tangga model forecast), M4 (model klasifikasi `Load_Type`).
- **Milestone berikutnya: M5** — retrain final + evaluasi pada data uji + model card.
  Rencana M0–M4 ada di `docs/plan_m0.md` … `docs/plan_m4.md`; rencana M5 belum ditulis.
- `notebooks/00_prototype.ipynb` hanya **referensi eksplorasi**. Jangan menyalin logikanya ke `src/` begitu saja:
  konfigurasi forecast-nya dipilih langsung dari data uji.
- **Baseline validasi dibekukan** di `reports/baselines_validation.json`, dijaga
  `tests/test_frozen_baselines.py`. Terkuat: forecast `average_profile_4w` MAE 9,698;
  klasifikasi `schedule_holidays` macro-F1 0,938.
- **Hasil M3 dibekukan** di `reports/forecast_validation.json` (+ `forecast_error_analysis.json`
  dan dua PNG chart). **Gate M3 TIDAK tercapai:** terbaik `stage3_lgbm_quantile` MAE **8,817**
  lawan target 8,24. Target tidak digeser (aturan 7); README menulis angka sebenarnya.
  - Unggul 9,1% atas baseline **tidak signifikan**: Diebold–Mariano p = 0,399.
  - Coverage P10–P90 = **0,629**, di luar pita 0,75–0,85. Cacat kalibrasi nyata (sintetis 0,628),
    dikunci `xfail(strict=True)` di `tests/test_forecast_lgbm.py`.
  - Stage 1 (ridge) dan stage 4 (two-stage) **dicoret** oleh aturan 3.
  - Error terpusat: 5 hari Chuseok (23–27 Sep) = 16,7% baris tapi 24,8% total error absolut;
    tanpa hari itu MAE 7,958 (di bawah gate).
- **Hasil M4 dibekukan** di `reports/classify_validation.json` dan `reports/classify_ablation.json`.
  **Gate M4 tercapai:** terbaik `B1_stage1_logreg` macro-F1 hari menyimpang **0,706** lawan target 0,35,
  macro-F1 keseluruhan 0,952 (di atas lantai 0,938). Dua catatan wajib ikut angkanya:
  - **Varian day-ahead (B2) TIDAK lolos.** B2 = kalender saja, satu-satunya yang bisa jalan di 23:45 H−1.
    Skor hari menyimpang tertingginya dari `B2_stage3_corrected` (1,000) tapi macro-F1 keseluruhannya
    0,819, di bawah lantai. `day_ahead_gate_met: no`. Untuk use case perencanaan tarif, M4 belum lolos.
  - **Subset-nya tipis: 3 hari / 288 baris** (2 Sep, 9 Sep, 22 Sep). Tidak ada satu pun stage yang
    CI 95%-nya mengecualikan kegagalan mencapai 0,35 (batas bawah 0,196–0,333). Cross-check
    expanding-window pada stage yang dimahkotai: mean 0,660, **SD 0,209**.
  - Mask hari menyimpang dihitung dari **aturan** jadwal + libur, bukan dari prediksi model.
  - Sisa error terpusat di `Medium_Load → Light_Load` (44 baris). Stage terbaik juga merusak
    12 hari biasa / 74 baris, terburuk 23 Sep (34 salah) — Chuseok lagi, sama seperti M3.
  - Ablasi (stage-2 LightGBM): di B1 blok kalender menentukan (−0,250), elektrikal −0,051, tapi
    `tariff_period` (+0,008) dan `is_holiday` (+0,003) justru **merugikan** — dibuang malah naik.
- **Catatan untuk M5:** ridge kalah di MAE tapi menang di `daily_total_mae` (516,7 vs 653,5) dan RMSE.
  Kalau use case-nya pembelian energi harian, peringkat model berbalik. Putuskan sebelum retrain M5.
- Keputusan pra-M0 (29 Nov 2026) tercatat di tabel keputusan `docs/design.md`: horizon = day-ahead per
  15 menit; demo = Docker lokal + hosting gratis; bahasa = Inggris; deep learning = dicoret.
- Satu milestone per sesi/PR. **Jangan mulai M5 sebelum user bilang mulai.**

## Aturan yang tidak boleh dilanggar

1. **Data uji terkunci.** Periode uji = 1 Okt – 31 Des 2018. Tidak dipakai untuk EDA lanjutan, pemilihan model,
   tuning, atau threshold. Hanya dibaca oleh `steel evaluate --final`, yang menolak jalan ulang tanpa `--force`.
   Latih = Jan–Agu, validasi = Sep.
2. **Anti-kebocoran Task A (forecast).** Waktu forecast = 23:45 hari D−1. Setiap fitur untuk hari D hanya boleh
   memakai data dengan timestamp ≤ waktu forecast. Kolom kVarh, power factor, dan `Usage_kWh` hanya boleh sebagai lag.
   `CO2(tCO2)` dilarang di kedua task. `Load_Type` aktual dilarang sebagai fitur forecast (pakai periode tarif hasil aturan).
   Wajib ada tes `tests/test_no_leakage.py` yang memverifikasi ini per baris.
3. **Selalu ada baseline.** Setiap model baru dibandingkan dengan baseline terkuat pada split yang sama.
   Model yang tidak mengalahkan tahap sebelumnya di validasi tidak dipertahankan.
4. **Data mentah tidak diubah.** `data/raw/` hanya ditulis oleh `steel ingest`, dengan cek SHA-256 di `data/raw/MANIFEST`.
5. **Logika inti hanya di `src/steel_energy/`.** Notebook untuk eksplorasi dan presentasi saja.
6. **Satu pembangun fitur** (`src/steel_energy/features/build.py`) dipakai training dan serving.
7. **Laporkan apa adanya.** Kalau ambang sukses tidak tercapai, tulis begitu di README dan model card.

## Cara kerja

- Kerjakan **satu milestone per sesi/PR**, urut M0 → M7. Di akhir milestone, tunjukkan bukti gate-nya lolos
  (output perintah, angka), lalu berhenti dan minta persetujuan sebelum lanjut.
- Commit kecil, pesannya **satu baris saja** dengan prefix Conventional Commits
  (`feat:`, `fix:`, `test:`, `docs:`, `chore:`). Tanpa body, tanpa baris atribusi.
- Jalankan `make check` (ruff + ruff format + mypy + pytest offline) sebelum menyatakan pekerjaan selesai.
  **`make` belum tentu ada di Windows.** Kalau `make` tidak terpasang, jalankan empat perintah ini,
  dan semuanya harus hijau:
  ```bash
  uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest -m "not integration"
  ```
- `make check` sengaja **tidak** menjalankan tes bertanda `integration` (yang mengunduh dari UCI), supaya
  gate tidak bergantung pada jaringan. Tes itu jalan lewat `make test-integration`, dan di CI lewat
  workflow `Integration` (terjadwal mingguan + manual).
- Setiap run eksperimen tercatat di MLflow (param, metrik, seed, git commit, hash data). Seed default = 42.
- Jangan menambah dependensi di luar tech stack di `docs/design.md` tanpa bertanya.

## Perintah (target setelah M0)

```bash
uv sync                       # instal dependensi dari lockfile
make check                    # lint + format + type check + tes offline
make test-integration         # tes yang mengunduh dari UCI (butuh jaringan)
uv run steel ingest           # unduh dari UCI, validasi, tulis parquet
uv run steel train forecast   # / classify
uv run steel evaluate         # pada validasi
uv run steel evaluate --final # SEKALI, di M5
uv run mlflow ui --backend-store-uri sqlite:///mlruns.db   # lihat eksperimen
```

## Data

- Sumber utama: `ucimlrepo.fetch_ucirepo(id=851)` atau unduh zip dari halaman UCI dataset 851.
- Mirror cadangan (hanya kalau UCI tidak bisa diakses):
  `https://raw.githubusercontent.com/Hokfu/Energy-Consumption-Model/main/Steel_industry_data.csv`
  SHA-256 mirror: `22b56aec08df4d0d2a4e18203e86c680b414c7aa46b3bbde5030e9db625f51cb`.
  Bandingkan dengan file UCI. Kalau berbeda, UCI yang menang.
- CSV memakai BOM (`encoding='utf-8-sig'`), format tanggal `%d/%m/%Y %H:%M`.
- **Konvensi timestamp (sudah dicek, wajib ditangani di M1):** timestamp = **akhir interval** 15 menit.
  Di file, tiap hari berurutan 00:15 … 23:45, lalu baris `00:00` **dengan tanggal yang sama**
  (contoh: baris 97 = `01/01/2018 00:00`, muncul tepat setelah `01/01/2018 23:45`, dengan `Day_of_week=Monday`
  dan NSM=0). Baris terakhir file adalah `31/12/2018 00:00`. Jadi baris `00:00` sebenarnya **24:00 hari itu**
  (= 00:00 hari berikutnya), dan secara operasional tetap milik hari yang tertulis.
  Perlakuan yang benar: geser baris `00:00` sebesar +1 hari → rentang menjadi 2018-01-01 00:15 s.d. 2019-01-01 00:00,
  dan tetapkan "hari operasional" = tanggal (timestamp − 15 menit). Slot 0–95 dihitung dari awal interval.
  Prototipe **tidak** melakukan ini: `sort_values('date')` memindahkan baris 00:00 ke awal hari yang salah.
  Buat tes yang mengunci perilaku ini.
