# CLAUDE.md — steel-energy

Proyek portofolio skala profesional: forecast konsumsi listrik **day-ahead** dan klasifikasi `Load_Type`
untuk data DAEWOO Steel 2018 (UCI id 851, DOI 10.24432/C52G8C).

**Sumber kebenaran desain: `docs/design.md`.** Baca seluruhnya sebelum menulis kode. Kalau ada konflik
antara permintaan dan dokumen desain, tanyakan ke user, jangan memutuskan diam-diam.
Temuan dan angka prototipe ada di `docs/prototype_findings.md`.

## Status saat serah terima

- Desain disetujui sebagai draf. Belum ada kode produksi.
- `notebooks/00_prototype.ipynb` hanya **referensi eksplorasi**. Jangan menyalin logikanya ke `src/` begitu saja:
  konfigurasi forecast-nya dipilih langsung dari data uji.
- Milestone berikutnya: **M0 (kerangka repo)**. Rencana detail ada di `docs/plan_m0.md`.
- 4 pertanyaan terbuka pra-M0 sudah dijawab (29 Nov 2026) dan tercatat di tabel keputusan `docs/design.md`:
  horizon = day-ahead per 15 menit; demo = Docker lokal + hosting gratis; bahasa = Inggris; deep learning = dicoret.
- **Fase perencanaan masih berjalan. Jangan menulis kode atau file konfigurasi** sampai user secara eksplisit
  bilang "mulai M0". Sampai saat itu, hanya dokumen di `docs/` dan `CLAUDE.md` yang boleh diubah.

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
- Commit kecil dengan pesan Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`).
- Jalankan `make check` (ruff + mypy + pytest) sebelum menyatakan pekerjaan selesai.
- Setiap run eksperimen tercatat di MLflow (param, metrik, seed, git commit, hash data). Seed default = 42.
- Jangan menambah dependensi di luar tech stack di `docs/design.md` tanpa bertanya.

## Perintah (target setelah M0)

```bash
uv sync                       # instal dependensi dari lockfile
make check                    # lint + type check + tes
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
