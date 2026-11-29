# Temuan prototipe (28 Nov 2026)

Sumber: `notebooks/00_prototype.ipynb`, dijalankan pada CSV mirror (35.040 baris, 11 kolom).
Split prototipe: latih Jan–Sep, uji Okt–Des. **Desain final memakai Jan–Agu / Sep / Okt–Des.**
Angka di sini hanya acuan kasar, bukan target, dan tidak boleh dikutip sebagai hasil akhir.

## 1. `Load_Type` ≈ jadwal tarif time-of-use

- 00:00–08:59 selalu Light. Pola siang/sore untuk Nov–Feb berbeda dengan Mar–Okt. Hari Minggu hampir seluruhnya Light.
- Akurasi maksimum kalau hanya mengetahui (musim, Minggu atau bukan, NSM) = 0,930 pada seluruh data.
- Kesalahan aturan pada periode uji terkumpul di hari tertentu, masing-masing tepat 56 interval (jam 09–23):
  4 & 18 Nov, 24 Nov, 15, 16, 22, 25, 29, 31 Des 2018. Kebanyakan Sabtu/Minggu, ditambah 25 dan 31 Des.

| Model (uji Okt–Des) | Akurasi | Macro-F1 |
|---|---|---|
| Kelas mayoritas | 0,518 | 0,228 |
| Aturan jadwal (musim × Minggu × NSM) | 0,943 | 0,943 |
| LightGBM, fitur waktu | 0,943 | 0,943 |
| LightGBM, waktu + elektrikal | 0,956 | 0,953 |
| Random Forest, **split acak** (menyesatkan) | 0,985 | — |

Catatan: fitur `month` merusak model berbasis pohon pada split waktu (bulan 10–12 tidak ada di data latih).
Gunakan flag musim (`winter` = Nov–Feb).

## 2. Kebocoran fisik pada `Usage_kWh`

- PF lagging = kWh / √(kWh² + kVarh_lag²) × 100. Selisih hasil hitung vs kolom: rata-rata 0,002, maks 0,005 (pembulatan).
  Artinya kWh bisa dihitung persis dari PF + kVarh pada interval yang sama.
- Korelasi kWh vs CO2 = 0,988 (CO2 = kWh × faktor, dibulatkan 2 desimal).
- LightGBM dengan fitur-fitur tersebut: R² 0,999 pada uji. Ini kebocoran, bukan kemampuan memprediksi.

## 3. Forecast (uji Okt–Des, MAE dalam kWh per 15 menit)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Kemarin (lag 96) | 15,64 | 28,72 | 0,192 |
| Minggu lalu (lag 672) | 12,94 | 24,77 | 0,399 |
| LightGBM day-ahead (L1, num_leaves=15, min_child_samples=100) | 10,22 | 19,24 | 0,637 |
| Persistence 15 menit (referensi saja, di luar scope) | 5,86 | 12,90 | 0,837 |
| LightGBM 15 menit (referensi saja) | 4,50 | 9,18 | 0,917 |

- Konfigurasi day-ahead dipilih dengan membandingkan beberapa varian **pada data uji**, jadi optimis.
  Inilah alasan desain final memakai bulan validasi terpisah.
- Fitur day-ahead prototipe: NSM, sin/cos jam, dow, is_sunday, is_weekend, winter, lag 96/192/288/672/1344,
  rata-rata 24 jam yang berakhir 1 hari lalu, dan rata-rata 24 jam yang berakhir 1 minggu lalu.
  Lag per baris (`shift(k)`) aman untuk k ≥ 96, tetapi **tidak** dipatok ke 23:45 D−1. Desain final mematok semua fitur ke waktu forecast.
- Error terbesar: menebak apakah besok hari berproduksi (contoh: memprediksi produksi pada Minggu 11 Nov 2018).

## 4. Bug yang diketahui di prototipe

- **Timestamp 00:00** (lihat `CLAUDE.md` → Data): baris `dd/mm/yyyy 00:00` sebenarnya 24:00 hari itu. Prototipe
  mengurutkan berdasarkan string tanggal hasil parse, sehingga baris itu pindah ke awal hari. Lag dan agregat
  di sekitar tengah malam sedikit salah. Dampaknya pada angka di atas diperkirakan kecil (baris malam ~3 kWh),
  tapi tetap harus diperbaiki.
- Konfigurasi forecast dipilih dari data uji (lihat bagian 3).
