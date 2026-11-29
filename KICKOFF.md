# Prompt pembuka untuk Claude Code

Salin teks di bawah garis ke sesi Claude Code pertama, dijalankan dari folder `steel-energy/`.
Sebaiknya aktifkan **plan mode** (Shift+Tab) supaya Claude Code menyusun rencana dulu sebelum menulis file.

---

Kita melanjutkan proyek portofolio yang desainnya sudah selesai. Belum ada kode produksi.

1. Baca dulu `CLAUDE.md`, `docs/design.md`, dan `docs/prototype_findings.md` sampai habis. `notebooks/00_prototype.ipynb` hanya referensi; jangan menyalin logikanya.
2. Ringkas pemahamanmu dalam maksimal 10 poin: tujuan, dua task, aturan anti-kebocoran, split data, dan konvensi timestamp 00:00. Tujuannya supaya aku bisa mengoreksi salah paham sebelum mulai.
3. Ajukan 4 pertanyaan terbuka di `CLAUDE.md` kepadaku. Setelah kujawab, perbarui tabel keputusan di `docs/design.md` dan hapus bagian "Pertanyaan terbuka" dari `CLAUDE.md`.
4. Susun rencana **M0 saja** (kerangka repo): daftar file yang akan dibuat, isi `pyproject.toml` (dependensi sesuai tech stack), target `Makefile`, konfigurasi ruff/mypy/pre-commit, dan workflow GitHub Actions. Tulis rencananya di `docs/plan_m0.md`.
5. **Jangan membuat atau mengubah kode, konfigurasi, atau file proyek lain di sesi ini.** Yang boleh ditulis hanya `docs/plan_m0.md`, `docs/design.md` (tabel keputusan), dan `CLAUDE.md`. Implementasi M0 baru dimulai kalau aku bilang "mulai M0".
