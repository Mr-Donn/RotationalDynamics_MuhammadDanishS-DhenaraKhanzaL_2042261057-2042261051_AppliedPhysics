# Simulasi dinamika rotasi fidget spinner: pengaruh panjang lengan terhadap waktu putar

Paket ini menyertai laporan `laporan.tex`.

## Isi folder
- `simulasi_spinner.py`  program utama (satu berkas)
- `laporan.tex`          laporan (kelas IEEEtran, bahasa Indonesia)
- `hasil/`               tabel CSV dan `ringkasan.json` (dibuat oleh program)
- `gambar/`              gambar1 sampai gambar6 (PNG, dibuat oleh program)

## Cara menjalankan
1. Pasang Python 3 dan pustaka: `pip install numpy matplotlib`
2. Jalankan: `python simulasi_spinner.py`
3. Program mencetak hasil sembilan uji verifikasi, lalu menulis ulang `hasil/` dan `gambar/`.

Hasil dapat diulang karena tidak ada bilangan acak. Waktu jalan sekitar beberapa detik.

## Mengubah parameter
Ubah hanya blok `PARAM` di bagian atas `simulasi_spinner.py`:
`r_cm` (panjang lengan), `tau_variasi` (torsi gesek), `c_variasi` (hambatan udara),
`m_beban`, `I0`, `omega0`, `dt`, dan lainnya. Setiap parameter diberi komentar asal dan satuannya.

## Struktur program
1. `PARAM`  parameter
2. Fungsi model: `inersia`, `analitik` (solusi tertutup), `simulasi` (Euler), `ketidakpastian_I`
3. `hitung_semua`  variasi, verifikasi V1 sampai V7, instrumentasi
4. `simpan_hasil`  menulis CSV dan JSON
5. Fungsi gambar dan `simpan_gambar`
6. `main`

## Catatan penting
- Tidak ada data eksperimen dan tidak ada data acak. Semua parameter adalah asumsi (lihat Tabel I laporan).
- Setelah eksperimen dilakukan, ganti asumsi dengan nilai terukur: I dari video Tracker, tau = I*omega0/t_s.
- Laporan memakai `\documentclass[conference]{IEEEtran}`. Kompilasi di Overleaf, atau di komputer dengan IEEEtran terpasang:
  `pdflatex laporan.tex` (dua kali). Folder `gambar/` harus berada di samping `laporan.tex`.

## Kontribusi anggota (isi sebelum dikumpulkan)
| Anggota | Bagian yang dikerjakan |
|---|---|
| Muhammad Danish Safaraz | (Analisis Konsep Fisika & Python) |
| Dhenara Khanza Laudya | (Menyusun Laporan LaTex, Memahami Konsep Fisika)
