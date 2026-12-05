# Serah terima Soal 2A ke Soal 2B

Implementasi: `code/models.py`. Antarmuka skeleton tidak berubah.

```python
from data import T_TRAIN, Z_TRAIN, T_TEST
from models import fit_poly, fit_linear_spline, fit_natural_cubic_spline

model = fit_poly(T_TRAIN, Z_TRAIN, 4)
predictions = model.eval(T_TEST)
coefficients = model.coef
```

- `fit_poly(t, z, d)`: tepat 10 titik, derajat integer 2..9. Nama model
  `poly_d2` sampai `poly_d9`; `coef.shape == (d+1,)`.
  `coef[k]` mengalikan **x^k**, dengan **x = 2t/9 - 1**, bukan t^k.
  Titik dipilih dengan `(18*j+d)//(2*d)`, ekuivalen persis dengan aturan soal.
- `fit_linear_spline(t, z)`: nama `linear_spline`,
  `coef.shape == (n-1, 2)`; baris i adalah `[a_i, b_i]`.
- `fit_natural_cubic_spline(t, z)`: nama `natural_cubic_spline`,
  `coef.shape == (n-1, 4)`; baris i adalah `[a_i, b_i, c_i, d_i]`.
  Sistem tridiagonal natural ala Sauer diselesaikan dengan sweep Thomas.
  **c_i adalah setengah turunan kedua**, bukan turunan kedua langsung.
- Kedua spline memakai koordinat lokal `u=t-t_i`. Simpul interior memakai
  segmen kanan, titik terakhir memakai segmen terakhir. Di luar rentang
  data, evaluasi spline menolak masukan dengan `ValueError`.
- `eval()` menerima skalar maupun array (termasuk array multidimensi/kosong),
  mengembalikan float untuk skalar dan ndarray dengan bentuk yang sama.
  Fit tidak mengubah masukan dan menyimpan salinannya. Data harus berhingga,
  satu dimensi, sama panjang, dan waktu terurut naik ketat.
- Tidak ada penggunaan data uji dalam pembentukan model; tidak ada solver
  atau interpolator pustaka. Penamaan model di atas disediakan sebagai label;
  logika pemilihan metode sebaiknya memakai daftar model eksplisit.

## Regenerasi dan verifikasi

Jalankan dari akar repo:

```bash
python soal2/code/test_models.py
python soal2/code/export_models.py
python build.py soal2
```

`export_models.py` hanya mengerjakan keluaran 2A, sehingga
`run_experiments.py`, `flops.py`, dan `timing.py` tetap menjadi bagian 2B.
CSV `results/coef_poly.csv` berisi satu baris per derajat, kolom `c0`..`c9`;
koefisien di atas derajat ditulis kosong. Dua CSV spline berisi
`segment,t_left,t_right,a,b[,c,d]`. CSV memakai representasi float presisi
penuh; tabel LaTeX di `report/generated/` memakai 8 angka signifikan.
Generator juga menulis tabel data dan indeks titik untuk laporan.

Bagian laporan 2--5 telah diisi; tabel polinomial yang lebar ada di Lampiran.
Rangkuman, Pendahuluan, bagian 6--10 dan Kesimpulan masih perlu diisi 2B.

## Operasi yang benar-benar dijalankan

Berikut bahan untuk fungsi FLOP dan penurunan pada bagian 2B. Setiap +, -, *, /
bilangan riil dihitung satu. Penyalinan, pengisian konstanta, pemeriksaan
bentuk/berhingga, perbandingan, pemilihan indeks, dan operasi integer tidak
dihitung. Tidak ada pengurangan titik untuk pemeriksaan urutan data.
Pembentukan sistem/koefisien berikut termasuk dalam hitungan.

### Polinomial

Tuliskan N=d+1, q=jumlah titik evaluasi.

| Langkah | FLOP |
|---|---:|
| Pemetaan x=2t/9-1 pada N titik terpilih | 3N |
| Vandermonde: kolom 0 diisi 1, kolom 1 menyalin x, kolom 2..d perkalian berulang | N(d-1) |
| Eliminasi saat tersisa r baris di bawah pivot: per baris faktor 1, pembaruan r entri 2r, ruas kanan 2 | r(2r+3) |
| Semua tahap eliminasi | sum(r(2r+3), r=1..N-1) |
| Substitusi mundur: N pembagian dan N(N-1)/2 pasang kali-kurang | N^2 |
| Evaluasi: pemetaan 3 dan Horner 2d per titik | q(3+2d) |

Total fit = `N(d+2) + sum(r*(2*r+3) for r in range(1,N)) + N*N`.
Untuk d=2..9: **40, 82, 145, 233, 350, 500, 687, 915** FLOP.
Evaluasi lima titik: **35, 45, 55, 65, 75, 85, 95, 105** FLOP.
Faktor eliminasi bernilai nol tetap diproses, sesuai loop implementasi.

### Spline linear

Dengan n titik: selisih waktu n-1, selisih amplitudo n-1, pembagian n-1.
Total fit **3(n-1)**. Evaluasi per titik: selisih lokal 1, kali 1, tambah 1,
yaitu **3q**. Untuk n=10 dan q=5: **27** dan **15** FLOP.

### Spline kubik natural

| Langkah | FLOP |
|---|---:|
| h, selisih amplitudo, dan slope | 3(n-1) |
| rhs = 3*(slope[i]-slope[i-1]) | 2(n-2) |
| Sweep maju: diagonal 4, upper 1, reduced_rhs 3 per simpul interior | 8(n-2) |
| Sweep mundur c_i = v_i - mu_i*c_{i+1}, hanya simpul interior | 2(n-2) |
| Pembentukan b_i (5) dan d_i (3) tiap segmen | 8(n-1) |
| Evaluasi: selisih lokal 1, Horner kubik 6 per titik | 7q |

Total fit **11(n-1)+12(n-2) = 23n-35**. Untuk n=10 dan q=5:
**195** dan **35** FLOP. `upper[n-2]` tetap dihitung oleh sweep maju,
meskipun c di ujung kanan bernilai nol; hitungan di atas memasukkannya.

Rumus-rumus ini berlaku untuk implementasi saat ini, bukan semua kemungkinan
implementasi algoritma yang sama. Jika loop diubah, hitungan perlu disesuaikan.

Hitungan fit dan evaluasi di atas juga sudah dicocokkan dengan instrumentasi
operasi +, -, *, / pada AST `models.py` untuk seluruh 10 model.

## Hasil pemeriksaan 2A

- 10 pengujian lulus pada Python 3.13 / NumPy 2.2.5, termasuk oracle
  rasional eksak untuk seluruh derajat, pivot baris, interpolasi spline,
  kontinuitas C2, syarat batas natural, dan simpul tidak seragam.
- Laporan berhasil dikompilasi dengan Tectonic dan diperiksa secara visual;
  tidak ada overfull box atau rujukan tak terdefinisi pada log akhir.
  `build.py` tetap memakai pdflatex sesuai alur repo; pada sandbox sesi ini
  MiKTeX tertahan akses konfigurasi Windows, sehingga QA memakai Tectonic.
- Jika memakai Tectonic, jalankan dari `soal2/report` setelah membuat
  `build/soal2` di akar repo:
  `tectonic --outdir ../../build/soal2 soal2.tex`.
