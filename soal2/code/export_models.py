"""Ekspor data dan koefisien Soal 2A, tanpa menjalankan eksperimen Soal 2B.

    python soal2/code/export_models.py

CSV menyimpan presisi penuh; tabel LaTeX memakai 8 angka signifikan.
Tidak membaca data uji saat membentuk model. Tidak mengubah run_experiments.py.
"""
from __future__ import annotations

import csv
from pathlib import Path

from data import DEGREES, T_TEST, T_TRAIN, Z_TEST, Z_TRAIN
from models import fit_linear_spline, fit_natural_cubic_spline, fit_poly

BASE = Path(__file__).resolve().parents[1]


def _csv(path, header, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def _tex(path, rows):
    path.write_text(''.join(' & '.join(row) + r' \\' + '\n' for row in rows), encoding='utf-8')


def _number(value):
    return f'{value:.8g}'


def main():
    results = BASE / 'results'
    generated = BASE / 'report' / 'generated'
    results.mkdir(exist_ok=True)
    generated.mkdir(exist_ok=True)
    _tex(generated / 'data_train.tex',
         [[str(i), f'{t:g}', f'{z:.8f}'] for i, (t, z) in enumerate(zip(T_TRAIN, Z_TRAIN))])
    _tex(generated / 'data_test.tex',
         [[f'{t:g}', f'{z:.8f}'] for t, z in zip(T_TEST, Z_TEST)])
    polynomials = [fit_poly(T_TRAIN, Z_TRAIN, d) for d in DEGREES]
    _csv(results / 'coef_poly.csv', ['degree'] + [f'c{k}' for k in range(10)],
         [[d, *model.coef, *[''] * (9 - d)] for d, model in zip(DEGREES, polynomials)])
    # Semua derajat dalam satu tabel, ditranspos agar muat tanpa mengecilkan halaman.
    _tex(generated / 'coef_poly.tex',
         [[str(k)] + [_number(model.coef[k]) if k <= d else '--'
                      for d, model in zip(DEGREES, polynomials)] for k in range(10)])
    _tex(generated / 'poly_nodes.tex',
         [[str(d), ', '.join(str((18 * j + d) // (2 * d)) for j in range(d + 1))]
          for d in DEGREES])
    for key, model in [('linear', fit_linear_spline(T_TRAIN, Z_TRAIN)),
                       ('cubic', fit_natural_cubic_spline(T_TRAIN, Z_TRAIN))]:
        labels = ['a', 'b'] if key == 'linear' else ['a', 'b', 'c', 'd']
        _csv(results / f'coef_{key}.csv', ['segment', 't_left', 't_right', *labels],
             [[i, T_TRAIN[i], T_TRAIN[i + 1], *row] for i, row in enumerate(model.coef)])
        _tex(generated / f'coef_{key}.tex',
             [[str(i), f'[{T_TRAIN[i]:g}, {T_TRAIN[i + 1]:g}]', *map(_number, row)]
              for i, row in enumerate(model.coef)])
    print('Ekspor Soal 2A: 3 CSV koefisien dan 6 tabel LaTeX selesai.')


if __name__ == '__main__':
    main()
