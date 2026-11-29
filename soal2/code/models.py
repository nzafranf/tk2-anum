"""Model interpolasi Soal 2; algoritma utama diimplementasikan sendiri.

Antarmuka tetap: fit_*(t, z, ...) -> Model, lalu Model.eval(t_query).
Koefisien polinomial berurutan dari pangkat terendah; koefisien spline
berbentuk (n-1, 2) atau (n-1, 4), masing-masing dalam koordinat t-t_i.
Lihat MODEL_HANDOFF.md untuk rincian format dan operasi per langkah.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Model:
    name: str
    coef: np.ndarray

    def eval(self, t):
        """Evaluasi skalar -> float, array -> ndarray dengan bentuk yang sama."""
        raise NotImplementedError


def _training_data(t, z):
    t = np.array(t, dtype=float, copy=True)
    z = np.array(z, dtype=float, copy=True)
    if t.ndim != 1 or z.ndim != 1 or t.shape != z.shape or t.size < 2:
        raise ValueError("t dan z harus vektor sama panjang, minimal dua titik.")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(z)):
        raise ValueError("Data latih harus berhingga.")
    if np.any(t[1:] <= t[:-1]):
        raise ValueError("Waktu latih harus terurut naik secara ketat.")
    return t, z


def _query(t):
    points = np.asarray(t, dtype=float)
    if not np.all(np.isfinite(points)):
        raise ValueError("Waktu evaluasi harus berhingga.")
    return points


# ---------- Tugas (i): polinomial basis standar ----------
def gauss_pivot_solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Gauss pivot parsial + substitusi mundur, tanpa mengubah masukan.

    Pada kolom k pilih baris dengan |A[i,k]| terbesar. Pivot nol menandakan
    sistem singular. Tidak ada ambang absolut agar sistem kecil yang tetap
    nonsingular tidak ditolak hanya karena skalanya.
    """
    matrix = np.array(A, dtype=float, copy=True)
    rhs = np.array(b, dtype=float, copy=True)
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
            or matrix.shape[0] == 0 or rhs.shape != (matrix.shape[0],)):
        raise ValueError("A harus persegi tak kosong dan b vektor yang sesuai.")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(rhs)):
        raise ValueError("Sistem harus berhingga.")
    n = rhs.size
    for k in range(n):
        pivot = k
        for i in range(k + 1, n):
            if abs(matrix[i, k]) > abs(matrix[pivot, k]):
                pivot = i
        if matrix[pivot, k] == 0.0:
            raise ValueError("Sistem singular: pivot nol.")
        if pivot != k:
            matrix[[k, pivot], :] = matrix[[pivot, k], :]
            rhs[[k, pivot]] = rhs[[pivot, k]]
        for i in range(k + 1, n):
            factor = matrix[i, k] / matrix[k, k]
            matrix[i, k] = 0.0
            for j in range(k + 1, n):
                matrix[i, j] = matrix[i, j] - factor * matrix[k, j]
            rhs[i] = rhs[i] - factor * rhs[k]
    solution = np.empty(n)
    for i in range(n - 1, -1, -1):
        value = rhs[i]
        for j in range(i + 1, n):
            value = value - matrix[i, j] * solution[j]
        solution[i] = value / matrix[i, i]
    return solution


def horner(c: np.ndarray, x):
    """Evaluasi sum_k c[k] x**k; c berurutan dari pangkat 0 ke d."""
    coefficients = np.asarray(c, dtype=float)
    if (coefficients.ndim != 1 or coefficients.size == 0
            or not np.all(np.isfinite(coefficients))):
        raise ValueError("Koefisien harus vektor berhingga yang tidak kosong.")
    points = _query(x)
    result = np.full(points.shape, coefficients[-1], dtype=float)
    for k in range(coefficients.size - 2, -1, -1):
        result = result * points + coefficients[k]
    return float(result) if points.ndim == 0 else result


@dataclass
class _PolynomialModel(Model):
    def eval(self, t):
        points = _query(t)
        x = 2.0 * points / 9.0 - 1.0
        return horner(self.coef, x)


def fit_poly(t: np.ndarray, z: np.ndarray, d: int) -> Model:
    """Interpolasi d+1 dari 10 titik, d=2..9, dengan x=2t/9-1.

    Indeks floor(9*j/d+1/2) dihitung persis memakai aritmetika integer
    (18*j+d)//(2*d), bukan round() yang memakai pembulatan ties-to-even.
    coef[k] adalah koefisien x**k, BUKAN t**k; bentuknya (d+1,).
    """
    t, z = _training_data(t, z)
    if t.size != 10:
        raise ValueError("Polinomial soal ini memerlukan tepat 10 titik latih.")
    if isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)) or not 2 <= d <= 9:
        raise ValueError("Derajat harus bilangan bulat 2 sampai 9.")
    indices = np.array([(18 * j + d) // (2 * d) for j in range(d + 1)])
    x = 2.0 * t[indices] / 9.0 - 1.0
    vandermonde = np.ones((d + 1, d + 1))
    vandermonde[:, 1] = x
    for k in range(2, d + 1):
        vandermonde[:, k] = vandermonde[:, k - 1] * x
    coefficients = gauss_pivot_solve(vandermonde, z[indices])
    return _PolynomialModel(f"poly_d{d}", coefficients)


def _segment(knots, point):
    """Pencarian biner: simpul interior masuk segmen kanan, ujung akhir ke kiri."""
    left, right = 0, len(knots) - 1
    while right - left > 1:
        middle = (left + right) // 2
        if point < knots[middle]:
            right = middle
        else:
            left = middle
    return left


@dataclass
class _SplineModel(Model):
    _knots: np.ndarray

    def eval(self, t):
        points = _query(t)
        if np.any(points < self._knots[0]) or np.any(points > self._knots[-1]):
            raise ValueError("Evaluasi spline harus di dalam interval data latih.")
        result = np.empty(points.shape)
        for index, point in np.ndenumerate(points):
            i = _segment(self._knots, point)
            local = point - self._knots[i]
            value = self.coef[i, -1]
            for k in range(self.coef.shape[1] - 2, -1, -1):
                value = value * local + self.coef[i, k]
            result[index] = value
        return float(result) if points.ndim == 0 else result


# ---------- Tugas (ii): spline linear ----------
def fit_linear_spline(t: np.ndarray, z: np.ndarray) -> Model:
    """coef[i] = [a_i, b_i], S_i(t) = a_i + b_i*(t-t_i).

    Seluruh titik digunakan. Bentuk coef (n-1, 2); a dalam mm dan b mm/detik
    untuk satuan data soal. Masukan disalin, sehingga model tidak berubah
    jika array data latih diubah sesudah pembentukan.
    """
    t, z = _training_data(t, z)
    h = t[1:] - t[:-1]
    slopes = (z[1:] - z[:-1]) / h
    coefficients = np.column_stack((z[:-1], slopes))
    return _SplineModel("linear_spline", coefficients, t)


# ---------- Tugas (iii): spline kubik natural ----------
def fit_natural_cubic_spline(t: np.ndarray, z: np.ndarray) -> Model:
    """Spline natural ala Sauer, sistem tridiagonal diselesaikan dengan Thomas.

    coef[i] = [a_i, b_i, c_i, d_i] pada koordinat lokal u=t-t_i:
    S_i(t) = a_i + b_i*u + c_i*u**2 + d_i*u**3.
    Bentuk coef (n-1, 4); c_i = S''(t_i)/2, bukan turunan kedua itu sendiri.
    c_0 = c_{n-1} = 0. Tidak memakai solver pustaka atau matriks padat.
    """
    t, z = _training_data(t, z)
    n = t.size
    h = t[1:] - t[:-1]
    slopes = (z[1:] - z[:-1]) / h
    rhs = 3.0 * (slopes[1:] - slopes[:-1])
    upper = np.zeros(n)
    reduced_rhs = np.zeros(n)
    for i in range(1, n - 1):
        diagonal = 2.0 * (h[i - 1] + h[i]) - h[i - 1] * upper[i - 1]
        upper[i] = h[i] / diagonal
        reduced_rhs[i] = (rhs[i - 1] - h[i - 1] * reduced_rhs[i - 1]) / diagonal
    c = np.zeros(n)
    for i in range(n - 2, 0, -1):
        c[i] = reduced_rhs[i] - upper[i] * c[i + 1]
    coefficients = np.empty((n - 1, 4))
    for i in range(n - 1):
        coefficients[i, 0] = z[i]
        coefficients[i, 1] = slopes[i] - h[i] * (2.0 * c[i] + c[i + 1]) / 3.0
        coefficients[i, 2] = c[i]
        coefficients[i, 3] = (c[i + 1] - c[i]) / (3.0 * h[i])
    return _SplineModel("natural_cubic_spline", coefficients, t)
