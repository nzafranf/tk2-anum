"""Antarmuka bersama Soal 1 (Rosenbrock). JANGAN ubah tanda tangan fungsi tanpa kabar ke anggota lain.

Semua algoritma (pencarian langkah, CGM, quasi-Newton) memakai `Problem` agar jumlah
evaluasi f dan grad f tercatat otomatis dan terpisah (syarat tabel Tugas i).
Aturan TK: DILARANG memakai pustaka algoritma utama (solve, lstsq, optimize.minimize, dst.).
numpy hanya untuk array dan aritmetika dasar.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

X_STAR = np.array([1.0, 1.0])
START_POINTS = {1: np.array([-1.2, 1.0]), 2: np.array([3.0, -2.0])}
TOL = 1e-6        # ||grad f||_2 <= TOL
MAX_ITER = 10_000


def norm2(v: np.ndarray) -> float:
    """Norma Euclid ||v||_2 (dihitung sendiri, tanpa np.linalg)."""
    return float(np.sqrt(float(v @ v)))


class Problem:
    """Fungsi Rosenbrock + penghitung evaluasi.

    Evaluasi f di titik yang persis sama dengan evaluasi f terakhir tidak dihitung ulang
    (nilainya dipakai ulang), mis. titik yang baru diterima Armijo dan dipakai sebagai iterat baru.
    """

    def __init__(self) -> None:
        self.n_f = 0
        self.n_g = 0
        self._last = None          # (x0, x1, f) evaluasi f terakhir

    def f(self, x: np.ndarray) -> float:
        if self._last is not None and self._last[0] == x[0] and self._last[1] == x[1]:
            return self._last[2]
        self.n_f += 1
        val = self._f(x)
        self._last = (float(x[0]), float(x[1]), val)
        return val

    @staticmethod
    def _f(x: np.ndarray) -> float:
        return 100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2

    def grad(self, x: np.ndarray) -> np.ndarray:
        self.n_g += 1
        return np.array([
            -400.0 * x[0] * (x[1] - x[0] ** 2) - 2.0 * (1.0 - x[0]),
            200.0 * (x[1] - x[0] ** 2),
        ])

    def reset(self) -> None:
        self.n_f = 0
        self.n_g = 0
        self._last = None


@dataclass
class Result:
    """Keluaran seragam semua solver (dipakai tabel dan grafik)."""

    name: str                      # mis. "CGM-FR" / "QN-BFGS"
    x: np.ndarray                  # titik akhir
    f: float                       # f akhir
    gnorm: float                   # ||grad f||_2 akhir
    iters: int
    n_f: int                       # evaluasi f
    n_g: int                       # evaluasi grad f
    converged: bool
    path: list[np.ndarray] = field(default_factory=list)       # x_k, k = 0..iters
    gnorm_hist: list[float] = field(default_factory=list)      # ||g_k||, k = 0..iters

    @property
    def dist_to_opt(self) -> float:
        return norm2(self.x - X_STAR)
