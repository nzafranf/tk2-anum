"""Hitungan FLOP (Tugas vi), dihitung analitik dari loop pada models.py.

Konvensi soal: tiap +, -, *, / bilangan riil = 1 FLOP. Pembandingan, pengindeksan, pemilihan
pivot, pemindahan data, dan operasi bilangan bulat TIDAK dihitung. Pembentukan sistem dan
koefisien DIHITUNG. Pembentukan model dan evaluasi pada q titik uji dipisahkan.

Rincian per langkah ada di soal2/MODEL_HANDOFF.md dan dijabarkan di laporan (Bagian FLOP).
"""
from __future__ import annotations

N_POINTS = 10   # jumlah data latih
N_TEST = 5      # jumlah titik uji


# ---------- Polinomial basis standar, derajat d (N = d + 1 simpul) ----------
def flops_poly_steps(d: int) -> dict[str, int]:
    """Rincian pembentukan polinomial derajat d."""
    n = d + 1
    return {
        "pemetaan x": 3 * n,                                         # 2*t/9 - 1: kali, bagi, kurang
        "Vandermonde": n * (d - 1),                                  # kolom 2..d: satu kali per entri
        "eliminasi": sum(r * (2 * r + 3) for r in range(1, n)),      # r baris tersisa: 1 + 2r + 2
        "substitusi mundur": n * n,                                  # n bagi + n(n-1)/2 pasang (kali, kurang)
    }


def flops_fit_poly(d: int) -> int:
    return sum(flops_poly_steps(d).values())


def flops_eval_poly(d: int, n_pts: int = N_TEST) -> int:
    """Per titik: pemetaan 3 + Horner d kali (1 kali + 1 tambah) = 3 + 2d."""
    return n_pts * (3 + 2 * d)


# ---------- Spline linear (n titik, n - 1 segmen) ----------
def flops_fit_linear_spline(n: int = N_POINTS) -> int:
    """h_i (1), selisih amplitudo (1), kemiringan (1) per segmen."""
    return 3 * (n - 1)


def flops_eval_linear_spline(n_pts: int = N_TEST) -> int:
    """Per titik: u = t - t_i (1) + Horner derajat 1 (2) = 3."""
    return 3 * n_pts


# ---------- Spline kubik natural (n titik) ----------
def flops_cubic_steps(n: int = N_POINTS) -> dict[str, int]:
    return {
        "h, selisih, kemiringan": 3 * (n - 1),
        "ruas kanan": 2 * (n - 2),                 # 3 * (m_i - m_{i-1})
        "sapuan maju (Thomas)": 8 * (n - 2),       # diagonal 4, upper 1, ruas kanan tereduksi 3
        "sapuan mundur": 2 * (n - 2),              # c_i = v_i - mu_i * c_{i+1}
        "koefisien b_i, d_i": 8 * (n - 1),         # b_i: 5, d_i: 3
    }


def flops_fit_cubic_spline(n: int = N_POINTS) -> int:
    return sum(flops_cubic_steps(n).values())      # = 23 n - 35


def flops_eval_cubic_spline(n_pts: int = N_TEST) -> int:
    """Per titik: u (1) + Horner derajat 3 (6) = 7."""
    return 7 * n_pts


def flops_table() -> list[dict]:
    """Baris tabel gabungan: nama model, FLOP pembentukan, FLOP evaluasi lima titik."""
    rows = [{"model": f"Polynomial {d}", "fit": flops_fit_poly(d), "eval": flops_eval_poly(d)}
            for d in range(2, 10)]
    rows.append({"model": "Linear Spline", "fit": flops_fit_linear_spline(),
                 "eval": flops_eval_linear_spline()})
    rows.append({"model": "Natural Cubic Spline", "fit": flops_fit_cubic_spline(),
                 "eval": flops_eval_cubic_spline()})
    return rows


if __name__ == "__main__":
    for r in flops_table():
        print(r)
