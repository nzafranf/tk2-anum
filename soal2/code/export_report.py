"""Ekspor tabel LaTeX bagian 6-10 laporan Soal 2 dari CSV hasil run_experiments.py.

    python soal2/code/run_experiments.py   # menulis results/errors.csv, timing.csv, gambar
    python soal2/code/export_report.py     # menulis report/generated/{pred,galat,flops,waktu}_tabel.tex
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import T_TEST, Z_TEST              # noqa: E402
from flops import flops_table                # noqa: E402

BASE = Path(__file__).resolve().parents[1]
GEN = BASE / "report" / "generated"

NAMA = {"Linear Spline": "Spline linear", "Natural Cubic Spline": "Spline kubik natural"}


def label(model: str) -> str:
    if model.startswith("Polynomial"):
        return f"Polinomial $d={model.split()[1]}$"
    return NAMA[model]


def write(name: str, lines: list[str]) -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    err = pd.read_csv(BASE / "results" / "errors.csv")
    tim = pd.read_csv(BASE / "results" / "timing.csv").set_index("model")
    fl = {r["model"]: r for r in flops_table()}
    models = list(dict.fromkeys(err["model"]))

    pred = [r"\textit{Nilai asli} $z$ & " + " & ".join(f"{v:.6f}" for v in Z_TEST) + r"\\" + "\n" + r"\midrule"]
    galat = []
    for m in models:
        g = err[err["model"] == m]
        pred.append(f"{label(m)} & " + " & ".join(f"{v:.6f}" for v in g["z_predicted"]) + r"\\")
        galat.append(f"{label(m)} & " + " & ".join(f"{v:.6f}" for v in g["abs_error"])
                     + f" & {g['l2_error'].iloc[0]:.6f}" + r"\\")
    write("pred_tabel.tex", pred)
    write("galat_tabel.tex", galat)

    write("flops_tabel.tex",
          [f"{label(m)} & {fl[m]['fit']} & {fl[m]['eval']}" + r"\\" for m in models])
    write("waktu_tabel.tex",
          [f"{label(m)} & {fl[m]['fit']} & {tim.loc[m, 'fit_time_us']:.2f} & "
           f"{fl[m]['eval']} & {tim.loc[m, 'eval_time_us']:.2f}" + r"\\" for m in models])
    env = json.loads((BASE / "results" / "environment.json").read_text(encoding="utf-8"))
    write("lingkungan.tex", [
        f"Python {env['python']} ({env.get('implementation', 'CPython')}), NumPy {env['numpy']}, "
        f"sistem operasi {env['os']}, prosesor {env['cpu']} ({env.get('logical_cpus', '?')} CPU logis). "
        r"Jam: \texttt{time.perf\_counter\_ns} "
        f"(monoton: {env.get('clock_monotonic', '?')}, resolusi nominal {env.get('clock_resolution_ns', '?')} ns)."])
    write_time_macros(tim, fl)
    print("titik uji:", [float(t) for t in T_TEST])


def comma(v: float, nd: int) -> str:
    """Angka berkoma desimal Indonesia (untuk teks, bukan mode matematika)."""
    return f"{v:.{nd}f}".replace(".", ",")


def write_time_macros(tim: pd.DataFrame, fl: dict) -> None:
    """Angka waktu pada teks laporan dibangkitkan dari timing.csv agar tidak basi bila pengukuran diulang."""
    f = lambda m: tim.loc[m, "fit_time_us"]        # noqa: E731
    e = lambda m: tim.loc[m, "eval_time_us"]       # noqa: E731
    p2, p9 = "Polynomial 2", "Polynomial 9"
    lin, cub = "Linear Spline", "Natural Cubic Spline"
    allv = list(tim["fit_time_us"]) + list(tim["eval_time_us"])
    import math
    mac = {
        "tFitLo": comma(f(p2), 2), "tFitHi": comma(f(p9), 2), "tFitRatio": comma(f(p9) / f(p2), 1),
        "tEvalLo": comma(e(p2), 2), "tEvalHi": comma(e(p9), 2), "tEvalRatio": comma(e(p9) / e(p2), 1),
        "tLinFit": comma(f(lin), 2), "tLinEval": comma(e(lin), 2),
        "tCubFit": comma(f(cub), 1), "tCubEval": comma(e(cub), 1),
        "tRangeLo": str(round(min(allv))), "tRangeHi": str(round(max(allv))),
        "tBoundMs": comma(math.ceil(max(allv) / 100) / 10, 1),
        "fFitRatio": comma(fl[p9]["fit"] / fl[p2]["fit"], 1),
        "fEvalRatio": comma(fl[p9]["eval"] / fl[p2]["eval"], 1),
    }
    write("waktu_makro.tex", [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in mac.items()])
    # klaim kualitatif pada teks; peringatkan bila hasil pengukuran baru membalikkannya
    fits = [f(f"Polynomial {d}") for d in range(2, 10)]
    checks = {
        "waktu pembentukan polinomial naik terhadap d": all(a < b for a, b in zip(fits, fits[1:])),
        "evaluasi spline linear lebih lambat dari polinomial d=2": e(lin) > e(p2),
        "pembentukan spline kubik lebih lama dari spline linear": f(cub) > f(lin),
        "spline linear pembentukan tercepat": f(lin) == min(allv[:10]),
    }
    for name, ok in checks.items():
        if not ok:
            print("PERINGATAN: klaim pada teks tidak lagi berlaku ->", name)


if __name__ == "__main__":
    main()
