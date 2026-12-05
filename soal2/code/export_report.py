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
    print("titik uji:", [float(t) for t in T_TEST])


if __name__ == "__main__":
    main()
