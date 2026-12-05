"""Verifikasi hitungan FLOP analitik (flops.py) dengan penghitung operasi pada models.py.

Setiap operasi +, -, *, / pada models.py diganti panggilan yang menghitung operasi riil
(per elemen bila operan berupa larik). Operasi bilangan bulat (indeks, // dan seterusnya) tidak
dihitung; perbandingan, abs, dan penyalinan tidak dihitung. Jalankan:

    python soal2/code/verify_flops.py
"""
from __future__ import annotations

import ast
import operator
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import T_TEST, T_TRAIN, Z_TRAIN   # noqa: E402
from flops import flops_table               # noqa: E402

OPS = {"Add": operator.add, "Sub": operator.sub, "Mult": operator.mul, "Div": operator.truediv}
COUNT = [0]


def _is_int(v) -> bool:
    return isinstance(v, (int, np.integer, bool))


def _c(op: str, a, b):
    if not (_is_int(a) and _is_int(b)):
        COUNT[0] += max(np.size(a), np.size(b))
    return OPS[op](a, b)


class Instrument(ast.NodeTransformer):
    def visit_BinOp(self, node: ast.BinOp):
        self.generic_visit(node)
        name = type(node.op).__name__
        if name in OPS:
            return ast.copy_location(
                ast.Call(ast.Name("_c", ast.Load()), [ast.Constant(name), node.left, node.right], []), node)
        return node


def load_instrumented() -> types.ModuleType:
    tree = Instrument().visit(ast.parse((HERE / "models.py").read_text(encoding="utf-8")))
    ast.fix_missing_locations(tree)
    mod = types.ModuleType("models_instrumented")
    mod.__dict__["_c"] = _c
    sys.modules[mod.__name__] = mod
    exec(compile(tree, "models.py", "exec"), mod.__dict__)
    return mod


def main() -> None:
    m = load_instrumented()
    ok = True
    expected = {r["model"]: r for r in flops_table()}
    jobs = {f"Polynomial {d}": (lambda d=d: m.fit_poly(T_TRAIN, Z_TRAIN, d)) for d in range(2, 10)}
    jobs["Linear Spline"] = lambda: m.fit_linear_spline(T_TRAIN, Z_TRAIN)
    jobs["Natural Cubic Spline"] = lambda: m.fit_natural_cubic_spline(T_TRAIN, Z_TRAIN)
    print(f"{'model':<22}{'fit(hitung)':>12}{'fit(rumus)':>12}{'eval(hitung)':>14}{'eval(rumus)':>13}")
    for name, build in jobs.items():
        COUNT[0] = 0
        model = build()
        fit = COUNT[0]
        COUNT[0] = 0
        model.eval(T_TEST)
        ev = COUNT[0]
        good = fit == expected[name]["fit"] and ev == expected[name]["eval"]
        ok &= good
        print(f"{name:<22}{fit:>12}{expected[name]['fit']:>12}{ev:>14}{expected[name]['eval']:>13}"
              f"  {'OK' if good else 'BEDA'}")
    print("SEMUA COCOK" if ok else "ADA YANG BEDA")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
