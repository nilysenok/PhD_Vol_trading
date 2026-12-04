"""xgbtik: сетка LHS и диапазоны таблицы 2.6 (значения таблицы выписаны в тесте независимо от кода); мутанты."""
from __future__ import annotations

import numpy as np
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.xgbtik import consts, grid as G0

TABLE = {"max_depth": (3, 8), "n_estimators": (500, 2000), "learning_rate": (0.01, 0.1), "subsample": (0.7, 0.9),
         "colsample_bytree": (0.5, 0.8), "min_child_weight": (5, 50), "reg_alpha": (0.0, 1.0), "reg_lambda": (0.0, 5.0)}


def grid_ok(g, c):
    """8 точек, семь параметров, каждое значение в таблице, по одной точке в каждой из 8 равных страт, глубина целая."""
    pts = g.lhs_points()
    assert len(pts) == 8 and set(pts[0]) == {k for k in TABLE if k != "n_estimators"}
    for name in pts[0]:
        lo, hi = TABLE[name]
        v = np.array([p[name] for p in pts], dtype=float)
        assert ((v >= lo) & (v <= hi)).all(), name
        if name == "max_depth":
            assert all(float(x).is_integer() for x in v)
        else:
            assert sorted(int((x - lo) / (hi - lo) * 8) for x in v) == list(range(8)), f"{name}: страты не по одной"
    assert pts == g.lhs_points()  # зерно фиксировано
    assert all(500 <= n <= 2000 for n in c.NS) and c.NS == (500, 750, 1000, 1500, 2000)
    for bad_n in (100, 499, 2001):
        try:
            g.check_params(pts[0], bad_n)
        except ValueError:
            continue
        raise AssertionError(f"n_estimators={bad_n} принят")


def test_grid_known_answer():
    grid_ok(G0, consts)


@pytest.mark.parametrize("fname,old,new", [
    ("consts.py", '"learning_rate": (0.01, 0.1)', '"learning_rate": (0.01, 0.5)'),  # диапазон шире таблицы
    ("consts.py", "NS = (500, 750, 1000, 1500, 2000)", "NS = (100, 750, 1000, 1500, 2000)"),  # n вне 500–2000
    ("grid.py", "(rng.permutation(k) + rng.random(k)) / k", "rng.random(k)"),  # не латинский гиперкуб
    ("grid.py", "RANGES[\"n_estimators\"][0] <= n <= RANGES[\"n_estimators\"][1]", "n <= RANGES[\"n_estimators\"][1]"),
])
def test_grid_mutants_caught(tmp_path, fname, old, new):
    pkg = H.mutant(tmp_path, fname, old, new)
    with pytest.raises(AssertionError):
        grid_ok(H.mod(pkg, "grid"), H.mod(pkg, "consts"))


def test_real_setka_file_in_table(tmp_path):
    """SETKA.csv (боевой файл) — в диапазонах таблицы и совпадает с генератором."""
    pts = G0.read_setka()
    assert pts == G0.lhs_points() or all(abs(p[k] - q[k]) < 1e-9 for p, q in zip(pts, G0.lhs_points()) for k in p)
    p = tmp_path / "SETKA.csv"
    G0.write_setka(p)
    with pytest.raises(FileExistsError):
        G0.write_setka(p)
