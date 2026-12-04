"""tabl на реальных ячейках версии из `svodka/VYBOR.csv` (нет ячеек — пропуск): независимый пересчёт таблицы (json напрямую, свой Counter, диапазоны таблицы 2.6 выписаны здесь),
`--check` ничего не пишет, файлы проекта — только в `docs/plany/xgb/tik/tabl/`. Прогнозы и метрики тест не читает.
"""
from __future__ import annotations

import json
from collections import Counter

import pytest
import test_gl3v_xgbtik_tabl_helpers as H

from models_v2.gl3v.xgbtik import consts, tabl_cfg, tabl_run, tabl_vybor

pytestmark = pytest.mark.skipif(not (consts.CELLS.exists() and tabl_cfg.VYBOR.exists()), reason="нет ячеек или VYBOR.csv")
TABLE_26 = {"max_depth": (3, 8), "learning_rate": (0.01, 0.1), "subsample": (0.7, 0.9), "colsample_bytree": (0.5, 0.8), "min_child_weight": (5, 50),
            "reg_alpha": (0.0, 1.0), "reg_lambda": (0.0, 5.0), "n_estimators": (500, 2000)}


@pytest.fixture(scope="module")
def real():
    st, fo, ex = tabl_vybor.resolve(None, None)
    files = tabl_run.build(st, fo, ex)
    texts = {p.name: t for p, t in files.items()}
    cells = {(h, y, t): json.loads((consts.CELLS / st / f"{t}_h{h}_{y}.json").read_text()) for h in (1, 5, 22) for y in range(2017, 2026) for t in H.TICKERS}
    return st, texts, cells


def unit(m, common):
    return m["year"] if common else (m["ticker"], m["year"])


def test_independent_recount_of_table(real):
    st, texts, cells = real
    common = all(m["common"] for m in cells.values())
    csv_text = next(t for n, t in texts.items() if n.startswith("TABL_GIPERPARAMETRY_TIK") and n.endswith(".csv"))
    for name, (lo, hi) in TABLE_26.items():
        for h in (1, 5, 22):
            vals = {}
            for m in (m for m in cells.values() if m["h"] == h):
                v = m["n_estimators"] if name == "n_estimators" else m["params"][name]
                vals.setdefault(unit(m, common), set()).add(v)
            assert all(len(s) == 1 for s in vals.values()) or not common  # у общей точки значения бумаг совпали
            xs = [min(s) for s in vals.values()]
            top = max(Counter(xs).values())
            r = H.pick(csv_text, name, f"h{h}")
            assert float(r["значения: мин"]) == min(xs) and float(r["значения: макс"]) == max(xs)
            assert float(r["самое частое значение"]) == min(v for v, c in Counter(xs).items() if c == top)
            assert (int(r["с ним единиц"]), int(r["всего единиц"])) == (top, len(xs))
            assert int(r["внутри диапазона (единиц)"]) == sum(lo <= v <= hi for v in xs)


def test_all_pairs_verdict_matches_recount(real):
    _, texts, cells = real
    bad = {(m["h"], m["year"]) for m in cells.values()
           if any(not (lo <= (m["n_estimators"] if n == "n_estimators" else m["params"][n]) <= hi) for n, (lo, hi) in TABLE_26.items())}
    md = next(t for n, t in texts.items() if n.endswith(".md"))
    assert (f"внутри диапазонов таблицы 2.6: да** ({27 - len(bad)} из 27" in md) if not bad else (f"нет** ({27 - len(bad)} из 27" in md)


def test_check_writes_nothing_and_files_are_in_tabl_dir():
    before = {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in tabl_cfg.OUT.glob("*")} if tabl_cfg.OUT.exists() else {}
    rc = tabl_run.main(["--check"])
    after = {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in tabl_cfg.OUT.glob("*")} if tabl_cfg.OUT.exists() else {}
    assert rc in (0, 1) and before == after
    assert tabl_cfg.OUT == consts.DOC / "tabl"
