"""Лист H22, круг 2: таблицы П9 / П10 / P8_CELI и строка итога на записанных csv каталога листа: согласованность с П1, П3, П4; слова «достигнута / не достигнута» выводятся из чисел; формат нуля; побитное «до / после» для П1–П8.

Читают только csv каталога `docs/plany/xgb/h22` (расчёт не запускают); мутанты слов — копия `h22_doc5` во временном каталоге.
"""
from __future__ import annotations

import pandas as pd
import pytest

from models_v2.gl3v.xgbfix import h22_doc, h22_doc2, h22_doc5 as D5
from models_v2.gl3v.xgbfix import h22_run
from tests.test_gl3v_xgbfix_h22_mut import mutant

OUT = h22_run.OUT
L6, ORIG = D5.L6, D5.ORIG


def T() -> dict:
    return h22_doc.load(OUT)


def one(df: pd.DataFrame, **kv) -> pd.Series:
    return D5._one(df, **kv)


def test_reach_words_follow_numbers_and_boundary_is_inclusive() -> None:
    assert D5.reach(1.0550, 1.1) == "достигнута" and D5.reach(1.1010, 1.1) == "не достигнута"
    assert D5.reach(1.1, 1.1) == "достигнута"  # граница включена, как в П1 (≤ цели)


def test_reach_mutants_are_caught(tmp_path) -> None:
    for old, new in (("float(x) <= float(goal)", "float(x) < float(goal)"), ("float(x) <= float(goal)", "float(x) >= float(goal)")):
        m = mutant(tmp_path, D5, old, new)
        assert (m.reach(1.1, 1.1), m.reach(1.0, 1.1)) != (D5.reach(1.1, 1.1), D5.reach(1.0, 1.1))


def test_p9_point_equals_p1_and_p3_and_p4() -> None:
    t = T()
    for w in ("osn", "strict"):  # окна П9: основное и строгое (окна без выходных сессий в П9 нет)
        a, p = one(t["P9_TOCHKA"], spec=L6, window=w), one(t["P1_TOCHKA"], version=L6, window=w)
        assert (a["m17"], a["d1"], a["n_rows"]) == (p["m17"], p["d1"], p["n_rows"])
    b = one(t["P9_BUTSTRAP"], spec=L6, stat="М17*")
    assert b["share_ge"] == one(t["P4_BUTSTRAP"], window="osn", scheme="даты, блок 44 (основная)")["share_ge"]  # тот же поток выборок, что П4
    assert b["needed_point"] < b["point"] < b["goal"] and b["needed_vs_goal_pct"] < 0


def test_p9_orig_spec_has_same_rows_and_target_as_l6() -> None:
    t = T()
    assert one(t["P9_TOCHKA"], spec=ORIG, window="osn")["n_rows"] == one(t["P9_TOCHKA"], spec=L6, window="osn")["n_rows"]
    s = t["P10_SVODKA"].set_index("item")["value"]
    assert float(s["y_share_equal"]) == 1.0 and float(s["y_max_abs"]) == 0.0 and int(s["n_rows_window"]) == int(one(t["P9_TOCHKA"], spec=L6, window="osn")["n_rows"])


def test_p9_without_ticker_and_year_slices_are_complete() -> None:
    sl = T()["P9_SREZY"]
    for spec in (L6, ORIG):
        s = sl[sl["spec"] == spec]
        assert (s["kind"] == "without_ticker").sum() == 17 and (s["kind"] == "without_year").sum() == 9
        assert (s[s["kind"] == "without_year"]["key"].astype(int).sort_values().tolist()) == list(range(2017, 2026))


def test_p10_delta_is_consistent_with_p9_points() -> None:
    t = T()
    a, b = one(t["P9_TOCHKA"], spec=L6, window="osn"), one(t["P9_TOCHKA"], spec=ORIG, window="osn")
    s = t["P10_SVODKA"].set_index("item")["value"]
    assert float(s["delta_m17_pct"]) == pytest.approx(100 * (a["m17"] / b["m17"] - 1), abs=1e-9)
    assert float(s["delta_d1_pct"]) == pytest.approx(100 * (a["d1"] / b["d1"] - 1), abs=1e-9)
    dm = t["P10_DM"].iloc[0]
    assert dm["delta_pct"] == pytest.approx(float(s["delta_m17_pct"]), abs=1e-9) and dm["p_two"] == pytest.approx(2 * min(dm["p_one"], 1 - dm["p_one"]))
    assert dm["p_one"] + dm["p_rev"] == pytest.approx(1.0)


def test_summary_line_is_first_after_verdict_and_words_come_from_numbers() -> None:
    md = (OUT / h22_run.MD).read_text(encoding="utf-8")
    lines = md.splitlines()
    i = next(k for k, s in enumerate(lines) if s.startswith("**Итог:"))
    assert lines[i + 2].startswith("**Дополнение 04.12 (круг 2), записано после счёта, на вердикт по правилам не влияет")
    t, text = T(), lines[i + 2]
    for spec, word in ((L6, "в единицах М17 цель достигнута, в единицах D1 — не достигнута"), (ORIG, "в единицах М17 цель достигнута, в единицах D1 — не достигнута")):
        assert word in D5._units(t, spec) and word in text
    assert "37,8 %" in text and "24.01.2022" in text and "26,8 %" in text
    for bad in ("лучше", "хуже", "улучш", "ухудш", "успех"):
        assert bad not in text.replace("не ниже", ""), bad


def test_summary_words_flip_when_numbers_flip() -> None:
    t = T()
    t2 = {**t, "P9_TOCHKA": t["P9_TOCHKA"].assign(d1=0.9)}
    assert "в единицах D1 — достигнута" in D5._units(t2, L6) and "в единицах D1 — не достигнута" in D5._units(t, L6)


def test_zero_prints_as_zero_not_scientific() -> None:
    assert h22_doc.sci(0.0) == "0" and h22_doc.sci(1.5e-5) != "0"
    assert "0.0e+00" not in (OUT / h22_run.MD).read_text(encoding="utf-8")


def test_md_is_reproducible_from_csv_only() -> None:
    assert (OUT / h22_run.MD).read_text(encoding="utf-8") == h22_doc2.build(T())
