"""Р3-TST4: `t1c5.c5_tables` — контроли (разности к B0, сводка по реализациям, p по перестановкам) и выбор самой простой гипотезы. Синтетика; мутанты — копии модуля."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t1c5 import c5_spec as S, c5_tables as T
from tests.test_gl3v_r4t_util import mutant

REL = "models_v2/gl3v/t1c5/c5_tables.py"


def losses(b0: float, ctl: dict) -> pd.DataFrame:
    """Годы 2018–2021, по одной бумаге-строке в год: B0 = b0, контроли — заданные потери (D1 = простое среднее по годам)."""
    return pd.DataFrame({"year": [2018, 2019, 2020, 2021], "B0": b0, **{k: v for k, v in ctl.items()}})


def test_ctrl_deltas_known_answer_and_names():
    ctl = {f"S1_{j:02d}": 1.0 - 0.01 * j for j in range(S.K_DRAWS)} | {"L1": 0.9}
    L = losses(1.0, ctl)
    d = T.ctrl_deltas(L, "S1")
    assert len(d) == S.K_DRAWS and d[0] == pytest.approx(0.0) and d[10] == pytest.approx(10.0)  # (1 − Q/Q_B0)·100
    assert T.ctrl_deltas(L, "L1") == [pytest.approx(10.0)]


def test_ctrl_deltas_sign_losses_above_base_give_negative():
    L = losses(1.0, {"L2": 1.2})
    assert T.ctrl_deltas(L, "L2")[0] == pytest.approx(-20.0)


def test_ctrl_summary_known_answer():
    d = list(np.arange(20.0))  # 0…19
    s = T.ctrl_summary(d, 10.0)
    assert s["mean"] == 9.5 and s["median"] == 9.5 and s["min"] == 0 and s["max"] == 19 and s["n_draws"] == 20
    assert s["n_ge_half"] == 15  # d ≥ 5
    assert s["p_perm"] == pytest.approx((1 + 10) / 21)  # d ≥ 10: десять реализаций


def test_ctrl_summary_single_draw_p_perm_is_one_or_half():
    assert T.ctrl_summary([5.0], 5.0)["p_perm"] == 1.0 and T.ctrl_summary([4.0], 5.0)["p_perm"] == 0.5


def test_ctrl_summary_mutants_are_caught():
    d = list(np.arange(20.0))
    base = T.ctrl_summary(d, 10.0)
    gt = mutant(REL, "gt", ("float((1 + (d >= d_h).sum()) / (1 + len(d)))", "float((1 + (d > d_h).sum()) / (1 + len(d)))"))
    nop = mutant(REL, "no_plus_one", ("float((1 + (d >= d_h).sum()) / (1 + len(d)))", "float((d >= d_h).sum() / len(d))"))
    half = mutant(REL, "half_share", ("S.CTRL_SHARE * d_h", "S.CTRL_SHARE * d_h * 2"))
    assert gt.ctrl_summary(d, 10.0)["p_perm"] != base["p_perm"] and nop.ctrl_summary(d, 10.0)["p_perm"] != base["p_perm"]
    assert half.ctrl_summary(d, 10.0)["n_ge_half"] != base["n_ge_half"]


def rows(items) -> pd.DataFrame:
    return pd.DataFrame([{"hyp": h, "accepted": a, "delta": dl} for h, a, dl in items])


def test_pick_simplest_within_half_point_known_answers():
    assert T.pick(rows([("H1", True, 2.0), ("H2", True, 2.4)])) == "H1"  # H1 проще, в пределах 0,5 п.п. от лучшей
    assert T.pick(rows([("H1", True, 1.0), ("H2", True, 2.0)])) == "H2"  # H1 хуже лучшей больше чем на 0,5
    assert T.pick(rows([("H1", False, 9.0), ("H2", True, 1.0)])) == "H2"  # непринятая не участвует
    assert T.pick(rows([("H1", False, 9.0), ("H2", False, 1.0)])) is None
    assert T.pick(rows([("H1", True, 2.0), ("H2", True, 2.5)])) == "H1", "ровно 0,5 п.п. — граница включена"


def test_pick_mutants_are_caught():
    border = rows([("H1", True, 2.0), ("H2", True, 2.5)])
    strict = mutant(REL, "strict", ('ok["delta"] >= ok["delta"].max() - 0.5', 'ok["delta"] > ok["delta"].max() - 0.5'))
    assert T.pick(border) == "H1" and strict.pick(border) == "H2"
    anyacc = mutant(REL, "not_accepted", ('ok = rows[rows["accepted"]]', "ok = rows"))
    assert anyacc.pick(rows([("H1", False, 9.0), ("H2", False, 1.0)])) is not None and T.pick(rows([("H1", False, 9.0), ("H2", False, 1.0)])) is None
    best = mutant(REL, "max_to_min", ('ok["delta"].max() - 0.5', 'ok["delta"].min() - 0.5'))
    wide = rows([("H1", True, 1.0), ("H2", True, 2.0)])
    assert T.pick(wide) == "H2" and best.pick(wide) == "H1"
