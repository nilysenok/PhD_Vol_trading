"""Р7-K9, K9-4: к2 (перестановки блоками, О9) и правило R1 цикла 9 (STAT_CARD DM, (е) по точке, О8). Синтетика с известным ответом."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.stat import core
from models_v2.gl3v.t4c2 import rule as R
from models_v2.gl3v.t4c9 import perm9 as PM, stat9 as S, stupeni as ST
from tests.gl3v_t4c9_helpers import make_frame


def test_perm_block_is_blockwise_not_roll_and_multiset_preserved():
    tk = np.repeat([0, 1], 100)
    x = np.arange(200, dtype=float)
    p = PM.perm_block(x, tk, 3)
    for t in (0, 1):
        i = tk == t
        assert sorted(p[i]) == sorted(x[i])                                   # состав бумаги сохранён, перенос между бумагами невозможен
        v = p[i]
        starts = set((np.arange(0, 100, 22) + 100 * t).astype(float))
        runs = np.flatnonzero(np.diff(v) != 1) + 1
        assert {v[0], *v[runs]} <= starts                                     # каждый непрерывный отрезок начинается с начала исходного блока — внутри блока порядок сохранён
    assert not np.array_equal(p, np.roll(x, 22))
    assert np.array_equal(PM.perm_block(x, tk, 3), p) and not np.array_equal(PM.perm_block(x, tk, 4), p)   # seed детерминирует


def test_permuted_frame_touches_only_the_source_column_per_h():
    for h, col in ((1, "cls"), (5, "hh"), (22, "p5")):
        fr = make_frame(h, nt=3, holidays=pd.bdate_range("2017-03-01", "2021-12-30")[::9]) if h == 1 else make_frame(h, nt=3)
        pf = PM.permuted_frame(fr, 1)
        assert not np.array_equal(pf[col], fr[col]) and np.array_equal(pf["b0"], fr["b0"]) and np.array_equal(pf["y"], fr["y"])


def test_n_perm_and_p_formula():
    assert PM.N_PERM == {"plain": 99, "R": 19} and PM.BLOCK == 22
    out = PM.c2k(lambda sd: {"m17": 1.0 + sd, "d1": 1.0 + sd}, {"m17": 5.5, "d1": 5.5}, 99)
    assert out["n_le"] == 4 and out["p"] == pytest.approx(5 / 100) and out["seeds"] == list(range(1, 100))


def _L(fr, alt, base=None):
    return R._L(fr["key"], {"B": fr["b0"] if base is None else base, "X": alt})


def test_d_series_equals_stat_core_for_17_tickers():
    fr = make_frame(5, nt=17, seed=9)
    alt = ST.f5c(fr["b0"], fr["hh"])
    L = _L(fr, alt)
    d1 = S.d_series(L, "B", "X")
    ref = core.d_series(L.rename(columns={"B": "b", "X": "a"}))
    assert np.allclose(d1, ref.to_numpy())                                    # STAT_CARD: та же D_t, что в `stat.core`
    assert d1.mean() > 0                                                     # alt лучше базы ⇒ D_t > 0 в среднем


def test_dm_card_known_answer_better_and_worse():
    fr = make_frame(5, nt=17, seed=9)
    better, worse = ST.f5c(fr["b0"], fr["hh"]), fr["b0"] + 0.5
    assert S.dm_card(_L(fr, better), "B", "X", 5)["p1"] < 0.05
    assert S.dm_card(_L(fr, worse), "B", "X", 5)["p1"] > 0.95
    dm = S.dm_card(_L(fr, better), "B", "X", 5)
    assert dm["lag"] >= 4                                                    # лаг h − 1 + ⌈4(T/100)^{2/9}⌉ ≥ h − 1 + 4


def test_r1_accepts_good_step_and_rejects_by_control_by_point_not_by_dm():
    fr = make_frame(5, nt=17, seed=9, hh_info=0.9)
    key, alt = fr["key"], ST.f5c(fr["b0"], fr["hh"])
    ok = S.r1(key, 5, fr["b0"], alt, {"p": fr["b0"] + 0.4}, True)
    assert ok["pass"] and ok["f_ctl"] and ok["d"] == (ok["p_dm"] < 0.10) and ok["e42"]
    ctl_good = S.r1(key, 5, fr["b0"], alt, {"c": (alt + 0.01 * np.sin(np.arange(len(alt))))}, True)   # контроль почти не хуже ступени, по точке — лучше? решает М17
    assert ctl_good["ctl"]["c"]["ok"] == (ctl_good["m17_alt"] <= ctl_good["ctl"]["c"]["m17"])
    better_ctl = S.r1(key, 5, fr["b0"] - 0.5, fr["b0"] - 0.3, {"c": fr["b0"]}, True)                # контроль лучше ступени по точке ⇒ (е) не прошла, шаг отвергнут
    assert not better_ctl["f_ctl"] and not better_ctl["pass"] and better_ctl["base_pass"]


def test_r1_rejects_worse_step_known_answer():
    fr = make_frame(22, nt=17, seed=2)
    out = S.r1(fr["key"], 22, fr["b0"], fr["b0"] - 0.5, {}, True)
    assert not out["pass"] and not out["a"] and not out["d"] and out["adv"] < 0


def test_r1_decision_uses_card_dm_not_old_method():
    fr = make_frame(5, nt=17, seed=9)
    out = S.r1(fr["key"], 5, fr["b0"], ST.f5c(fr["b0"], fr["hh"]), {}, True)
    L = _L(fr, ST.f5c(fr["b0"], fr["hh"]))
    assert out["p_dm"] == pytest.approx(S.dm_card(L, "B", "X", 5)["p1"]) and out["lag"] >= 4 and "p_old" in out
    assert out["d"] == (out["p_dm"] < S.P_MAX)                                # решает STAT_CARD, не p_old


def test_active_years_and_simplify_known_answer():
    fr = make_frame(5, nt=17, seed=1)
    alt = fr["b0"].copy()
    alt[pd.to_datetime(fr["key"]["date"]).dt.year.to_numpy() == 2019] += 0.01
    assert S.active_years(fr["key"], fr["b0"], alt) == [2019]
    same = S.simplify(fr["key"], 5, fr["b0"], fr["b0"])
    assert same["loss_pct"] == pytest.approx(0.0, abs=1e-12) and same["pass"]
    worse = S.simplify(fr["key"], 5, fr["b0"], fr["b0"] - 0.5)
    assert worse["loss_pct"] > 0.5 and not worse["pass"]
