"""HARJ-DEFEKT, мутанты (каждый обязан ловиться известным ответом): «окно 21 вместо 22», «цель не проверена», «порог ln 5 заменён на ln 1,5» (рыночный обвал ложно дефект), «знак перепутан»
(правило только на рост цены), «пустая лента» и «нулевой объём (rv = 0)» не ломают скан."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_defekt import rule, skan
from tests.test_gl3v_harj_defekt_known import CRASH, DAYS, J, expected, synth


def _known(pr: pd.DataFrame, h: int) -> bool:
    got = set(pr["дата_t"].map(lambda x: int(np.searchsorted(DAYS, x))))
    return got == expected(h) and len(pr) == 23


def test_baseline_passes_known():
    p = rule.sort_panel(synth())
    d = rule.defect_days(p)
    assert all(_known(rule.pair_rows(p, d, h), h) for h in (1, 5, 22))


def test_mutant_window_21_caught():
    p = rule.sort_panel(synth())
    d = rule.defect_days(p)
    assert not any(_known(rule.pair_rows(p, d, h, win=21), h) for h in (1, 5, 22))


def test_mutant_target_not_checked_caught():
    p = rule.sort_panel(synth())
    d = rule.defect_days(p)
    assert not any(_known(rule.pair_rows(p, d, h, check_target=False), h) for h in (1, 5, 22))


def test_mutant_low_threshold_flags_crash():
    p = rule.sort_panel(synth())
    d = rule.defect_days(p, thr=float(np.log(1.2)))
    assert len(d) > 1 and (d["date"] == DAYS[CRASH]).any()  # мутант ловится: правило ln 5 даёт ровно один день


def test_sign_swap_caught():
    """Консолидация вниз (цена ÷107, обратное дробление) тоже дефект; правило по модулю, а не только на рост."""
    p = rule.sort_panel(synth(defect_at=None, crash=False))
    p.loc[(p["ticker"] == "T03") & (p["date"] >= DAYS[J]), "close"] /= 107.0
    d = rule.defect_days(p)
    assert list(d["ticker"]) == ["T03"] and d["lnr"].iloc[0] < 0


def test_empty_and_zero_volume():
    empty = rule.sort_panel(synth().iloc[0:0])
    assert len(rule.defect_days(empty)) == 0 and len(rule.all_pairs(empty, rule.defect_days(empty))) == 0
    p = rule.sort_panel(synth())
    p["rv"] = 0.0  # нулевая RV: медиана 0, отношение к медиане не должно ронять скан и не даёт дефектов сверх правила
    sc = skan.scan(p)
    assert (sc["раздел"] == "а").sum() == 1
