"""T3C10H22: калибровка на своём ряде. Выбор (24) по порядку S.CALS; выбор — только dev (КЛ по full запрещена); R2 на известных ответах не двигается."""
from __future__ import annotations

import pandas as pd
import pytest

from models_v2.gl3v.t2s4 import sel
from models_v2.gl3v.t3c10h22 import cal, spec as S
from tests.gl3v_t3c10h22_helpers import caught, mutant


def row(m17: float, ok: bool = True) -> dict:
    return {"M17": m17, "rel_pct": 1.0 if ok else 0.0, "years_better": 4 if ok else 1, "dm_p1": 0.01 if ok else 0.5}


def test_cals_match_selection_variants_and_exclude_kl5_and_k1p():
    assert S.CALS == tuple(sel.VARIANTS) == ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")


def test_choose_simplest_within_tie():
    dev = {"KL1": row(0.5100), "KL2": row(0.5090), "KL6": row(0.5080)}
    assert cal.choose(dev) == "KL1"  # КЛ1 хуже лучшей на 0,39 % ≤ 0,5 %: самая простая
    dev = {"KL1": row(0.5200), "KL3": row(0.5100), "KL6": row(0.5000)}
    assert cal.choose(dev) == "KL6"  # КЛ1 и КЛ3 хуже лучшей более чем на 0,5 %
    dev = {"KL1": row(0.5000, ok=False), "KL2": row(0.5010)}
    assert cal.choose(dev) == "KL2"
    assert cal.choose({v: row(0.5, ok=False) for v in S.CALS}) == "KL0"


def test_mutation_order_reversed_caught():
    m = mutant("cal", ("    for v in S.CALS:\n        if v in ok and", "    for v in reversed(S.CALS):\n        if v in ok and"), tag="order")
    dev = {"KL1": row(0.5100), "KL2": row(0.5095), "KL6": row(0.5090)}

    def check(mod):
        assert mod.choose(dev) == "KL1"

    assert not caught(check, cal) and caught(check, m)


def _frame(tp_late: bool) -> pd.DataFrame:
    d = pd.to_datetime(["2021-06-01", "2021-06-02"])
    return pd.DataFrame({"date": d, "ticker": "AAA", "rv": 1e-4, "f": 1e-4, "tp": pd.to_datetime(["2021-12-30", "2022-01-03" if tp_late else "2021-12-31"])})


def test_selection_refuses_pairs_after_dev_cut():
    cal.assert_dev([_frame(False)])
    with pytest.raises(AssertionError):
        cal.assert_dev([_frame(True)])
    with pytest.raises(AssertionError):
        cal.rows_dev([_frame(True)], "t")


def test_mutation_selection_on_full_caught():
    m = mutant("cal", ("    late = [int((r[\"tp\"] > CUT_DEV).sum()) for r in raw]\n    assert not any(late)", "    late = [0 for r in raw]\n    assert not any(late)"), tag="full")
    assert caught(cal.assert_dev, [_frame(True)]) and not caught(m.assert_dev, [_frame(True)]), "мутант без отказа обязан пропускать кадры после 31.12.2021"


def test_kl0_is_raw_and_unknown_variant_fails():
    fc = _frame(False)
    assert cal.apply("KL0", [fc], "t")[0] is fc
    with pytest.raises(Exception):
        cal.apply("KLX", [fc], "t")


def test_r2_known_answer_better_candidate_passes_and_equal_fails():
    """Известный ответ: кандидат = база → эффект 0, не принята; кандидат с прогнозом ближе к RV (на всех зёрнах, годах, бумагах) → принята по (а), (д)."""
    import numpy as np
    rng = np.random.default_rng(0)
    d = pd.bdate_range("2017-01-02", "2021-12-30")
    rows = []
    for t in [f"T{i:02d}" for i in range(17)]:
        rv = np.exp(-8 + rng.normal(0, 0.5, len(d)))
        rows.append(pd.DataFrame({"date": d, "ticker": t, "rv": rv}))
    base0 = pd.concat(rows, ignore_index=True)
    base = [base0.assign(f=base0["rv"] * np.exp(np.random.default_rng(s).normal(0, 0.5, len(base0)))) for s in S.SEEDS]
    cand = [b.assign(f=b["rv"] * np.exp((np.log(b["f"] / b["rv"])) * 0.5)) for b in base]
    m_same, ok_same = cal.r2(base, base)
    m_bet, ok_bet = cal.r2(base, cand)
    assert abs(m_same["gain_pct"]) < 1e-9 and not ok_same
    assert m_bet["gain_pct"] > 1.0 and m_bet["seeds_all_better"] and m_bet["years_better"] == 5 and ok_bet
