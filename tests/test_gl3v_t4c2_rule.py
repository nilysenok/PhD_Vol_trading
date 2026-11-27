"""Р3-T4S: правило принятия по М17 dev (толкование (34)) — известный ответ, расхождение знаков с D1, отказ при ≠ 17 бумаг, пороги, мутанты.

Мутации (копии в scratchpad R3T4S): решение по D1 вместо М17; строгость М17 снята (меньше 17 бумаг молча); порог (а) 0,5 % → 0.
"""
import numpy as np
import pytest

from tests.gl3v_t4c2_helpers import caught, mutant, real, synth_frame
from tests.gl3v_t4c2_stage_helpers import thresholds_for_few_tickers  # noqa: F401

R = real("rule")
T17 = tuple(f"T{i:02d}" for i in range(17))


@pytest.fixture(scope="module")
def fr17():
    return synth_frame(1, T17)


def _series(fr, good: float):
    """База = цель + шум; альтернатива = цель + шум·good (good < 1 — лучше)."""
    rng = np.random.default_rng(5)
    lt = np.log(fr["y"].to_numpy())
    e = rng.normal(size=len(fr))
    return lt + 0.5 * e, lt + 0.5 * good * e


def test_better_alt_passes_all_thresholds_known_answer(fr17):
    b, a = _series(fr17, 0.5)
    r = R.r1(fr17, 5, b, a, b, a)
    assert r["a"] and r["b"] and r["c"] and r["d"] and r["e42"] and r["pass"] and r["tickers_better"] == 17 and r["years_better"] == 5
    assert r["adv"] > 0.05 and not r["sign_diverge"]
    assert abs(r["adv"] - (1 - r["m17_alt"] / r["m17_base"])) < 1e-15


def test_equal_alt_fails_a_and_b(fr17):
    b, _ = _series(fr17, 1.0)
    r = R.r1(fr17, 5, b, b, b, b)
    assert not r["a"] and not r["pass"] and r["adv"] == 0.0


def test_threshold_a_is_half_percent(fr17):
    b, a = _series(fr17, 1.0)
    lo = R.r1(fr17, 5, b, b - 0.0001 * np.sign(b - np.log(fr17["y"].to_numpy())), b, b)  # заведомо < 0,5 %
    assert not lo["a"]
    m = mutant("rule", ("ADV_MIN, YEARS_BETTER, YEAR_WORST, TICK_BETTER, P_MAX = R.ADV_MIN,", "ADV_MIN, YEARS_BETTER, YEAR_WORST, TICK_BETTER, P_MAX = 0.0,"),
               tag="adv0")
    assert m.r1(fr17, 5, b, b, b, b)["a"], "мутант с порогом 0 должен отличаться"


def _diverge_frame():
    """Бумага T16 — всего 30 строк в каждом году (остальные — ~260): пул строк D1 почти не видит её, М17 весит как остальные."""
    fr = synth_frame(2, T17)
    keep = np.ones(len(fr), bool)
    for t in T17[-1:]:
        ix = np.flatnonzero((fr["ticker"] == t).to_numpy())
        keep[ix] = False
        keep[ix[::40]] = True
    fr = fr[keep].reset_index(drop=True)
    rng = np.random.default_rng(6)
    lt = np.log(fr["y"].to_numpy())
    base = lt + 0.3 * rng.normal(size=len(fr))
    alt = base.copy()
    bad = (fr["ticker"] == T17[-1]).to_numpy()
    alt[~bad] = lt[~bad] + 0.8 * (base[~bad] - lt[~bad])  # ошибка ×0,8 (QLIKE ≈ ×0,64) на 16 бумагах
    alt[bad] = lt[bad] + 1.0  # у малой бумаги — потеря ≈ 0,32 на строку (вклад в М17 больше выигрыша)
    return fr, base, alt


def test_m17_decides_and_d1_sign_divergence_flagged():
    fr, b, a = _diverge_frame()
    r = R.r1(fr, 5, b, a, b, a)
    assert r["adv"] < 0 and r["adv_d1"] > 0 and r["sign_diverge"], (r["adv"], r["adv_d1"])
    assert not r["a"] and not r["pass"], "решение должно идти по М17, а не по D1"

    def check(m):
        x = m.r1(fr, 5, b, a, b, a)
        assert x["adv"] < 0, "решающий показатель — не М17"
    check(R)
    mut = mutant("rule", ('adv=float(1 - mm["X"] / mm["B"])', 'adv=float(1 - d1["X"] / d1["B"])'), tag="d1_decides")
    assert caught(check, mut), "решение по D1 вместо М17 не поймано"


def test_strict_refuses_when_not_17_tickers():
    fr = synth_frame(3, T17[:16])
    b = np.log(fr["y"].to_numpy()) + 0.2
    def check(m):
        try:
            m.r1(fr, 5, b, b, b, b)
        except R.M17.M17Refusal:
            return
        raise AssertionError("М17 при 16 бумагах не отказал")
    check(R)
    mut = mutant("rule", ("return M17.m17(T) if strict else T.mean(axis=0)", "return T.mean(axis=0)"), tag="no_strict")
    assert caught(check, mut), "М17 при 16 бумагах считается молча (мутант не пойман)"
    R.r1(fr, 5, b, b, b, b, strict=False)  # только синтетика: явный флаг


def test_controls_checked_by_m17_and_pick_simpler_within_tie(fr17):
    b, a = _series(fr17, 0.5)
    r = R.r1(fr17, 5, b, a, b, a, {"c": b})
    assert r["ctl"]["c"]["ok"] and r["f_ctl"]
    worse = R.r1(fr17, 5, b, b, b, b, {"c": a})  # контроль лучше альтернативы
    assert not worse["f_ctl"] and not worse["pass"]
    assert R.pick({"A": {"adv": 0.0300}, "B": {"adv": 0.0285}}, {"A": 4, "B": 2}) == "B"
    assert R.pick({"A": {"adv": 0.0300}, "B": {"adv": 0.0100}}, {"A": 4, "B": 2}) == "A"


def test_m17_years_equal_weight_over_tickers_known_answer():
    """Известный ответ: два бумаги с 1 и 3 строками; М17 = среднее средних бумаг, а не пул строк."""
    import pandas as pd
    L = pd.DataFrame({"ticker": ["A", "B", "B", "B"], "year": [2017] * 4, "s": [1.0, 3.0, 3.0, 3.0]})
    T = real("rule").M17.per_ticker(L, ["s"], [2017])
    assert float(T.mean(axis=0)["s"]) == 2.0 and float(L["s"].mean()) == 2.5
