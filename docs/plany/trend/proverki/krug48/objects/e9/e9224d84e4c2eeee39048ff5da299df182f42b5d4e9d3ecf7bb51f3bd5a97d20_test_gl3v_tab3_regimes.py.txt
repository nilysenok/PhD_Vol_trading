"""Р4-TAB3c: блок В9 (режимы по терцилям RV рынка, пороги по данным ≤ t); В10 и Е10 — строки «передача»."""
import numpy as np
import pandas as pd

from models_v2.gl3v.tab3 import blocks, regimes, spec


def test_known_answer_increasing_series_is_always_high_after_history():
    got = regimes.day_regimes(np.arange(1.0, 10.0), min_past=3)
    assert list(got) == [-1, -1, 2, 2, 2, 2, 2, 2, 2]
    low = regimes.day_regimes(np.array([9.0, 8, 7, 6, 5, 4, 3, 2, 1]), min_past=3)
    assert list(low) == [-1, -1, 0, 0, 0, 0, 0, 0, 0]
    assert regimes.day_regimes(np.array([1.0, 3, 2, 3, 2.0]), min_past=3)[3] == 1  # past 1,2,3,3: q = (2, 3); 3 в (2; 3] — средний


def test_nan_day_is_undefined():
    m = np.array([1.0, 2, np.nan, 3, 4])
    assert regimes.day_regimes(m, min_past=2)[2] == -1


def _whole_sample_mutant(m, min_past):
    q1, q2 = np.quantile(m[np.isfinite(m)], (1 / 3, 2 / 3))
    return np.array([-1 if i < min_past - 1 else (0 if v <= q1 else 2 if v > q2 else 1) for i, v in enumerate(m)])


def test_pit_future_values_do_not_change_past_labels_and_whole_sample_mutant_is_caught():
    rng = np.random.default_rng(1)
    m = rng.lognormal(size=60)
    m2 = m.copy()
    m2[40:] *= 50.0
    assert (regimes.day_regimes(m, 5)[:40] == regimes.day_regimes(m2, 5)[:40]).all()
    assert not (_whole_sample_mutant(m, 5)[:40] == _whole_sample_mutant(m2, 5)[:40]).all()  # мутант течёт: тот же тест его ловит


def test_market_rv_uses_previous_date_target_and_labels_start_after_history():
    d = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"] * 2)
    k = pd.DataFrame({"date": d, "ticker": list("ABCDEF"), "rv": [1.0, 3.0, 5.0, 3.0, 5.0, 7.0]})
    k["ticker"] = ["A"] * 3 + ["B"] * 3
    m = regimes.market_rv(k)
    assert np.isnan(m.iloc[0]) and list(m.iloc[1:]) == [2.0, 4.0]  # RV рынка дня d = среднее цели предыдущей даты


def test_blocks_v10_and_e10_are_transfer_lines_with_what_is_needed():
    assert "передача: нужен расчёт" in blocks.v10()[0] and "цикл → файл ряда" in blocks.v10()[0]
    e = blocks.e_blocks.__code__.co_consts
    assert any(isinstance(c, str) and "Е10" in c and "передача: нужен расчёт" in c for c in e)


def test_real_v9_written_for_every_h_and_counts_consistent():
    text = (spec.TAB / "TAB_ITOG_BLOCKS.md").read_text(encoding="utf-8")
    for h in spec.HS:
        assert f"h = {h}; строк: низкий" in text
    assert "**В9** — по режимам волатильности (диагностика" in text and "**В10**" in text and "**Е10**" in text
