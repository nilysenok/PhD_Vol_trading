"""HARJ-POD, тест 2019 отдельным прогоном на синтетике с известным ответом: закон A действует, если дата цели пары не в 2018 году, закон B — если в 2018. Правильный отдельный прогон (обучение — дата 2014–2017
и цель ≤ 31.12.2017) учится на законе A и попадает в факт 2019 года точно; срез общего ряда (якорь 2019 берёт пары с целью в январе 2018) и любая примесь 2018 года ломают совпадение."""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_pod import pd_dvizhok as E, pd_metr as M, pd_spec as S
from tests.s_harj_pod_kit import cell, load_mutant, load_mutant2, killed, panel

DV = "models_v2.gl3v.harj_pod.pd_dvizhok"
H = 5


def target_in_2018(days, tp):
    return pd.DatetimeIndex(tp).year == 2018


@functools.lru_cache(maxsize=None)
def P():
    return panel(0.5, alt=target_in_2018)


def run_separate(mod, p, c, h):
    return mod.run_test(p, c, h)


def run_common_slice(p, c, h):
    """Мутант «тест 2019 — срез общего ряда»: прогнозы 2019 года якоря 2019 общего ряда (обучение — дата ≤ 31.12.2017, цель закрыта до 01.01.2019)."""
    fr, _ = E.forecast(p, c, h, "dev")
    return fr[pd.to_datetime(fr["date"]).dt.year.isin([2018, 2019])].reset_index(drop=True), {}


def check_exact_2019(run, c=None) -> pd.DataFrame:
    c = c or cell(0.5)
    fr, info = run(P(), c, H)
    y19 = fr[(pd.to_datetime(fr["date"]).dt.year == 2019) & ~fr["repl"]]
    assert len(y19) > 3000, len(y19)
    rel = np.abs(y19["f"] / y19["rv"] - 1).max()
    assert rel < 1e-6, f"тест 2019 не попал в факт: {rel:.2e}"
    return fr


def test_separate_run_learns_only_law_a_and_hits_2019():
    fr = check_exact_2019(lambda p, c, h: run_separate(E, p, c, h))
    _, info = E.run_test(P(), cell(0.5), H)
    assert info["_train"]["max_date"] <= "2017-12-31" and info["_train"]["max_tp"] <= "2017-12-31"
    assert set(pd.to_datetime(fr["date"]).dt.year) == {2018, 2019}, "в кадре — валидация 2018 и тест 2019"


def test_common_series_slice_differs_from_separate_run():
    sep, _ = E.run_test(P(), cell(0.5), H)
    com, _ = run_common_slice(P(), cell(0.5), H)
    a, b = (x[pd.to_datetime(x["date"]).dt.year == 2019].set_index(["ticker", "date"])["f"] for x in (sep, com))
    assert np.abs(a / b.loc[a.index] - 1).max() > 1e-6, "срез общего ряда не отличается от отдельного прогона: тест различения пуст"


def test_mutant_test2019_is_slice_of_common_series():
    assert killed(check_exact_2019, run_common_slice)


M_MASK = ("& (tp <= np.datetime64(pd.Timestamp(S.TRAIN_END)))", "")
M_SPLIT = ('d1 > pd.Timestamp("2017-12-31") or t1 > pd.Timestamp("2017-12-31")', "False")


def test_mutant_target_after_2017_in_training_caught_by_split_check():
    m = load_mutant(DV, *M_MASK, "tp1")
    assert killed(check_exact_2019, lambda p, c, h: m.run_test(p, c, h))


def test_mutant_target_after_2017_in_training_changes_numbers():
    m = load_mutant2(DV, [M_MASK, M_SPLIT], "tp2")
    try:
        check_exact_2019(lambda p, c, h: m.run_test(p, c, h))
    except AssertionError as e:
        assert "не попал в факт" in str(e)
        return
    raise AssertionError("мутант не пойман")


def test_mutant_2018_pairs_in_training():
    m = load_mutant2(DV, [M_MASK, M_SPLIT, ("d - pd.DateOffset(years=1)", "d")], "y2018")
    try:
        check_exact_2019(lambda p, c, h: m.run_test(p, c, h))
    except AssertionError as e:
        assert "не попал в факт" in str(e)
        return
    raise AssertionError("мутант не пойман")


def test_mutant_pooled_estimation_in_test_run():
    m = load_mutant(DV, "i = tr[tk[tr] == t]", "i = tr", "pool2")
    assert killed(check_exact_2019, lambda p, c, h: m.run_test(p, c, h))


def test_window_counts_back_from_end_of_2017():
    """Окно 2 года в тесте 2019: обучение от 01.01.2016 (D − 1 год − 2 года), не от начала данных."""
    c = cell(0.5, okno=2)
    fr = check_exact_2019(lambda p, c_, h: E.run_test(p, c_, h), c)
    _, info = E.run_test(P(), c, H)
    assert "2016-01-01" <= info["_train"]["min_date"] <= "2016-01-08", info["_train"]
    m = load_mutant(DV, "return m if lo is None else m & (date >= np.datetime64(lo))", "return m", "nowin")
    assert killed(check_exact_2019, lambda p, c_, h: m.run_test(p, c_, h), c)


def test_metric_selects_years_and_uses_filter_free_column():
    d = pd.DataFrame({"date": pd.to_datetime(["2018-03-01"] * 17 + ["2019-03-01"] * 17), "ticker": list(S.TICKERS) * 2,
                      "rv": 1.0, "f": [1.0] * 17 + [2.0] * 17, "tp": pd.to_datetime("2019-04-01"), "f_nof": 1.0})
    assert abs(M.m17_years(d, [2018])) < 1e-12 and M.m17_years(d, [2019]) > 0.05
    assert abs(M.m17_years(d, [2019], nof=True)) < 1e-12, "ряд без замен берётся из f_nof"
