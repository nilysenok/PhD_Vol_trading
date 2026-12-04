"""harj22: известный ответ на синтетике и мутанты (м1, м2, м4, м5, м7, м13, м15 карточки). Тест не ходит в сеть и не читает ряды."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.harj22 import bootm, known, meas, spec
from models_v2.gl3v.stat import boot as sboot


def test_known_answers_honest_pass():
    assert known.run() == []
    assert known.boot_check() == []


def test_synthetic_separates_the_three_averages():
    L, rows = known.syn_L()
    t = meas.yearly_totals(L, known.YEARS)
    Q, M, D2, D1 = m17._exact(rows, known.YEARS)
    assert abs(t["d1"] - float(D1)) < 1e-12 and abs(t["m17_full"] - float(M)) < 1e-12
    assert abs(t["mean_m17y"] - t["d1"]) > 1e-4 and abs(t["mean_m17y"] - t["m17_full"]) > 1e-4 and abs(t["d1"] - t["m17_full"]) > 1e-4


def test_mutation_loto_divides_by_17_caught():
    def bad(q):
        return pd.Series({t: (float(q.sum()) - float(x)) / len(q) for t, x in q.items()})
    assert known.run({"loto": bad})


def test_mutation_loto_excludes_two_tickers_or_keeps_in_denominator_caught():
    def bad(q):  # исключена не та бумага: сдвиг значений на одну позицию
        v = meas.loto(q)
        return pd.Series(np.roll(v.to_numpy(), 1), index=v.index)
    assert known.run({"loto": bad})


def test_mutation_by_ticker_weighted_by_rows_caught():  # м2
    def bad(L, years=spec.YEARS):
        s = L[L["year"].isin(list(years))]
        return s.groupby("ticker")["a"].mean() * 0 + s["a"].mean()
    assert known.run({"tickers_q": bad})


def test_mutation_without_year_drops_wrong_year_or_pooled_caught():  # м4, м5
    def wrong_year(L, years=spec.YEARS):
        v = meas.without_year(L, years)
        return pd.Series(v.to_numpy()[::-1], index=v.index)

    def pooled(L, years=spec.YEARS):
        return pd.Series({y: float(L[L["year"].isin([x for x in years if x != y])]["a"].mean()) for y in years})
    assert known.run({"without_year": wrong_year}) and known.run({"without_year": pooled})


def test_mutation_by_years_given_as_by_tickers_caught():
    """«По годам выдано за по бумагам»: столбец пула подменён М17_y (и наоборот) — ловится известным ответом."""
    def as_m17(L, years=spec.YEARS):
        y = meas.yearly(L, years)
        return y.assign(pooled=y["m17y"])

    def swapped_totals(L, years=spec.YEARS):
        t = meas.yearly_totals(L, years)
        return {**t, "d1": t["mean_m17y"], "mean_pooled": t["mean_m17y"]}
    assert known.run({"yearly": as_m17}) and known.run({"totals": swapped_totals})


def test_mutation_goal_boundary_ge_instead_of_gt_caught():  # м7
    assert known.run({"lose": lambda v: v >= spec.GOAL})
    assert known.run({"lose": lambda v: v > 0.97 * spec.GOAL})


def _block1(pair, h, B, seed, chunk=500):
    """Мутант: iid-блок 1 вместо 44 (даты целиком, но без блоков)."""
    A, Bm, P, D = sboot.wide(pair)
    T, rng = len(D), np.random.default_rng(seed)
    for s in range(0, B, chunk):
        c = min(chunk, B - s)
        W = np.stack([np.bincount(row, minlength=T) for row in sboot.stationary_indices(T, 1, c, rng)]).astype(float)
        cnt = W @ P
        yield (W @ D) / T, 100.0 * (((W @ A) / cnt).mean(axis=1) / ((W @ Bm) / cnt).mean(axis=1) - 1.0)


def _by_ticker(pair, h, B, seed, chunk=500):
    """Мутант: единица выборки — бумага, а не дата (все даты бумаги вместе)."""
    A, Bm, P, D = sboot.wide(pair)
    qa = A.sum(axis=0) / P.sum(axis=0)
    rng = np.random.default_rng(seed)
    for s in range(0, B, chunk):
        c = min(chunk, B - s)
        idx = rng.integers(0, A.shape[1], size=(c, A.shape[1]))
        yield np.zeros(c), 100.0 * (qa[idx].mean(axis=1) - 1.0)


def test_mutation_block1_and_tickers_instead_of_dates_caught():  # м13
    assert known.boot_check(_block1) and known.boot_check(_by_ticker)


def test_mutation_other_seed_or_unfixed_seed_caught():  # м14
    L, _ = known.boot_syn()
    a, b = bootm.m17_star(L, 22, 40, spec.SEED), bootm.m17_star(L, 22, 40, spec.SEED + 1)
    assert np.array_equal(a, bootm.m17_star(L, 22, 40, spec.SEED)) and not np.array_equal(a, b)


def test_resample_equals_direct_reference_on_same_indices():
    """Те же индексы (seed, блок 44): прямой счёт М17* по выбранным датам равен `1 + Λ*/100` из `resample` — блок и единица выборки закреплены."""
    L, _ = known.boot_syn(T=400)
    got = bootm.m17_star(L, 22, 30, 3)
    A, _, P, _ = sboot.wide(bootm._pair(L))
    idx = sboot.stationary_indices(len(A), sboot.mean_block(22), 30, np.random.default_rng(3))
    ref = np.array([(A[i].sum(axis=0) / P[i].sum(axis=0)).mean() for i in idx])
    assert np.max(np.abs(got - ref)) < 1e-12
    assert sboot.mean_block(22) == 44 and sboot.mean_block(11) == 22 and sboot.mean_block(44) == 88


def test_unit_identity_equals_m17_on_synthetic():  # м15
    L, _ = known.boot_syn(T=300)
    L = L[np.random.default_rng(1).random(len(L)) > 0.1]  # у бумаг разное число строк: тождество не должно зависеть от этого
    assert L.groupby("ticker").size().nunique() > 1
    assert abs(bootm.unit_identity(L) - meas.m17_of(L, L["year"].unique())) < 1e-12
