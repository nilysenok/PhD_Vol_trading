"""Лист H22: бутстрап М17 (`xgbfix/h22_boot`) — известные ответы на синтетике, детерминизм, число выборок, граница «≥»."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.xgbfix import h22_boot as B

TICK = [f"T{k:02d}" for k in range(17)]


def const_L(c: float, n_dates: int = 60, years=(2017, 2018, 2019)) -> pd.DataFrame:
    """17 бумаг × n_dates дат, потеря всюду c; год — по порядку дат."""
    d = pd.bdate_range("2017-01-02", periods=n_dates)
    L = pd.DataFrame([(x, t) for x in d for t in TICK], columns=["date", "ticker"])
    L["rv"], L["a"] = 1.0, c
    L["year"] = np.array(years)[(L["date"].rank(method="dense").astype(int) - 1) * len(years) // n_dates]
    return L


def assert_boot_known(boot) -> None:
    """Проверки известного ответа бутстрапа для модуля `boot` (оригинал или мутант)."""
    L = const_L(1.0)
    for B_ in (700, 1200):
        x = boot.dates(L, 7, B_, seed=5)
        assert len(x) == B_  # N выборок ровно B (не кратно пачке 500)
        assert np.all(x == 1.0)  # постоянная потеря: М17* = 1 в каждой выборке
    assert boot.share_ge(np.full(10, 1.0), 1.0) == 1.0  # граница включительно: ≥, не >
    assert boot.share_ge(np.array([0.9, 1.0, 1.1, np.nan]), 1.0) == 0.5  # nan не засчитывается, знаменатель — все выборки
    assert boot.share_ge(boot.dates(L, 7, 300, seed=1), 1.0) == 1.0


def test_boot_known_answers() -> None:
    assert_boot_known(B)


def test_dates_deterministic_and_seed_dependent() -> None:
    rng = np.random.default_rng(3)
    L = const_L(1.0)
    L["a"] = rng.uniform(0.5, 2.0, len(L))
    a, b = B.dates(L, 7, 600, seed=11), B.dates(L, 7, 600, seed=11)
    assert a.tobytes() == b.tobytes()  # два прогона — побитно одно и то же
    assert B.dates(L, 7, 600, seed=12).tobytes() != a.tobytes()
    assert abs(float(a.mean()) - float(L.groupby("ticker")["a"].mean().mean())) < 0.05  # среднее по выборкам около М17 выборки


def test_years_known_answer_from_explicit_draws() -> None:
    L = const_L(1.0)
    L["a"] = L["year"].map({2017: 1.0, 2018: 2.0, 2019: 4.0})  # потеря зависит только от года
    n = L.groupby("year").size().to_numpy(float) / 17
    x = B.years(L, 200, seed=9)
    idx = np.random.default_rng(9).integers(0, 3, size=(200, 3))
    w = np.stack([np.bincount(r, minlength=3) for r in idx]).astype(float)
    exp = (w * n * np.array([1.0, 2.0, 4.0])).sum(1) / (w * n).sum(1)
    assert np.allclose(x, exp, rtol=0, atol=1e-12)


def test_tickers_known_answer() -> None:
    q = pd.Series(np.arange(1, 18, dtype=float), index=TICK)
    x = B.tickers(q, 300, seed=4)
    idx = np.random.default_rng(4).integers(0, 17, size=(300, 17))
    assert np.allclose(x, (idx + 1).mean(axis=1), rtol=0, atol=1e-12)


def test_summary_counts_invalid_and_share() -> None:
    s = B.summary(np.array([0.5, 1.1, 1.2, np.nan, 1.0]), 1.1)
    assert s["B"] == 5 and s["n_invalid"] == 1 and s["share_ge"] == 0.4 and abs(s["mean"] - 0.95) < 1e-12


def test_main_constants_are_the_preregistered_ones() -> None:
    assert (B.SEED, B.B_MAIN, B.BLOCK_MAIN, B.BLOCKS_REF, B.MAX_SHARE) == (2811, 9999, 44, (22, 126), 0.10)
