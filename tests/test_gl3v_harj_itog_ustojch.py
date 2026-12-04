"""HARJ-ITOG: устойчивость на синтетике с известным ответом: «без года», «без бумаги», выходы из коридора, бутстрап детерминирован; мутанты (перепутанный знак, не тот год)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_itog import it_metr as M, it_spec as S, it_ustojch as U


def qlike(c: float) -> float:
    r = 1.0 / c
    return r - np.log(r) - 1.0


def frame(c: float = 1.3, bad_year: int = 2020, c_bad: float = 0.2, bad_ticker: str = "SBER", c_t: float = 0.1) -> pd.DataFrame:
    """17 бумаг × рабочие дни 2017–2025 (каждый пятый день); F = c·RV: потеря строки постоянна. Год `bad_year` — F = c_bad·RV у всех бумаг; бумага `bad_ticker` — F = c_t·RV во все годы."""
    days = pd.bdate_range("2017-01-02", "2025-12-30")[::5]
    rng = np.random.default_rng(3)
    rows = []
    for t in S.TICKERS:
        rv = rng.uniform(1e-3, 2e-3, len(days))
        k = np.where(days.year == bad_year, c_bad, c)
        k = np.where(np.full(len(days), t == bad_ticker), c_t, k) if t == bad_ticker else k
        rows.append(pd.DataFrame({"date": days, "ticker": t, "rv": rv, "f": rv * k}))
    return pd.concat(rows, ignore_index=True)


def test_known_answer_without_year_and_ticker():
    fr = frame()
    L = M.loss_table(fr)
    wy, wt = M.without_year(L), M.without_ticker(L)
    n_y = (pd.bdate_range("2017-01-02", "2025-12-30")[::5].year == 2020).mean()
    q_ok, q_bad_y, q_bad_t = qlike(1.3), qlike(0.2), qlike(0.1)
    # без плохого года остальные бумаги: 16 по q_ok и SBER по q_bad_t
    assert wy[2020] == pytest.approx((16 * q_ok + q_bad_t) / 17)
    # без хорошей бумаги: в остальных 16 — доля плохого года n_y и бумага SBER
    t0 = (1 - n_y) * q_ok + n_y * q_bad_y
    assert wt["AFLT"] == pytest.approx((15 * t0 + q_bad_t) / 16)
    assert wt["SBER"] == pytest.approx(t0)
    assert set(wy) == set(S.YEARS) and set(wt) == set(S.TICKERS)


def test_exits_count_matches_recompute():
    L = M.loss_table(frame())
    wy, wt = M.without_year(L), M.without_ticker(L)
    h = 1
    lo, hi = S.CORRIDOR[h]
    assert M.exits(wy, h) == sum(not (lo <= v <= hi) for v in wy.values())
    assert M.exits(wt, h) == sum(not (lo <= v <= hi) for v in wt.values())
    y, t = U.jackknife(L, h)
    assert y.attrs["выходов"] == M.exits(wy, h) and t.attrs["выходов"] == M.exits(wt, h)
    assert int((~y["в_коридоре"]).sum()) == y.attrs["выходов"]
    assert y.attrs["выходов"] + sum(lo <= v <= hi for v in wy.values()) == len(wy)  # выходы и попадания не пересекаются и дают все исключения


def test_mutant_wrong_year_excluded():
    L = M.loss_table(frame())
    wy = M.without_year(L)
    assert abs(wy[2020] - wy[2019]) > 0.01  # исключение «не того» года заметно


def test_bootstrap_deterministic(monkeypatch):
    monkeypatch.setattr(S, "BOOT_B", 300)
    L = M.loss_table(frame())
    a, b = U.boot_values(L), U.boot_values(L)
    assert np.array_equal(a, b, equal_nan=True) and len(a) == 300
    monkeypatch.setattr(S, "BOOT_SEED", 2812)
    assert not np.array_equal(a, U.boot_values(L), equal_nan=True)
    s = U.boot_summary(a, M.m17_of(frame()), 1)
    assert s["B"] == 300 and 0.0 <= s["доля_в_коридоре"] <= 1.0 and s["p2_5"] <= s["p10"] <= s["p50"] <= s["p90"] <= s["p97_5"]


def test_boot_summary_known_answer():
    x = np.array([0.40, 0.46, 0.50, 0.60, np.nan])
    s = U.boot_summary(x, 0.5, 1)
    assert s["невалидных"] == 1 and s["доля_в_коридоре"] == 0.5 and s["доля_М17_не_выше_цели"] == 0.5  # цель h1 = 0.480: 0.40 и 0.46
