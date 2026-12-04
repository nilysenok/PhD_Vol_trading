"""Лист В2-H22A: якоря долгого уровня — окна по сессиям СВОЕЙ бумаги, строго по день d. Мутанты: окно по строкам панели; окно с днём d+1; порча RV после d.

Малые окна (10 / 20, не меньше 5 наблюдений) — только для скорости; формула окна та же, что у боевых 252 / 504 / 126.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import anchors

KW = {"win_m": 10, "win_g": 20, "minobs": 5}


def panel(corrupt_from_row: int | None = None) -> pd.DataFrame:
    """A — 60 сессий, B — 45 сессий с ДРУГИМ календарём (пропущены дни); rv различимы по бумаге."""
    da = pd.bdate_range("2016-01-04", periods=60)
    db = pd.bdate_range("2016-01-04", periods=70)[[i for i in range(70) if i % 14 != 5]][:45]
    ra, rb = np.arange(1.0, 61.0), 100.0 * np.arange(1.0, 46.0)
    if corrupt_from_row is not None:
        ra[corrupt_from_row:] *= 50
    return pd.concat([pd.DataFrame({"date": da, "ticker": "A", "rv": ra}), pd.DataFrame({"date": db, "ticker": "B", "rv": rb})], ignore_index=True)


def expected(rv: np.ndarray, win: int, geo: bool) -> np.ndarray:
    """Независимый расчёт по определению: среднее последних win значений своей бумаги по день k (не меньше 5)."""
    out = np.full(len(rv), np.nan)
    for k in range(len(rv)):
        w = rv[max(0, k - win + 1): k + 1]
        if len(w) >= KW["minobs"]:
            out[k] = np.exp(np.log(w).mean()) if geo else w.mean()
    return out


def test_anchor_known_answer_per_ticker_own_sessions():
    R = anchors.roll_anchors(panel(), **KW)
    for t, geo_win in (("A", 20), ("B", 20)):
        s = R[R["ticker"] == t].sort_values("date")
        np.testing.assert_allclose(s["am"].to_numpy(), expected(s["rv"].to_numpy(), 10, False), rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(s["ag"].to_numpy(), expected(s["rv"].to_numpy(), geo_win, True), rtol=1e-12, equal_nan=True)


def test_pairs_of_target_is_h_sessions_of_own_ticker():
    P = anchors.pairs_of(anchors.roll_anchors(panel(), **KW), h=3)
    b = P[P["ticker"] == "B"].sort_values("date").reset_index(drop=True)
    assert b.loc[0, "y"] == b.loc[3, "rv"] and b.loc[0, "tp"] == b.loc[3, "date"] and b["tp"].iloc[-3:].isna().all()


def _rows_mutant(P, win_m=10, win_g=20, minobs=5):  # мутант: окно по строкам панели без разделения бумаг
    P = P.sort_values(["ticker", "date"]).reset_index(drop=True)
    P["am"] = P["rv"].rolling(win_m, min_periods=minobs).mean()
    P["ag"] = np.exp(np.log(P["rv"]).rolling(win_g, min_periods=minobs).mean())
    return P


_REAL = anchors.roll_anchors


def _plus_one_mutant(P, **kw):  # мутант: окно заканчивается строкой d+1
    R = _REAL(P, **kw)
    R[["am", "ag"]] = R.groupby("ticker", sort=False)[["am", "ag"]].shift(-1)
    return R


def _matches_known_answer(fn) -> bool:
    R = fn(panel(), **KW)
    for t in ("A", "B"):
        s = R[R["ticker"] == t].sort_values("date")
        if not np.allclose(s["am"].to_numpy(), expected(s["rv"].to_numpy(), 10, False), rtol=1e-12, equal_nan=True):
            return False
    return True


def test_mutant_anchor_by_panel_rows_is_caught():
    assert _matches_known_answer(_REAL)
    assert not _matches_known_answer(_rows_mutant)
    print("MUTANT-CAUGHT: якорь по строкам панели, а не по сессиям бумаги")


def test_mutant_window_with_day_d_plus_1_is_caught():
    assert not _matches_known_answer(_plus_one_mutant)
    print("MUTANT-CAUGHT: окно якоря включает день d+1")


def _changed_up_to(fn, k0: int) -> bool:
    """Портим rv бумаги A с сессии k0: якоря строк A до k0−1 включительно обязаны остаться прежними побитно."""
    a, b = fn(panel(), **KW), fn(panel(corrupt_from_row=k0), **KW)
    ka, kb = a[a["ticker"] == "A"].reset_index(drop=True), b[b["ticker"] == "A"].reset_index(drop=True)
    return not (np.array_equal(ka["am"].to_numpy()[:k0], kb["am"].to_numpy()[:k0], equal_nan=True)
                and np.array_equal(ka["ag"].to_numpy()[:k0], kb["ag"].to_numpy()[:k0], equal_nan=True))


def test_corruption_after_d_does_not_change_anchor_of_day_d_and_mutants_are_caught():
    assert not _changed_up_to(_REAL, 40)
    assert _changed_up_to(_plus_one_mutant, 40)
    print("MUTANT-CAUGHT: порча RV после d меняет якорь дня d (окно с d+1)")
