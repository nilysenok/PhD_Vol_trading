"""Р5-T4C5: слой уровня Λ (Λ1 = c8_level по (78), Λ2c, Λ2s) — известные ответы, PIT, мутанты № 10, 11, 23 карточки C5."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t1c8 import c8_level as L8
from models_v2.gl3v.t4c5 import lam as LM

DAYS = pd.bdate_range("2018-01-01", periods=420)


def _panel(sd: dict, seed: int = 0) -> pd.DataFrame:
    rng, rows = np.random.default_rng(seed), []
    for t, s in sd.items():
        e = rng.normal(0.0, s, len(DAYS) - 1)
        for i in range(len(DAYS) - 1):
            rows.append((DAYS[i], t, DAYS[i + 1], 1e-4 * np.exp(e[i]), np.log(1e-4)))
    return pd.DataFrame(rows, columns=["date", "ticker", "tp", "y", "lf"]).sort_values(["date", "ticker"]).reset_index(drop=True)


def test_zero_noise_gives_multiplier_one_and_early_rows_untouched():
    f = _panel({"A": 0.0, "B": 0.0})
    assert np.allclose(LM.lam2c(f), f["lf"])
    g = _panel({"A": 1.0, "B": 0.1})
    assert np.array_equal(LM.lam2c(g)[: 2 * 200], g["lf"].to_numpy()[: 2 * 200])         # до 250 закрытых сессий пула множитель 1


def test_noisy_ticker_up_quiet_down_and_s_control_swaps_them():
    g = _panel({"A": 1.0, "B": 0.1})
    last = g["date"] == g["date"].max()
    d_c = (LM.lam2c(g) - g["lf"].to_numpy())[last.to_numpy()]
    d_s = (LM.lam2s(g) - g["lf"].to_numpy())[last.to_numpy()]
    assert d_c[0] > 0.05 > -0.05 > d_c[1]                                      # A шумная — выше, B тихая — ниже
    assert d_s[0] == pytest.approx(d_c[1]) and d_s[1] == pytest.approx(d_c[0])   # Λ2s: s² чужой бумаги


def test_cap_ln2_is_binding():
    g = _panel({"A": 4.0, "B": 0.0})
    assert (LM.lam2c(g) - g["lf"].to_numpy()).max() == pytest.approx(np.log(2.0))   # снятая граница — мутант


def test_pit_future_pairs_do_not_change_past_multiplier():
    g = _panel({"A": 1.0, "B": 0.3}, seed=1)
    cut = DAYS[380]
    h = g.copy()
    h.loc[h["date"] >= cut, "y"] *= 50.0                                          # пары, закрытые строго после cut
    a, b = LM.lam2c(g), LM.lam2c(h)
    past = (g["date"] <= cut).to_numpy()
    assert np.array_equal(a[past], b[past])                                      # «закрыто + 1» или EWMA с текущей парой изменили бы прошлое
    assert not np.array_equal(a, b)


def test_uses_errors_of_own_series_not_of_other():
    a, b = _panel({"A": 1.0, "B": 0.1}, seed=2), _panel({"A": 0.1, "B": 1.0}, seed=2)
    assert (LM.lam2c(a)[-2:] - a["lf"].to_numpy()[-2:]).argmax() == 0
    assert (LM.lam2c(b)[-2:] - b["lf"].to_numpy()[-2:]).argmax() == 1             # те же прогнозы, другие ошибки — другой слой


def test_lam1_is_the_single_c8_definition_and_skips_calibrated_series():
    g = _panel({"A": 1.0, "B": 0.1}, seed=3)
    out = LM.lam1(g)
    for t in ("A", "B"):
        m = g["ticker"] == t
        d = pd.DataFrame({"date": g["date"][m], "ticker": t, "rv": g["y"][m], "f": np.exp(g["lf"][m]), "tp": g["tp"][m]})
        assert np.array_equal(out[m.to_numpy()], np.log(L8.apply(d, "var")["f"].to_numpy(float)))
    assert not np.array_equal(out, g["lf"].to_numpy())
    assert np.array_equal(LM.lam1(g, calibrated=True), g["lf"].to_numpy())        # № 11: Λ1 поверх КЛ — двойная поправка
