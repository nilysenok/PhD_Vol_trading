"""L2: проверка неустойчивости W3_RiskParity (l2_w3_shum.py) и неизменность расчёта по умолчанию."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_S = Path(__file__).resolve().parents[2] / "scripts" / "diap"
sys.path.insert(0, str(_S))

import l2_vesa as V  # noqa: E402
import l2_w3_shum as W  # noqa: E402


def _train(rank=3, n=17, rows=300):
    rng = np.random.default_rng(0)
    f = rng.normal(size=(rows, rank))
    return pd.DataFrame(f @ rng.normal(size=(rank, n)) * 1e-3)  # ранг ковариации = rank < n


def test_weights_po_umolchaniyu_ne_izmenilis():
    tr = _train()
    a, b = V.weights(tr), V.weights(tr, reg=1e-10, rng=None, shum=0.0)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_shum_i_regulyarizaciya_menyayut_W3_na_vyrozhdennoj_kovariacii_no_ne_W1_W2():
    tr = _train()
    base = V.weights(tr)["W3_RiskParity"]
    noisy = V.weights(tr, rng=np.random.default_rng(1), shum=W.SHUM)
    assert np.abs(noisy["W3_RiskParity"] - base).max() > 1e-9  # шум 1e-15 двигает веса (на синтетике слабо; на реальных — до Шарпа ±0,5)
    np.testing.assert_array_equal(noisy["W2_InvVol"], V.weights(tr)["W2_InvVol"])
    assert np.abs(V.weights(tr, reg=1e-9)["W3_RiskParity"] - base).max() > 1e-6


def test_tablica_20_zeren_i_4_regulyarizacii_na_sinteticheskih_pozicijah():
    rng = np.random.default_rng(2)
    dts = pd.bdate_range("2021-06-01", "2025-12-30")
    rows = [pd.DataFrame({"date": dts, "ticker": f"T{i}", "strategy": "S5", "position": p,
                          "daily_gross_return": p * rng.normal(0, 0.01, len(dts))})
            for i in range(6) for p in [np.where(rng.random(len(dts)) < 0.1, 1.0, 0.0)]]
    d = pd.concat(rows, ignore_index=True)
    rf = pd.Series(0.1, index=pd.date_range("2021-01-01", "2026-02-03"))
    out = pd.DataFrame(W.stroki("S5", "C", d, rf))
    assert (out["tip"] == "shum_1e-15").sum() == 20 and (out["tip"] == "regulyarizaciya").sum() == 4
    assert out["sharpe"].dropna().map(np.isfinite).all()
