"""Тестировщик HT, G3: таблица 3 (точность парных разностей) — известный ответ: sd, HAC-SE, ρ1, n_eff, n_req при h = 0,25 / 0,5 / 0,885 / 3,12 %; выборка без 24.02.2022."""
import math

import numpy as np
import pytest

import s18_dre_helpers as X

H = X.HT


@pytest.fixture(scope="module")
def case():
    ls, tp, _ = X.syn(6)
    return ls, tp, H.t3(ls, tp)


def test_four_rows_pairs_and_samples(case):
    ls, tp, t3 = case
    assert list(t3["pair"]) == ["DRe−" + H.W9] * 2 + ["DRe−" + H.DRR] * 2
    assert list(t3["n"]) == [len(tp), len(tp) - 1] * 2 and [s.split(" (")[0] for s in t3["sample"]][1].startswith("без 24.02.2022")


@pytest.mark.parametrize("i,base,drop", [(0, H.W9, False), (1, H.W9, True), (2, H.DRR, False), (3, H.DRR, True)])
def test_known_answer_against_own_formulas(case, i, base, drop):
    ls, tp, t3 = case
    keep = np.asarray(tp != X.DAY) if drop else np.ones(len(tp), bool)
    a, b = ls[H.DRE][keep], ls[base][keep]
    d, n = a - b, int(keep.sum())
    s2, lag = X.nw_var(d)
    sig, qb, o = math.sqrt(s2), float(b.mean()), t3.iloc[i]
    assert o["lag"] == lag and o["qlike_base"] == pytest.approx(qb)
    assert o["delta_pct_obs"] == pytest.approx(100 * d.mean() / qb, rel=1e-10) and o["sd_d"] == pytest.approx(d.std(ddof=1), rel=1e-10)
    assert o["sigma_lr"] == pytest.approx(sig, rel=1e-9) and o["se_hac"] == pytest.approx(sig / math.sqrt(n), rel=1e-9)
    assert o["rho1"] == pytest.approx(np.corrcoef(d[:-1], d[1:])[0, 1], rel=1e-10) and o["n_eff"] == pytest.approx(n * d.var(ddof=1) / s2, rel=1e-9)
    assert o["halfwidth90_pct"] == pytest.approx(100 * X.Z90 * sig / math.sqrt(n) / qb, rel=1e-9)
    for h in (0.25, 0.5, 0.885, 3.12):
        assert o["n_req_%g" % h] == math.ceil((100 * X.Z90 * sig / (h * qb)) ** 2)


def test_n_req_scales_inverse_square_and_roundtrips_halfwidth(case):
    ls, tp, t3 = case
    o = t3.iloc[0]
    assert o["n_req_0.25"] > o["n_req_0.5"] > o["n_req_0.885"] > o["n_req_3.12"] >= 1
    assert o["n_req_0.25"] / o["n_req_0.5"] == pytest.approx(4, rel=0.02)
    n_h = o["n"] * (o["halfwidth90_pct"] / 0.5) ** 2          # при полуширине 0,5 % нужно n·(hw/0,5)² пар
    assert o["n_req_0.5"] == pytest.approx(n_h, abs=1)


def test_known_answer_iid_synthetic_sigma_equals_sd():
    """d_t = ±0,01 по чередующемуся знаку: у почти центрированного белого ряда σ_LR близко к sd, ρ1 по знаку отрицательна."""
    ls, tp, _ = X.syn(7)
    ls[H.W9] = np.full(len(tp), 1.0)
    ls[H.DRE] = 1.0 + 0.01 * np.where(np.arange(len(tp)) % 2 == 0, 1.0, -1.0)
    t3 = H.t3(ls, tp)
    assert t3.iloc[0]["rho1"] < -0.98 and t3.iloc[0]["sd_d"] == pytest.approx(0.01, rel=0.01) and t3.iloc[0]["n_eff"] > len(tp)
