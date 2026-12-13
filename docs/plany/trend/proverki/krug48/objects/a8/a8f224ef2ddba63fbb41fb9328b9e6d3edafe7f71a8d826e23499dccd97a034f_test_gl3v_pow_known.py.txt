"""Р7-POW: известные ответы на синтетике (iid, MA(h−1), мощность в точке MDE, доля даты-окна). Тесты в сеть не ходят, реальные данные не читают."""
import math

import numpy as np
import pytest
from scipy import stats as sps

from models_v2.gl3v.pow import mde


def _dates(n):
    return np.datetime64("2018-01-01") + np.arange(n)


def test_iid_mde_is_z_sigma_over_sqrt_n():
    """iid, лаг 0: MDE(мощность 0,5) = 1,2816·σ/√n и MDE(0,8) = (1,2816 + 0,8416)·σ/√n; n_eff = n."""
    rng = np.random.default_rng(1)
    n = 5000
    x = rng.normal(0.3, 2.0, n)
    r = mde.analyse(x, _dates(n), 1, "iid")
    s = float(np.std(x, ddof=1))
    assert r["lag"] == 0 and r["hln"] == 1.0
    assert r["mde50"] == pytest.approx(1.2815515655446004 * s / math.sqrt(n), rel=1e-12)
    assert r["mde80"] == pytest.approx((1.2815515655446004 + 0.8416212335729143) * s / math.sqrt(n), rel=1e-12)
    assert r["n_eff"] == pytest.approx(n, rel=1e-12)
    assert r["mde50"] / (1.2816 * 2.0 / math.sqrt(n)) == pytest.approx(1.0, abs=0.03)    # против истинного σ = 2


def test_power_at_mde_points():
    """Вероятность пройти в точке MDE(0,5) равна 0,5, в точке MDE(0,8) равна 0,8 — для каждого правила."""
    rng = np.random.default_rng(2)
    for rule, h in (("iid", 1), ("nw", 5), ("nw", 22), ("r1", 5), ("r1", 22)):
        x = rng.normal(0.1, 1.0, 1500)
        r = mde.analyse(x, _dates(len(x)), h, rule)
        for k, pw in (("mde50", 0.5), ("mde80", 0.8)):
            assert mde.pass_prob(r[k], r["se"], r["crit"], r["hln"]) == pytest.approx(pw, abs=1e-9), (rule, h, k)


def test_ma_series_hac_se_known_ratio():
    """Перекрытие горизонта 22 (суммы 22 iid): истинная LRV = h²σ²; бартлеттовская при лаге 21 — доля 2/3 + 1/(3h²); SE больше SE лага 0 в ≈ √(h·(2/3)) раза."""
    rng = np.random.default_rng(3)
    h, m = 22, 80000
    e = rng.normal(size=m + h - 1)
    x = np.convolve(e, np.ones(h), mode="valid")
    r = mde.analyse(x, _dates(m), h, "nw")
    assert r["lag"] == 21
    want = math.sqrt(h * (2 / 3 + 1 / (3 * h * h)))
    assert r["se_ratio_vs_lag0"] == pytest.approx(want, rel=0.05)
    assert r["n_eff"] == pytest.approx(m / want**2, rel=0.08)                  # n_eff = n·γ0/LRV


def test_r1_rule_uses_card_lag_hln_and_t_reference():
    """Правило r1 = STAT_CARD: лаг h−1+⌈4(T/100)^{2/9}⌉, HLN, Стьюдент(T−1); совпадает с `stat.core.dm_from_d`."""
    from models_v2.gl3v.stat import core as sc

    rng = np.random.default_rng(4)
    x = rng.normal(0.05, 1.0, 1200)
    for h in (1, 5, 22):
        r = mde.analyse(x, _dates(len(x)), h, "r1")
        ref = sc.dm_from_d(x, h)
        assert r["lag"] == ref["lag"] and r["p1"] == pytest.approx(ref["p1"], rel=1e-12) and r["t"] == pytest.approx(ref["dm_hln"], rel=1e-12)
        assert r["crit"] == pytest.approx(sps.t.ppf(0.9, len(x) - 1))


def test_nw_rule_equals_common_stats_dm():
    """Правило nw (R2, A5) воспроизводит `common.stats.t_nw` с лагом max(h−1,1)."""
    from models_v2.gl3v.common import stats

    rng = np.random.default_rng(5)
    x = rng.normal(0.02, 1.0, 900)
    for h in (1, 5, 22):
        r = mde.analyse(x, _dates(len(x)), h, "nw")
        ref = stats.t_nw(x, stats.lag_for(h))
        assert r["lag"] == ref["lag"] and r["t"] == pytest.approx(ref["t"], rel=1e-12) and r["p1"] == pytest.approx(ref["p1"], rel=1e-12)


def test_share_of_window_known_answer():
    """Доля суммы квадратов отклонений в окне 2020-02-01…2020-04-30: ряд, не нулевой только в окне → 1; вне окна → 0."""
    d = np.datetime64("2019-06-01") + np.arange(700)
    win = (d >= np.datetime64("2020-02-01")) & (d <= np.datetime64("2020-04-30"))
    x_in = np.where(win, np.where(np.arange(700) % 2 == 0, 1.0, -1.0), 0.0)
    assert mde.analyse(x_in, d, 1, "iid")["share_2020"] == pytest.approx(1.0, abs=1e-12)
    x_out = np.where(~win, np.where(np.arange(700) % 2 == 0, 1.0, -1.0), 0.0)
    assert mde.analyse(x_out, d, 1, "iid")["share_2020"] == pytest.approx(0.0, abs=1e-12)
    assert mde.analyse(x_in, d, 1, "iid")["dates_2020"] == int(win.sum()) == 90


def test_degenerate_series_refused():
    with pytest.raises(ValueError):
        mde.analyse(np.zeros(100), _dates(100), 5, "nw")


def test_known_answer_failures_empty_on_honest_code():
    assert mde.known_answer_failures() == []
