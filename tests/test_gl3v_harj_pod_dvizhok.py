"""HARJ-POD, движок клетки на синтетике с известным ответом: степенная форма λ = 0,25 и 0,5 (и 0, 1), подмножества скачков, непересекающиеся окна, переоценка раз в полгода и квартал и разрыв в год до якоря,
окно 5,5 года, фильтр формы. Мутанты — копия модуля с подложенной правкой (в памяти) — обязаны уронить проверку."""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_pod import pd_dvizhok as E, pd_spec as S
from models_v2.gl3v.t1 import feat
from tests.s_harj_pod_kit import cell, check_exact, coef, killed, load_mutant, month_floor, n_expected, panel

DV = "models_v2.gl3v.harj_pod.pd_dvizhok"
P = functools.lru_cache(maxsize=None)(lambda lam, jc=tuple(feat.JB), nov=False, alt=None, end="2019-12-31", spike=None: panel(lam, jc, nov, alt, end, spike=spike))


@pytest.mark.parametrize("lam", [0.25, 0.5, 0, 1])
def test_known_answer_power_forms(lam):
    check_exact(E, P(lam), cell(lam))


def test_known_answer_nonoverlapping_windows():
    check_exact(E, P(0.5, nov=True), cell(0.5, okna="nep", okno=6))


@pytest.mark.parametrize("sk,cols", [("J,lag1", ("jump", "jump_lag1")), ("1", ("jump",)), ("0", ()), ("ann+lag22", ("jump_annualized", "jump_lag22"))])
def test_known_answer_jump_subsets(sk, cols):
    c = cell(0.5, skachki=sk)
    assert c.jcols == cols and c.param == 4 + len(cols)
    check_exact(E, P(0.5, cols), c)


def test_jump_names_and_validation():
    assert S.parse_jumps("5") == tuple(feat.JB) and S.parse_jumps("lag22,J") == ("jump", "jump_lag22")
    for bad in ("2", "J,J", "xx", ""):
        with pytest.raises(SystemExit):
            S.parse_jumps(bad)
    for kw in (dict(lam=1.5), dict(lam=-0.1), dict(okno="5.3"), dict(per="4"), dict(okna="zz")):
        with pytest.raises(SystemExit):
            cell(kw.get("lam", 0.5), okna=kw.get("okna", "per"), okno=kw.get("okno", "ras"), per=kw.get("per", "12"))


def _mut_design(old, new, tag):
    return load_mutant(DV, old, new, tag)


def test_mutant_lambda_on_target_but_not_on_regressors():
    m = _mut_design("return power(np.clip(np.nan_to_num(np.hstack([raw, J])), 0.0, None), c.lam), ok", "return np.clip(np.nan_to_num(np.hstack([raw, J])), 0.0, None), ok", "lam")
    assert killed(check_exact, m, P(0.25), cell(0.25))


def test_mutant_jump_subset_reduced_to_current_jump():
    m = _mut_design("p[list(c.jcols)]", "p[list(c.jcols[:1])]", "jsub")
    assert killed(check_exact, m, P(0.5, ("jump", "jump_lag1")), cell(0.5, skachki="J,lag1"))


def test_mutant_nonoverlapping_as_overlapping():
    m = _mut_design("D.rv_raw(p, c.nov)", "D.rv_raw(p, False)", "nov")
    assert killed(check_exact, m, P(0.5, nov=True), cell(0.5, okna="nep", okno=6))


def test_mutant_pooled_instead_of_per_ticker():
    m = _mut_design("i = tr[tk[tr] == t]", "i = tr", "pool")
    assert killed(check_exact, m, P(0.5), cell(0.5))


# ---- частота переоценки и разрыв в год ----
def test_anchors_grid():
    assert [(a.month, b.month) for a, b in E.anchors((2017,), 6)] == [(1, 7), (7, 1)]
    assert [a.month for a, _ in E.anchors((2017,), 3)] == [1, 4, 7, 10] and [a.month for a, _ in E.anchors((2017,), 12)] == [1]


@pytest.mark.parametrize("per", ["6", "3"])
def test_known_answer_reestimation_6_and_3_months(per):
    fr = check_exact(E, P(0.5), cell(0.5, per=per))
    assert fr["anchor"].nunique() == 3 * (12 // int(per))  # якоря 2017–2019


def alt_after_mid2018(days, tp):
    return days >= pd.Timestamp("2018-07-01")


def check_gap(mod, per: str = "6") -> None:
    """Якорь 1 июля 2019 учится на парах с датой раньше 1 июля 2018 — все по закону A; пары от 1 июля 2018 (закон B) в обучение не входят."""
    p, c = P(0.5, alt=alt_after_mid2018), cell(0.5, per=per)
    fr, info = mod.forecast(p, c, 5, "dev")
    for label in ("2019-07-01", "2019-01-01"):
        d = pd.Timestamp(label)
        for k, t in enumerate(S.TICKERS):
            a, b, g = coef(k, 5)
            assert np.allclose(info[label][t]["coef"], [*b, *g, a], atol=1e-5), f"{label} {t}: обучение смешало закон B"
            assert info[label][t]["n"] == n_expected(p, c, 5, t, d), f"{label} {t}: число пар обучения"


def test_semiannual_anchor_has_one_year_gap():
    check_gap(E)


@pytest.mark.parametrize("old,new", [("d - pd.DateOffset(years=1)", "d - pd.DateOffset(months=6)"), ("d - pd.DateOffset(years=1)", "d")], ids=["разрыв полгода", "без разрыва"])
def test_mutant_no_one_year_gap(old, new):
    assert killed(check_gap, _mut_design(old, new, "gap"))


# ---- окно 5,5 года ----
def alt_before_2015(days, tp):
    return days < pd.Timestamp("2015-01-01")


def check_window55(mod) -> None:
    """Якорь 1 июля 2021: окно 5,5 года от 1 июля 2020 назад — дата от 1 января 2015; пары до этой даты (закон B) не входят, число пар — по независимому счёту."""
    p, c = P(0.5, alt=alt_before_2015, end="2021-12-31"), cell(0.5, okno=5.5, per="6")
    fr, info = mod.forecast(p, c, 5, "dev")
    d = pd.Timestamp("2021-07-01")
    assert month_floor(d, 1, 66) == pd.Timestamp("2015-01-01")
    for k, t in enumerate(S.TICKERS):
        a, b, g = coef(k, 5)
        assert np.allclose(info["2021-07-01"][t]["coef"], [*b, *g, a], atol=1e-5), f"{t}: в окно попали пары до 01.01.2015"
        assert info["2021-07-01"][t]["n"] == n_expected(p, c, 5, t, d), f"{t}: число пар окна 5,5 лет"


def test_window_5_5_years():
    check_window55(E)


@pytest.mark.parametrize("new", ["months=12 + int(12 * int(c.okno_let))", "months=12 + int(round(12 * c.okno_let + 6))"], ids=["5,5 как 5", "5,5 как 6"])
def test_mutant_window_5_5(new):
    assert killed(check_window55, _mut_design("months=12 + int(round(12 * c.okno_let))", new, "w55"))


# ---- фильтр формы ----
def check_filter(mod) -> None:
    """Прогноз вне [min, max] цели обучения своей бумаги и якоря заменяется её средним (в шкале формы), затем ŷ^(1/λ): строки шока SBER в 2018 году."""
    lam, p, c = 0.25, P(0.25, spike=("SBER", "2018-05-14")), cell(0.25)
    fr, _ = mod.forecast(p, c, 5, "dev")
    q = p[p["ticker"] == "SBER"].reset_index(drop=True)
    tr = q[(q["date"] < pd.Timestamp("2017-01-01")) & (np.arange(len(q)) >= 21) & q["y5"].notna()]
    want = (tr["y5"] ** lam).mean() ** (1 / lam)
    s = fr[(fr["ticker"] == "SBER") & (fr["step"] == 2018) & fr["repl"]]
    assert len(s) >= 1, "шок не вызвал замен"
    assert np.allclose(s["f"], want, rtol=1e-9), "заменённый прогноз ≠ среднему цели обучения^(1/λ)"
    assert (fr[fr["ticker"] != "SBER"]["repl"].mean() < 0.05)


def test_filter_replaces_by_train_target_mean():
    check_filter(E)


def test_mutant_filter_off():
    m = _mut_design("if c.lam == 0 else D.filt(", "if True else D.filt(", "filt")
    assert killed(check_filter, m)
