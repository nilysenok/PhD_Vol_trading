"""HARJ H5, движок ступеней на синтетике: известный ответ МНК в трёх формах (уровни, корень, ln) против независимого оракула (pandas + lstsq); вложение в закрытый `upr11.harj` побитно;
фильтр невменяемости 1а / 1б (замена средним обучения своего якоря, счётчик); «закрыто + 1» (обучение, σ̂²); мутанты — тест падает на подложенной ошибке."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import s_harj_h5_helpers as H
from models_v2.gl3v.common import wf
from models_v2.gl3v.harj_h5 import engine as E, spec as S
from models_v2.gl3v.upr11 import harj as H11

YEARS = [2017, 2018, 2019]


@pytest.fixture(scope="module")
def panel():
    return H.synth_panel()


def mine(p, forma, het, rv, sig, k, years=YEARS):
    fr = E.forecast(p, forma, het, rv, sig, k, years)
    return E.frame(fr, forma, sig), fr


def merged(p, forma, het, rv, sig, k):
    f, fr = mine(p, forma, het, rv, sig, k)
    o = H.oracle(p, forma, het, rv, sig, k, YEARS)
    return f.merge(o, on=["date", "ticker"], suffixes=("", "_o"), validate="one_to_one"), len(f), len(o)


@pytest.mark.parametrize("forma,het,rv,sig", [("lvl", "pool", "dwm", False), ("sqrt", "pool", "dwm", False), ("ln", "pool", "dwm", False), ("ln", "pool", "dwm", True),
                                              ("ln", "fe", "dwm", True), ("ln", "fe", "d_wm", True), ("ln", "fe", "d_wm", False), ("ln", "pool", "sum", True)])
@pytest.mark.parametrize("k", [1, 2])
def test_known_answer_against_independent_oracle(panel, forma, het, rv, sig, k):
    m, n_mine, n_or = merged(panel, forma, het, rv, sig, k)
    assert n_mine == n_or == len(m) > 1000
    np.testing.assert_allclose(m["f"].to_numpy(), m["f_o"].to_numpy(), rtol=1e-8)
    assert (m["repl"].to_numpy() == m["repl_o"].to_numpy()).all()


def test_forms_differ_and_inversion_is_form_specific(panel):
    """F = ŷ у 1а, F = ŷ² у 1б, F = exp(ŷ) у 1в: разные формы дают разные ряды, а у 1б f ≥ 0 как квадрат."""
    a, b, c = (mine(panel, f, "pool", "dwm", False, 2)[0] for f in ("lvl", "sqrt", "ln"))
    assert not np.allclose(a["f"], b["f"]) and not np.allclose(b["f"], c["f"])
    fr = E.forecast(panel, "sqrt", "pool", "dwm", False, 2, YEARS)
    np.testing.assert_allclose(E.frame(fr, "sqrt", False)["f"].to_numpy(), fr[fr["date"].dt.year >= 2017]["z"].to_numpy() ** 2)


def test_sigma2_counts_intercepts_of_tickers_known_answer(panel):
    """σ̂² = Σû²/(n − p): p = 4 + 1 (пул) и 4 + число бумаг (fe); оракул считает p независимо."""
    for het, n_par in (("pool", 5), ("fe", 4 + 4)):
        _, fr = mine(panel, "ln", het, "dwm", True, 2)
        o = H.oracle(panel, "ln", het, "dwm", True, 2, YEARS)
        got = fr.groupby("step")["s2"].first().to_numpy()
        want = o.assign(y=o["date"].dt.year).groupby("y")["s2"].first().to_numpy()
        np.testing.assert_allclose(got, want, rtol=1e-9)
    p_wrong = H.oracle(panel, "ln", "fe", "dwm", True, 2, YEARS)["s2"].iloc[0]
    assert p_wrong > 0 and n_par == 8


def test_nesting_in_closed_upr11_bitwise(panel):
    """При тех же полях движок пакета = `upr11.harj.series_of` побитно (ln, пул и fe без σ̂², пул с σ̂², k = 2): известный ответ — закрытый код."""
    pd_ = panel[panel["date"] <= pd.Timestamp("2021-12-31")].reset_index(drop=True)
    big = H.synth_panel(end="2021-12-31", tail="2022-02-15")
    for rv, het, sig, k in (("dwm", "pool", False, 2), ("d_wm", "fe", False, 1), ("sum", "pool", True, 2), ("d_wm", "pool", True, 2)):
        sp = H11.HSpec(5, rv, het, 0, sig, "lnJ", True, k)
        ref = H11.series_of(sp, "dev", p=big)
        f = E.frame(E.forecast(big, "ln", het, rv, sig, k, list(wf.STEPS["dev"])), "ln", sig)
        assert len(ref) == len(f)
        assert (ref["f"].to_numpy() == f["f"].to_numpy()).all()
        assert (ref[["date", "ticker"]].to_numpy() == f[["date", "ticker"]].to_numpy()).all()
    assert len(pd_) < len(big)


# ---- фильтр невменяемости 1а / 1б ----------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def spiky():
    return H.synth_panel(spike=("T01", "2019-03-11", 3000.0))


@pytest.mark.parametrize("forma", ["lvl", "sqrt"])
def test_filter_replaces_with_training_mean_and_counts(spiky, forma):
    fr = E.forecast(spiky, forma, "pool", "dwm", False, 2, YEARS)
    assert 0 < fr["repl"].sum() < len(fr) // 20
    o = H.oracle(spiky, forma, "pool", "dwm", False, 2, YEARS).sort_values(["ticker", "date"]).reset_index(drop=True)
    f = fr.sort_values(["ticker", "date"]).reset_index(drop=True)
    assert (f["repl"].to_numpy() == o["repl"].to_numpy()).all()
    fin = E.frame(fr, forma, False).sort_values(["ticker", "date"]).reset_index(drop=True)
    np.testing.assert_allclose(fin["f"].to_numpy(), o["f"].to_numpy(), rtol=1e-8)
    assert fin["f"].min() > 0


def test_mutant_filter_removed_negative_forecast_refused(monkeypatch, spiky):
    """Мутант «фильтр снят»: отрицательный прогноз проходит в кадр — `frame` отказывает (NotPositive), а не молча клипует; честный путь — замена средним."""
    monkeypatch.setattr(E.fit, "predict", lambda mod, X, tk: np.full(len(X), -1.0))
    honest = E.frame(E.forecast(spiky, "lvl", "pool", "dwm", False, 2, YEARS), "lvl", False)
    assert (honest["f"] > 0).all() and honest["repl"].all()
    monkeypatch.setattr(E, "clamp", lambda z, lo, hi, mu: (z, np.zeros(len(z), bool)))
    with pytest.raises(E.NotPositive):
        E.frame(E.forecast(spiky, "lvl", "pool", "dwm", False, 2, YEARS), "lvl", False)


def test_mutant_bounds_from_forecast_sample_or_future_mean_is_caught(monkeypatch, spiky):
    """Мутанты: границы по выборке прогноза (вместо обучения) и среднее всей выборки (с будущим) меняют счётчик замен / значения → расходятся с оракулом."""
    o = H.oracle(spiky, "lvl", "pool", "dwm", False, 2, YEARS).sort_values(["ticker", "date"]).reset_index(drop=True)

    def equal_oracle():
        f = E.forecast(spiky, "lvl", "pool", "dwm", False, 2, YEARS).sort_values(["ticker", "date"]).reset_index(drop=True)
        return bool((f["repl"].to_numpy() == o["repl"].to_numpy()).all() and np.allclose(E.frame(f, "lvl", False)["f"], o["f"], rtol=1e-8))
    assert equal_oracle()
    real = E.clamp
    monkeypatch.setattr(E, "clamp", lambda z, lo, hi, mu: real(z, z.min(), z.max(), mu))
    assert not equal_oracle()
    monkeypatch.setattr(E, "clamp", lambda z, lo, hi, mu: real(z, lo, hi, float(np.mean(z))))
    assert not equal_oracle()


def test_clamp_unit_known_answer():
    z, bad = E.clamp(np.array([-1.0, 0.5, 2.0, np.nan, 1.0]), 0.1, 1.0, 0.3)
    assert list(bad) == [True, False, True, True, False] and list(z) == [0.3, 0.5, 0.3, 0.3, 1.0]


def test_target_and_frame_known_answers():
    y = np.array([4.0, 9.0])
    assert list(E.target("lvl", y)) == [4.0, 9.0] and list(E.target("sqrt", y)) == [2.0, 3.0]
    assert np.allclose(E.target("ln", y), np.log(y + 1e-10))


# ---- «закрыто + 1» -------------------------------------------------------------------------------------------------------------------------------------------------
def closed_plus_one_rows(pr, cfg, a):
    """Мутант: обучение — пары года a − 1 включительно (их цели частично в году a)."""
    return pr.index[pr["date"].dt.year < a].to_numpy(), pd.Timestamp(a - 1, 12, 31)


@pytest.mark.parametrize("k", [1, 2])
def test_honest_training_has_no_pit_problems(panel, k):
    assert E.pit_problems(panel, k, years=YEARS) == []


@pytest.mark.parametrize("k", [1, 2])
def test_mutant_closed_plus_one_is_caught_and_refuses_forecast(panel, k, monkeypatch):
    monkeypatch.setattr(H11, "train_rows", closed_plus_one_rows)
    bad = E.pit_problems(panel, k, years=YEARS)
    assert bad and all("граница — 1 января" in b for b in bad)
    with pytest.raises(SystemExit, match="закрыто \\+ 1"):
        E.forecast(panel, "ln", "pool", "dwm", True, k, YEARS)


@pytest.mark.parametrize("forma,sig", [("lvl", False), ("ln", True)])
def test_future_targets_do_not_change_earlier_forecasts_and_mutant_changes_them(panel, forma, sig, monkeypatch):
    """Цели пар с датой ≥ 2016 искажены: прогнозы 2017–2018 (якорь 2017: обучение ≤ 2015, σ̂² — по ним же) не меняются, 2019 (якорь 2019: обучение ≤ 2017) меняется. Мутант «закрыто + 1» меняет безопасные годы."""
    p2 = panel.copy()
    late = (p2["date"] >= pd.Timestamp(2016, 1, 1)).to_numpy()
    for c in ("y5", "y1", "y22"):
        p2.loc[late, c] = p2.loc[late, c] * 3.0

    def by_year(p):
        fr = E.forecast(p, forma, "pool", "dwm", sig, 2, YEARS, check_pit=False)
        return E.frame(fr, forma, sig).assign(y=lambda d: d["date"].dt.year).groupby("y")["f"].apply(lambda x: x.to_numpy()).to_dict()
    a, b = by_year(panel), by_year(p2)
    assert all(np.array_equal(a[y], b[y]) for y in (2017, 2018)) and not np.allclose(a[2019], b[2019])
    monkeypatch.setattr(H11, "train_rows", closed_plus_one_rows)
    a2, b2 = by_year(panel), by_year(p2)
    assert not all(np.array_equal(a2[y], b2[y]) for y in (2017, 2018))


def test_forecast_never_touches_dates_beyond_2025(panel):
    with pytest.raises(E.Beyond2025):
        E.guard_dates(pd.DataFrame({"date": [pd.Timestamp("2026-01-05")]}))
    assert S.LAST_DATE == "2025-12-31"
