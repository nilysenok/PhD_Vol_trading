"""Р3-M7T: тесты не-автора для GJR закрытия и листа Р3-GJR (`m7z.gjr_close_fit`, `gjr3_sym`, `gjr3_k2`, `gjr3_known`, `gjr_close_known`).

Синтетика, сеть и реальные ряды не читаются. Каждая проверка прогоняется на настоящем модуле и на мутанте-копии (`gl3v_m7t_helpers.mutant`).
Список дефектов — `docs/otchety/gl3v/TEST_M7T.md`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import gl3v_m7t_helpers as H
from models_v2.gl3v.m7z import gjr3_k2, gjr3_known, gjr3_sym, gjr_close, gjr_close_fit as F


# ---------- самопроверки модулей: rc 0 ----------
def test_check_known_gjr3_rc0():
    assert gjr3_known.check_known() == 0


def test_check_known_gjr_close_rc0():
    assert gjr_close.check_known() == 0


# ---------- известный ответ: прогноз вперёд по рекурсии ----------
def _forecast_by_hand(omega, pi, nxt, sk, h):
    """Σ_k s_k · E σ²_{N+(h−1)K+k}: рекурсия E σ²_{j+1} − v = π (E σ²_j − v), независимая от `forecast_days`."""
    v, K, tot = omega / (1 - pi), len(sk), 0.0
    cur = nxt
    seq = []
    for _ in range(h * K):
        seq.append(cur)
        cur = v + pi * (cur - v)
    for k in range(K):
        tot += sk[k] * seq[(h - 1) * K + k]
    return tot


def _forecast_case(mod):
    p = pd.Series({"omega": 0.4, "alpha[1]": 0.05, "gamma[1]": 0.06, "beta[1]": 0.85})
    pi = F.gjr.persistence(p)
    sk, nxt = np.array([1.5, 0.8, 0.5]), np.array([30.0, 5.0])
    for h in (1, 5, 22):
        got = mod.forecast_days(p, nxt, sk, h)
        want = [_forecast_by_hand(0.4, pi, n, sk, h) for n in nxt]
        assert np.allclose(got, want, rtol=1e-12), f"h={h}: {got} против {want}"


def test_forecast_days_known_answer():
    _forecast_case(F)


@pytest.mark.parametrize("old,new", [("pi ** (j - 1)[None, :]", "pi ** j[None, :]"), ("(e * np.asarray(sk)[None, :]).sum(axis=1)", "e.sum(axis=1)"),
                                     ("j = (h - 1) * K + np.arange(1, K + 1)", "j = h * K + np.arange(1, K + 1)")])
def test_forecast_days_mutants_caught(old, new):
    with pytest.raises(AssertionError):
        _forecast_case(H.mutant("gjr_close_fit", old, new))


# ---------- PIT: симметричный GARCH(1,1) листа Р3-GJR ----------
T0 = pd.Timestamp("2018-06-15")
PARK = ("omega", "alpha[1]", "gamma[1]", "beta[1]", "pi", "K")


def _pit_case(mod):
    b = H.bars()
    base, flag, _ = mod.step_rows(b, "T", 2018)
    assert flag["status"] == "ok", flag
    alt, _, _ = mod.step_rows(H.corrupt_after(b, T0), "T", 2018)
    for h in (1, 5, 22):
        a = base.loc[base["date"] <= T0, f"f{h}"].to_numpy()
        c = alt.loc[alt["date"] <= T0, f"f{h}"].to_numpy()
        assert len(a) > 50 and np.array_equal(a, c), f"f{h} даты ≤ t0 зависит от баров после t0"
    # год шага не входит в подгонку и профиль: параметры не меняются от порчи всего года шага
    _, flag2, _ = mod.step_rows(H.corrupt_after(b, pd.Timestamp("2017-12-31")), "T", 2018)
    assert all(flag[k] == flag2[k] for k in PARK), "параметры шага зависят от данных года шага"
    assert flag["n_fit"] == int((b["date"] <= "2017-12-31").sum())


def test_sym_step_pit_and_fit_window():
    _pit_case(gjr3_sym)


def test_sym_step_pit_mutant_fit_includes_step_year_caught():
    with pytest.raises(AssertionError):
        _pit_case(H.mutant("gjr3_sym", "cut = pd.Timestamp(Y - 1, 12, 31)", "cut = pd.Timestamp(Y, 12, 31)"))


def test_sym_gamma_is_zero_and_row_scale():
    b = H.bars()
    out, flag, _ = gjr3_sym.step_rows(b, "T", 2018)
    assert flag["gamma[1]"] == 0.0 and 0 < flag["pi"] < 1
    day = b[b["date"].dt.year == 2018].assign(q=lambda x: x["r"] ** 2).groupby("date")["q"].sum() / F.gjr.SCALE ** 2
    ratio = float(out["f1"].mean() / day.reindex(out["date"]).mean())
    assert 0.7 < ratio < 1.3, ratio


# ---------- judge симметричной модели: причины отказа и границы ----------
GOOD = pd.Series({"omega": 1.0, "alpha[1]": 0.1, "beta[1]": 0.8})
START = np.array([1.0, 0.1, 0.8]) * 1.1
VAR = 100.0


def _judge_case(mod, mp):
    j = lambda **o: mod.judge(pd.Series({**GOOD, **o}), START, VAR, 0)   # noqa: E731
    assert j() == ""
    assert mod.judge(GOOD, START, VAR, 1) == "не сошлась" and j(omega=np.nan) == "не сошлась"
    assert mod.judge(GOOD, np.array([1.0, 0.1, 0.8]), VAR, 0) == "решение = старту"
    assert j(omega=F.OMEGA_REL * VAR) == "параметр на границе" and j(omega=F.OMEGA_REL * VAR * 1.01) == ""
    assert j(**{"alpha[1]": F.B_PAR}) == "параметр на границе" and j(**{"beta[1]": F.B_PAR}) == "параметр на границе"
    mp.setattr(F, "MOVED", float(np.max(np.abs(GOOD.values - START) / (np.abs(START) + 1e-12))))
    assert j() == "решение = старту", "наибольшее относительное отличие = MOVED — граница (≤)"
    mp.setattr(F, "MOVED", 1e-6)
    mp.setattr(F, "PI_MAX", 0.9)
    assert j() == "π на границе", "α + β = PI_MAX — граница (≥)"
    mp.setattr(F, "PI_MAX", 0.9 + 1e-9)
    assert j() == ""


def test_sym_judge_reasons_and_boundaries(monkeypatch):
    _judge_case(gjr3_sym, monkeypatch)


@pytest.mark.parametrize("old,new", [('p3["alpha[1]"] <= F.B_PAR', 'p3["alpha[1]"] < F.B_PAR'), ('p3["beta[1]"] <= F.B_PAR', 'p3["beta[1]"] < F.B_PAR'),
                                     ('p3["alpha[1]"] + p3["beta[1]"] >= F.PI_MAX', 'p3["alpha[1]"] + p3["beta[1]"] > F.PI_MAX'),
                                     ("<= F.MOVED:", "< F.MOVED:"), ('if flag != 0 or not np.isfinite(v).all():', 'if flag != 0:')])
def test_sym_judge_mutants_caught(monkeypatch, old, new):
    with pytest.raises(H.CAUGHT):
        _judge_case(H.mutant("gjr3_sym", old, new), monkeypatch)


# ---------- контроль к2 ----------
def _fr(n=700, seed=3):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2017-01-02", periods=n)
    rows = []
    for i in range(17):
        v = np.exp(rng.normal(0, 0.4, n)) * 1e-4
        rows.append(pd.DataFrame({"date": d, "ticker": f"T{i:02d}", "rv": v, "f": v * np.exp(rng.normal(0, 0.2, n))}))
    return pd.concat(rows, ignore_index=True)


def _k2_case(mod):
    fr = _fr()
    sh = mod.shifted(fr, 5)
    assert len(sh) == mod.NDRAW == 20
    for tk, g in fr.groupby("ticker"):
        n = len(g)
        lags = mod.draws(n, 5, int(tk[1:]))
        assert len(set(lags.tolist())) == 20 and lags.min() >= 252 and lags.max() <= n - 252, "лаги различны и из [252; n−252]"
        for k, s in enumerate(sh):
            x = s[s["ticker"] == tk].sort_values("date")
            assert np.array_equal(np.sort(x["f"].to_numpy()), np.sort(g["f"].to_numpy())), "сдвиг — перестановка прогнозов бумаги"
            assert np.array_equal(x["rv"].to_numpy(), g["rv"].to_numpy()), "цель не двигается"
            assert np.array_equal(x["f"].to_numpy(), np.roll(g["f"].to_numpy(), -int(lags[k])))
    assert not np.array_equal(mod.draws(700, 1, 0), mod.draws(700, 5, 0)), "seed зависит от h"
    bad = fr.copy()
    bad.loc[bad.index[::7], "rv"] = 0.0
    assert all((s["rv"] > 0).all() for s in mod.shifted(bad, 1)), "строки rv ≤ 0 отброшены до сдвига"


def test_k2_shifts_known_properties():
    _k2_case(gjr3_k2)


@pytest.mark.parametrize("old,new", [("rng.choice(np.arange(MINLAG, n - MINLAG + 1), size=NDRAW, replace=False)", "rng.choice(np.arange(1, n), size=NDRAW, replace=False)"),
                                     ("np.random.default_rng([SEED0 + h, ti])", "np.random.default_rng([SEED0, ti])"),
                                     ("fr = fr[fr[\"rv\"] > 0].sort_values", "fr = fr.sort_values"),
                                     ("np.roll(g[\"f\"].to_numpy(), -int(lags[ti][k]))", "np.roll(g[\"f\"].to_numpy(), -int(lags[ti][0]))")])
def test_k2_mutants_caught(old, new):
    with pytest.raises(AssertionError):
        _k2_case(H.mutant("gjr3_k2", old, new))


def test_k2_lag_range_boundary():
    """Лагов ровно NDRAW при n = 2·MINLAG + NDRAW − 1; на единицу короче — отказ; мутант `<=` отказывает уже на границе."""
    n = 2 * gjr3_k2.MINLAG + gjr3_k2.NDRAW - 1
    assert len(set(gjr3_k2.draws(n, 5, 0).tolist())) == gjr3_k2.NDRAW
    with pytest.raises(gjr3_k2.K2Refusal):
        gjr3_k2.draws(n - 1, 5, 0)
    with pytest.raises(Exception):  # noqa: B017 — у мутанта собственный класс K2Refusal
        H.mutant("gjr3_k2", "if n - 2 * MINLAG + 1 < NDRAW:", "if n - 2 * MINLAG + 1 <= NDRAW:").draws(n, 5, 0)


def test_k2_p_value_formula_and_refusals():
    fr = _fr()
    r = gjr3_k2.run(fr.assign(f=fr["rv"]), (2017, 2018), 5)       # идеальный прогноз: М17 = 0, ни один сдвиг не лучше
    assert abs(r["p"] - 1 / 21) < 1e-12
    with pytest.raises(gjr3_k2.K2Refusal):
        gjr3_k2.shifted(fr[fr["ticker"] != "T00"], 1)             # 16 бумаг
    with pytest.raises(gjr3_k2.K2Refusal):
        gjr3_k2.shifted(fr.groupby("ticker").head(300).reset_index(drop=True), 1)   # бумага короче 2·252 + 20
