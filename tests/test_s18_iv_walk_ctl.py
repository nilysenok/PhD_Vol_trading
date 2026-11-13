"""IV-SYN, тестировщик: контроль S-IVP (S_IV_SPEC разд. 2, 5, 9; Y.G3). Мутации IV-M7 (переставлен Y), IV-M11 (перестановка за пределами пула / выпуск по переставленным φ).
Наблюдаем боевой проход через шпиона на `iv_model.fit`: что именно передано в финальную подгонку месяца (длина = |P|)."""
import numpy as np
import pandas as pd
import pytest

import test_s18_iv_walk_h as H
from models_v2.s18 import iv_model as IM

S = H.make()
MONTHS = H.active_months(S)
PREP = IM.prep      # честная prep, захваченная до подмены мутантом: эталон выпуска не должен подменяться вместе с кодом автора


def final_call(calls, a):
    c = [x for x in calls if len(x["y"]) == a]
    return c[-1] if c else None


def spied(monkeypatch, kind, mutate=None):
    calls = H.spy_fit(monkeypatch, mutate)
    df = H.run(S, kind)
    return df, calls


def ivp_month(monkeypatch, mutate=None):
    """Первый месяц, где S-IVP допустил λ > 0 (финальная подгонка есть); возвращает (a, b, df, call)."""
    df, calls = spied(monkeypatch, "IVP", mutate)
    for a, b in MONTHS:
        c = final_call(calls, a)
        if c is not None and df["lam"].iloc[a] > 0:
            return a, b, df, c
    pytest.fail("в S-IVP нет месяца с λ > 0 — контроль силы теста")


def years_equal(X1, X2, a):
    """Мультимножество строк φ̃ внутри каждого календарного года пула сохранено."""
    yr = np.asarray(S["d"][:a].year)
    for g in np.unique(yr):
        A, B = np.round(X1[yr == g], 9), np.round(X2[yr == g], 9)   # статистики prep считаются по переставленному пулу: порядок суммирования, ~1e-16
        if not np.array_equal(A[np.lexsort(A.T)], B[np.lexsort(B.T)]):
            return False
    return True


def ctl_problems(monkeypatch, mutate=None, issue_mutation=None):
    a, b, df, c = ivp_month(monkeypatch, mutate)
    out = []
    if not np.array_equal(c["y"], S["y"][:a]):
        out.append("Y изменён")
    ref = H.spy_fit  # noqa: F841 (шпион уже снят с контекста месяца — реальный φ̃ берём независимо)
    f = PREP(S["Phi"], np.arange(a))
    Xreal = f(np.arange(a))
    if not years_equal(Xreal, c["X"], a):
        out.append("мультимножество φ̃ по годам нарушено")
    if np.array_equal(Xreal, c["X"]):
        out.append("перестановки нет")
    days = np.arange(a, b)
    lnr_real = IM.predict_lnf(c["w"], f(days))[0]
    if not np.allclose(df["lnr"].to_numpy(float)[a:b], lnr_real, atol=1e-12, rtol=0):
        out.append("выпуск не по реальным φ")
    return out


def test_ivp_honest_permutes_phi_only_within_pool_years(monkeypatch):
    assert ctl_problems(monkeypatch) == []


def test_ivp_is_reproducible_by_seed_and_depends_on_it():
    a = H.run(S, "IVP", seed=20261113)
    assert H.rows_equal(a, H.run(S, "IVP", seed=20261113))
    assert not H.rows_equal(a, H.run(S, "IVP", seed=1))


def test_ivp_differs_from_iv_and_keeps_inputs_untouched():
    y0, P0 = S["y"].copy(), S["Phi"].copy()
    ivp, iv = H.run(S, "IVP"), H.run(S, "IV")
    assert np.array_equal(y0, S["y"]) and np.array_equal(P0, S["Phi"])      # входы (Y, φ) не перезаписаны на месте
    assert not np.allclose(ivp["lnr"], iv["lnr"], atol=1e-9)


def test_ivp_issue_rows_before_activation_equal_zero():
    df = H.run(S, "IVP")
    assert (df["lnr"].to_numpy(float)[:MONTHS[0][0]] == 0.0).all()


# ---- мутации ----

def test_mutation_y_permuted_is_caught(monkeypatch):
    """IV-M7: контроль переставляет и Y."""
    assert "Y изменён" in ctl_problems(monkeypatch, mutate=lambda y, X: (y[::-1].copy(), X))


def test_mutation_permutation_outside_pool_years_is_caught(monkeypatch):
    """IV-M11: перестановка через границу годов пула (разворот всего пула)."""
    assert "мультимножество φ̃ по годам нарушено" in ctl_problems(monkeypatch, mutate=lambda y, X: (y, X[::-1].copy()))


def test_mutation_no_permutation_is_caught(monkeypatch):
    """Контроль без перестановки = S-IV; ловится как «перестановки нет»: мутант подменяет переставленный X реальным."""
    a_, b_, df, c = ivp_month(monkeypatch)
    f = PREP(S["Phi"], np.arange(a_))
    ident = lambda y, X: (y, f(np.arange(len(X)))) if len(X) == a_ else (y, X)
    assert "перестановки нет" in ctl_problems(monkeypatch, mutate=ident)


def test_mutation_issue_by_permuted_phi_is_caught(monkeypatch):
    """IV-M11: выпуск по переставленным φ — prep применён к дням выпуска в обратном порядке."""
    orig = IM.prep

    def prep(Phi, T):
        f = orig(Phi, T)
        return lambda Sx: f(np.asarray(Sx)[::-1]) if len(Sx) <= 23 else f(Sx)

    H.patch_everywhere(monkeypatch, orig, prep)
    assert "выпуск не по реальным φ" in ctl_problems(monkeypatch)
