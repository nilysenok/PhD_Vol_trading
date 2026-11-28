"""T1 цикл 8, ступень (а): множитель по закрытым парам скользящего окна — известный ответ, PIT, мутанты «закрыто + 1», «окно снято», ddof."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t1c8 import c8_level as LV, c8_spec as S

N, LAG = 420, 22


def frame(seed: int = 3, n: int = N) -> pd.DataFrame:
    """Одна бумага; факт y = F·exp(e) с известным e; t⁺ — дата на LAG сессий позже (последние LAG строк без цели отброшены)."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2017-01-02", periods=n)
    f = np.exp(rng.normal(-6, 0.3, n))
    e = rng.normal(-0.2, 0.7, n)
    df = pd.DataFrame({"date": d, "ticker": "A", "rv": f * np.exp(e), "f": f, "tp": list(d[LAG:]) + [pd.NaT] * LAG, "e": e})
    return df.iloc[: n - LAG].reset_index(drop=True)


def _expect(df: pd.DataFrame, i: int, w: int, kind: str) -> float:
    """Независимый расчёт: пары j с j + LAG ≤ i и j + LAG > i − w (сессия = строка)."""
    j = np.arange(len(df))
    m = (j + LAG <= i) & (j + LAG > i - w)
    e = df["e"].to_numpy()[m]
    if m.sum() < S.MIN_PAIRS:
        return 1.0
    var = e.var(ddof=1)
    return float(np.exp(var / 2) if kind == "var" else np.exp(e.mean() + var / 2))


def test_known_answer_both_kinds_window_ddof_and_threshold():
    df = frame()
    for kind in ("var", "meanvar"):
        c = LV.factor(df, kind, window=100)
        for i in (150, 250, 380):
            assert abs(c[i] - _expect(df, i, 100, kind)) < 1e-12  # ddof = 1, окно 100 сессий, t⁺ ≤ d
        assert c[70] == 1.0 and c[0] == 1.0  # меньше 60 закрытых пар → c = 1
    assert abs(LV.factor(df, "var", 100)[250] - LV.factor(df, "meanvar", 100)[250]) > 1e-3  # A1 ≠ A2 при ненулевом смещении


def test_apply_multiplies_f_and_keeps_pairs():
    df = frame()
    out = LV.apply(df, "var", 100)
    assert np.allclose(out["f"], df["f"] * out["c"]) and (out["rv"] == df["rv"]).all()


def _leaks(fn, df: pd.DataFrame, i: int = 300) -> bool:
    """c даты d_i меняется при возмущении фактов пар с t⁺ > d_i?"""
    q = df.copy()
    q.loc[q["tp"] > df["date"].iloc[i], "rv"] *= 5.0
    return not np.isclose(fn(df)[i], fn(q)[i], rtol=0, atol=1e-12)


def _closed_plus_one(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(tp=df["tp"] - pd.offsets.BDay(1))  # пара, закрывающаяся завтра, считается закрытой сегодня


def test_pit_honest_passes_and_closed_plus_one_mutant_is_caught():
    df = frame()
    for kind in ("var", "meanvar"):
        fn = lambda x, k=kind: LV.factor(x, k, 100)  # noqa: E731
        assert not _leaks(fn, df)
        assert _leaks(lambda x, k=kind: LV.factor(_closed_plus_one(x), k, 100), df)


def test_window_forgets_old_pairs_and_expanding_mutant_is_caught():
    df = frame()
    i = 380
    old = df["tp"] <= df["date"].iloc[i - 100]  # пары вне окна 100 сессий
    q = df.copy()
    q.loc[old, "rv"] *= 5.0
    assert np.isclose(LV.factor(df, "var", 100)[i], LV.factor(q, "var", 100)[i], rtol=0, atol=1e-12)
    assert not np.isclose(LV.factor(df, "var", 10**6)[i], LV.factor(q, "var", 10**6)[i], rtol=0, atol=1e-12)  # расширяющееся окно (≡ КЛ1) видит старое


def test_window_equals_expanding_kl1_when_window_not_binding():
    from models_v2.gl3v.kal import pit
    df = frame()
    c = LV.factor(df, "var", 10**6)
    k = pit.factor(df, "KL1")
    assert np.allclose(c, k, rtol=1e-12)  # A1 при неограниченном окне = КЛ1 (раскрыто в карточке)


def test_bad_rows_do_not_enter_estimate():
    df = frame()
    q = df.copy()
    q.loc[100, "rv"] = 0.0  # y = 0 — пара не входит
    assert np.isfinite(LV.factor(q, "var", 100)).all()
