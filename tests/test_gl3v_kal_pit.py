"""Калибровка уровня КЛ1–КЛ6 (`kal/pit.py`): известный ответ на ручном счёте, PIT («закрыто + 1», параметр по всей выборке), мутанты.

Мутанты — копии `pit.py` с одной подложенной ошибкой в `scratchpad/gl3v/R3KAL/`. Тест в сеть не ходит.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.kal import pit

SRC = Path(pit.__file__)
MUT = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R3KAL")
H = 3  # t⁺ = дата + 3 календарных дня


def _frame(n: int = 80, tickers=("A", "B"), seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for t in tickers:
        d = pd.date_range("2017-01-02", periods=n, freq="D")
        y = np.exp(rng.normal(0, 0.5, n))
        f = np.exp(rng.normal(0, 0.3, n))
        rows.append(pd.DataFrame({"date": d, "ticker": t, "rv": y, "f": f, "tp": d + pd.Timedelta(days=H)}))
    return pd.concat(rows, ignore_index=True)


def _closed(df: pd.DataFrame, d, ticker=None) -> pd.DataFrame:
    m = df["tp"] <= d
    return df[m & (df["ticker"] == ticker)] if ticker else df[m]


def _manual(df: pd.DataFrame, variant: str, min_pairs: int = pit.MIN_PAIRS) -> np.ndarray:
    """Независимый ручной счёт по строкам (цикл по строкам, без накопительных сумм)."""
    out = np.ones(len(df))
    for i, r in enumerate(df.itertuples()):
        p = _closed(df, r.date, r.ticker if variant == "KL4" else None)
        if len(p) < min_pairs:
            continue
        e = np.log(p["rv"] / p["f"])
        out[i] = {"KL1": lambda: np.exp(np.var(e, ddof=1) / 2), "KL2": lambda: np.mean(np.exp(e)),
                  "KL3": lambda: np.mean(p["rv"] / p["f"]), "KL4": lambda: np.mean(p["rv"] / p["f"])}[variant]()
    return out


@pytest.mark.parametrize("variant", ["KL1", "KL2", "KL3", "KL4"])
def test_known_answer_manual(variant):
    df = _frame()
    assert np.allclose(pit.factor(df, variant), _manual(df, variant), rtol=1e-12, atol=0)
    assert (pit.factor(df, variant) != 1.0).any()  # проверка не пустая: часть строк калибруется


def test_before_min_pairs_c_is_one():
    df = _frame(n=70)
    c = pit.factor(df, "KL3")
    first = df.groupby("ticker")["date"].transform(lambda s: s.rank()).to_numpy()
    assert (c[first <= 5] == 1.0).all()


def test_kl5_pools_three_horizons_same_closed_rule():
    a, b, c3 = _frame(seed=1), _frame(seed=2), _frame(seed=3)
    got = pit.factor(a, "KL5", [a, b, c3])
    pool = pd.concat([a, b, c3])
    exp = np.ones(len(a))
    for i, r in enumerate(a.itertuples()):
        p = _closed(pool, r.date)
        if len(p) >= pit.MIN_PAIRS:
            exp[i] = np.mean(p["rv"] / p["f"])
    assert np.allclose(got, exp, rtol=1e-12, atol=0) and not np.allclose(got, pit.factor(a, "KL3"))


def test_kl6_known_answer_small_half_life(monkeypatch):
    monkeypatch.setattr(pit, "HALF_LIFE", 5)
    monkeypatch.setattr(pit, "MIN_PAIRS", 4)
    df = _frame(n=40, tickers=("A",))
    d, tp = df["date"].to_numpy(), df["tp"].to_numpy()
    grid = np.unique(np.concatenate([d, tp]))
    e = np.log(df["rv"] / df["f"]).to_numpy()
    exp = np.ones(len(df))
    for i in range(len(df)):
        k = np.searchsorted(grid, d[i])
        mask = tp <= d[i]
        if mask.sum() < 4:
            continue
        w = 0.5 ** ((k - np.searchsorted(grid, tp[mask])) / 5)
        exp[i] = np.exp((w * e[mask]).sum() / w.sum())
    assert np.allclose(pit.factor(df, "KL6"), exp, rtol=1e-12, atol=0) and (exp != 1).any()


@pytest.mark.parametrize("variant", ["KL1", "KL2", "KL3", "KL4", "KL6"])
def test_pit_future_targets_do_not_change_past_factors(variant):
    df = _frame(n=120)
    cut = pd.Timestamp("2017-03-20")
    c0 = pit.factor(df, variant)
    df2 = df.copy()
    late = df2["tp"] > cut  # пары, закрытые после cut: их факт меняем
    df2.loc[late, "rv"] = df2.loc[late, "rv"] * 7.0
    c1 = pit.factor(df2, variant)
    past = (df["date"] <= cut).to_numpy()
    assert np.array_equal(c0[past], c1[past]) and not np.array_equal(c0[~past], c1[~past])


def _mutant(name: str, old: str, new: str):
    src = SRC.read_text(encoding="utf-8")
    assert src.count(old) == 1, f"якорь мутанта {name!r}: {src.count(old)} вхождений"
    MUT.mkdir(parents=True, exist_ok=True)
    p = MUT / f"pit_{name}.py"
    p.write_text(src.replace(old, new), encoding="utf-8")
    sp = importlib.util.spec_from_file_location(f"pit_{name}", p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def _caught(m) -> bool:
    """Мутант пойман, если хоть один из ручных/PIT-тестов на его функции падает."""
    df = _frame(n=120)
    for v in ("KL1", "KL2", "KL3", "KL4"):
        if not np.allclose(m.factor(df, v), _manual(df, v), rtol=1e-12, atol=0):
            return True
    cut = pd.Timestamp("2017-03-20")
    df2 = df.copy()
    df2.loc[df2["tp"] > cut, "rv"] *= 7.0
    past = (df["date"] <= cut).to_numpy()
    return not np.array_equal(m.factor(df, "KL3")[past], m.factor(df2, "KL3")[past])


def test_honest_pit_is_not_caught_as_mutant():
    assert not _caught(pit)


def test_mutant_closed_plus_one_caught():
    old = 'n = np.searchsorted(tp[o], d_query, side="right")'
    assert _caught(_mutant("zakryto_plus_odin", old, 'n = np.searchsorted(tp[o], d_query + np.timedelta64(1, "D"), side="right")'))


def test_mutant_whole_sample_caught():
    old = 'n = np.searchsorted(tp[o], d_query, side="right")'
    assert _caught(_mutant("po_vsej_vyborke", old, "n = np.full(len(d_query), len(tp))"))


def test_mutant_kl1_without_s2_caught():
    assert _caught(_mutant("kl1_bez_s2", "c = np.exp(var / 2.0)", "c = np.exp(var * 0.0)"))


def test_mutant_kl1_s2_from_future_caught():
    old = "var = np.maximum((s[:, 1] - s[:, 0] ** 2 / nn) / (nn - 1.0), 0.0)"
    assert _caught(_mutant("kl1_s2_po_budushchemu", old, "var = np.full(len(nn), 0.25)"))


def test_mutant_min_pairs_ignored_caught():
    assert _caught(_mutant("min_pairs_ignored", "return np.where(n >= MIN_PAIRS, c, 1.0)", "return c"))


def test_mutant_kl6_future_pair_caught():
    """КЛ6: пара с t⁺ = d + 1 допущена в EWMA (сдвиг на сессию вперёд) — PIT-тест падает."""
    m = _mutant("kl6_plus_one", "kt = np.searchsorted(grid, tp[g])", "kt = np.maximum(np.searchsorted(grid, tp[g]) - 1, 0)")
    df = _frame(n=120)
    cut = pd.Timestamp("2017-03-20")
    df2 = df.copy()
    df2.loc[df2["tp"] > cut, "rv"] *= 7.0
    past = (df["date"] <= cut).to_numpy()
    assert not np.array_equal(m.factor(df, "KL6")[past], m.factor(df2, "KL6")[past])


def test_unknown_variant_refused():
    with pytest.raises(ValueError):
        pit.factor(_frame(), "KL9")


def test_nonpositive_rv_pairs_not_in_pool():
    df = _frame(n=100)
    d2 = df.copy()
    d2.loc[5, "rv"] = 0.0
    c = pit.factor(d2, "KL3")
    assert np.isfinite(c).all() and (c > 0).all()
