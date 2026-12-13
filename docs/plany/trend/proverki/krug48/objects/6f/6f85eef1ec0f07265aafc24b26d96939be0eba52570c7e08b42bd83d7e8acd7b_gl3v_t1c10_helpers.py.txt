"""Помощники тестов T1 цикла 10: синтетическая панель (AR(1) в ln RV, 3 бумаги, рабочие дни с 2014; столбцы rsv_pos, rsv_neg, rkurt), возмущение данных с года, мутант функции по исходному тексту.
Реальные данные здесь не читаются."""
from __future__ import annotations

import inspect
import textwrap

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data

JC = ("jump", "jump_annualized", "jump_lag1", "jump_lag5", "jump_lag22")


def synth(n: int = 2200, seed: int = 1, rho: float = 0.8, tickers=("A", "B", "C"), gamma_s: float = 0.0) -> pd.DataFrame:
    """ln RV_t = −6 + 0,2k + AR(1) + γ_s·s_{t−22}: s_t — знаковая доля полувариаций, независимая случайная величина в [−1; 1] (при γ_s ≠ 0 цель h = 22 зависит от s_d)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n)
    parts = []
    for k, t in enumerate(tickers):
        s = rng.uniform(-1, 1, n)
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = rho * x[i - 1] + 0.3 * rng.standard_normal() + (gamma_s * s[i - 22] if i >= 22 else 0.0)
        rv = np.exp(x - 6 + 0.2 * k)
        d = pd.DataFrame({"date": dates, "ticker": t, "rv": rv, "rsv_pos": rv * (1 + s) / 2, "rsv_neg": rv * (1 - s) / 2, "rkurt": rng.uniform(0.05, 0.6, n)})
        for c in JC:
            d[c] = np.exp(rng.normal(-9, 1, n))
        parts.append(d)
    return data._add_targets(pd.concat(parts).sort_values(["ticker", "date"]).reset_index(drop=True))


def perturbed(p: pd.DataFrame, from_year: int) -> pd.DataFrame:
    """Панель с данными (RV, полувариации, rkurt, скачки) с года `from_year`, изменёнными (RV ×3, скачки ×5, rkurt ×0,5, полувариации перераспределены); цели пересчитаны."""
    q = p[["date", "ticker", "rv", "rsv_pos", "rsv_neg", "rkurt", *JC]].copy()
    m = q["date"].dt.year >= from_year
    q.loc[m, "rsv_pos"], q.loc[m, "rsv_neg"] = 2.4 * q.loc[m, "rv"] * 0.9, 2.4 * q.loc[m, "rv"] * 0.1
    q.loc[m, "rv"] *= 3.0
    q.loc[m, "rkurt"] *= 0.5
    q.loc[m, list(JC)] *= 5.0
    return data._add_targets(q)


def equal_until(a: pd.DataFrame, b: pd.DataFrame, last_year: int) -> bool:
    k = lambda d: d[d["date"].dt.year <= last_year].sort_values(["ticker", "date"])["lnf"].to_numpy()  # noqa: E731
    return len(k(a)) == len(k(b)) > 0 and bool(np.array_equal(k(a), k(b)))


def mutant(fn, old: str, new: str):
    """Функция из исходного текста `fn` с подстановкой old → new; исполняется в глобальных именах исходного модуля. old обязан быть в тексте."""
    src = textwrap.dedent(inspect.getsource(fn))
    assert old in src, f"в {fn.__name__} нет {old!r}"
    live = fn.__globals__

    class Ns(dict):
        def __missing__(self, key):
            return live[key]

    ns = Ns()
    exec(src.replace(old, new, 1), ns)  # noqa: S102
    return ns[fn.__name__]
