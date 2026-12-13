"""Р7-K11A: общие помощники тестов цикла 11А — синтетический кадр h1 (как `kadr11a.frame`), мутанты исходного текста модуля (в памяти, без записи на диск), быстрая сетка деревьев.
Боевых файлов и реестра не читает и не пишет. Сам файл тестов не содержит."""
from __future__ import annotations

import importlib.util
import types

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c10 import feat10 as FE


def synth_frame(nt: int = 17, seed: int = 3, info: float = 1.0, start="2017-01-02", end="2020-12-30") -> dict:
    """Кадр h1: ln RV — AR(1); b0c8 и lin — две оценки с шумом, hh = ½(b0c8 + lin) ТОЧНО (тождество кадра); hg = b0c8 + 0,5·(hh − b0c8); X — 23 признака, в HG_COLS[0] — сигнал, которого нет в опорах (info·0,5 в ln цели)."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(start, end)
    n = len(cal)
    parts = []
    for t in range(nt):
        lat = np.zeros(n)
        for i in range(1, n):
            lat[i] = 0.96 * lat[i - 1] + rng.normal(0, 0.1)
        lat = lat - 8.0 + 0.1 * t
        idx = np.arange(n - 1)
        sig = rng.normal(size=len(idx))
        ly = lat[idx + 1] + rng.normal(0, 0.25, len(idx)) + 0.5 * info * sig
        X = rng.normal(size=(len(idx), len(FE.INT_COLS)))
        X[:, FE.INT_COLS.index(FE.HG_COLS[0])] = sig
        b0c8 = lat[idx] + rng.normal(0, 0.1, len(idx))
        lin = lat[idx] + rng.normal(0, 0.1, len(idx))
        df = pd.DataFrame({"date": cal[idx], "ticker": f"T{t:02d}", "tp": cal[idx + 1], "y": np.exp(ly), "b0c8": b0c8, "lin": lin, "lk": lat[idx] + rng.normal(0, 0.1, len(idx))})
        parts.append((df, X))
    df = pd.concat([p[0] for p in parts], ignore_index=True)
    X = np.vstack([p[1] for p in parts])
    o = np.lexsort((df["ticker"].to_numpy(), df["date"].to_numpy()))
    df, X = df.iloc[o].reset_index(drop=True), X[o]
    ns = lambda s: s.to_numpy("datetime64[ns]")  # noqa: E731
    hh = 0.5 * (df["b0c8"].to_numpy() + df["lin"].to_numpy())
    return dict(h=1, key=df[["date", "ticker", "y", "tp"]].copy(), tk=pd.factorize(df["ticker"], sort=True)[0], d=ns(df["date"]), tp=ns(df["tp"]), y=df["y"].to_numpy(float), hh=hh,
                b0c8=df["b0c8"].to_numpy(float), lin=df["lin"].to_numpy(float), hg=0.5 * (hh + df["b0c8"].to_numpy()), lk=df["lk"].to_numpy(float), X=X, cols=list(FE.INT_COLS),
                c1k=np.full(len(df), -8.0), n_in=len(df))


def synth_walk(nt: int = 4, seed: int = 5, signal: float = 0.6, years=("2016-01-04", "2020-12-31")) -> dict:
    """Малая выборка для прохода деревьев: 13 признаков, опора, сигнал в первом столбце."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(*years)
    n = len(cal)
    parts = []
    for t in range(nt):
        x = rng.normal(size=(n - 1, 13))
        off = -8.0 + 0.2 * t + 0.1 * rng.normal(size=n - 1)
        y = np.exp(off + signal * x[:, 0]) * rng.gamma(20.0, 1 / 20.0, n - 1)
        parts.append(dict(d=cal[: n - 1].to_numpy(), tp=cal[1:].to_numpy(), tk=np.full(n - 1, t), y=y, off=off, X=x))
    c = {k: np.concatenate([p[k] for p in parts]) for k in ("d", "tp", "tk", "y", "off")} | {"X": np.vstack([p["X"] for p in parts])}
    o = np.lexsort((c["d"], c["tk"]))
    return {k: v[o] for k, v in c.items()}


def mutant(modname: str, old: str, new: str) -> types.ModuleType:
    """Копия модуля с одной заменой исходного текста (в памяти): старой подстроки обязательно ровно `old` (иначе мутант не действует — отказ теста)."""
    spec = importlib.util.find_spec(modname)
    text = open(spec.origin, encoding="utf-8").read()
    assert text.count(old) >= 1, f"мутант не действует: {old!r} не найдено в {modname}"
    m = types.ModuleType(modname + "__mut")
    m.__file__ = spec.origin
    exec(compile(text.replace(old, new), spec.origin, "exec"), m.__dict__)
    return m
