"""HARJ-H1: инструменты тестов — источник-мутанты (копия модуля с одной подложенной правкой, исполняется в памяти, на диск не пишется) и синтетическая панель той же формы, что `data.load`."""
from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine


def load_mutant(mod_name: str, old: str, new: str, tag: str):
    """Копия модуля `mod_name` с единственной заменой `old` → `new`; относительные импорты работают (тот же пакет). Замена обязана встретиться ровно один раз."""
    mod = importlib.import_module(mod_name)
    src = Path(mod.__file__).read_text(encoding="utf-8")
    if src.count(old) != 1:
        raise AssertionError(f"мутация {tag}: фрагмент встречается {src.count(old)} раз в {mod_name}")
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(f"{mod_name}__mut_{tag}", loader=None))
    m.__package__, m.__file__ = mod.__package__, mod.__file__
    exec(compile(src.replace(old, new), mod.__file__, "exec"), m.__dict__)
    return m


def raw_panel(seed: int = 1, tickers: tuple = ("AAA", "BBB", "CCC"), start: str = "2014-06-02", end: str = "2021-12-31") -> pd.DataFrame:
    """Сырые столбцы синтетической панели: date, ticker, rv (логнормальный AR(1)), jump (доля rv, 30 % нулей)."""
    rng, rows = np.random.default_rng(seed), []
    days = pd.bdate_range(start, end)
    for k, t in enumerate(tickers):
        z = np.zeros(len(days))
        for i in range(1, len(days)):
            z[i] = 0.8 * z[i - 1] + 0.5 * rng.standard_normal()
        rv = 1e-4 * np.exp(z + 0.2 * k)
        j = rv * rng.random(len(days)) * 0.3 * (rng.random(len(days)) > 0.3)
        rows.append(pd.DataFrame({"date": days, "ticker": t, "rv": rv, "jump": j}))
    return pd.concat(rows, ignore_index=True)


def finish(raw: pd.DataFrame) -> pd.DataFrame:
    """Достраивает столбцы панели проекта: скачки (годовой, лаги), окна rv и цели y{h}, tp{h} (`data._add_targets`)."""
    g = raw.sort_values(["ticker", "date"]).reset_index(drop=True)
    by = g.groupby("ticker", sort=False)["jump"]
    g["jump_annualized"] = g["jump"] * np.sqrt(252)
    for k in (1, 5, 22):
        g[f"jump_lag{k}"] = by.shift(k).fillna(0.0)
    return data._add_targets(g)


def perturb(raw: pd.DataFrame, date_from: str, factor: float = 3.0) -> pd.DataFrame:
    """Копия сырой панели, где rv и jump с даты `date_from` умножены на factor (производные столбцы пересчитывает `finish`)."""
    out = raw.copy()
    m = out["date"] >= pd.Timestamp(date_from)
    out.loc[m, ["rv", "jump"]] = out.loc[m, ["rv", "jump"]].to_numpy() * factor
    return out


def anchor_model(calc_mod, p: pd.DataFrame, step, a: int) -> dict:
    """Модель якоря a по панели `p` модулем расчёта `calc_mod` (боевой или мутант) — тем же путём, что `forecast`."""
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": step.svob})
    X, ok = calc_mod.x_form(p, step.form)
    pr = data.pairs(p, 1)
    return calc_mod.fit_anchor(pr, X, ok, p["ticker"].to_numpy(), cfg, a, step.form, step.svob)


def split_test(p: pd.DataFrame, year: int) -> np.ndarray:
    """Индексы строк теста года `year` (для проверок)."""
    cfg = engine.cfg_full({"timing": "d0", "jump": "none"})
    return wf.split(data.pairs(p, 1), year, 0, cfg["rule"], cfg["freq"], cfg["window"], 0).test
