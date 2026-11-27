"""Загрузка сохранённых рядов для отчёта Р3-GJR (только чтение): GJRZ, GJRD, GARCH(1,1), воспроизведение печати, HAR-J FINAL, XGBoost T2, LightGBM T3.

Каждый загрузчик возвращает список кадров (date, ticker, rv, f) — один на зерно (у T2, T3 их три; потери по зёрнам усредняются, как в их отчётах).
Окна: тест 2019 (`years = (2019,)`, ряд full), dev 2017–2021, full 2017–2025.
"""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import evalq, m17_series
from ..m7 import spec

OUT = spec.OUT
ROOT = spec.ROOT
V2B = ROOT / "moex_volatility/results/garch_10min_v2b/garch_10min_v2b_h{h}.parquet"
WINDOWS = {"тест 2019": ("full", (2019,)), "dev 2017–2021": ("dev", tuple(range(2017, 2022))), "full 2017–2025": ("full", tuple(range(2017, 2026)))}
LABEL = {"printed": "печатный файл v2b (первоначальная печать)", "print": "воспроизведение печати (σ² баров дня t, ошибка IRAO)",
         "noirao": "воспроизведение печати без бара IRAO", "gjrz": "GJRZ основная (10 мин, прогноз вперёд)", "gjrd": "GJRD дневная (дополнительная)",
         "sym": "GARCH(1,1) симметричный (упрощение)", "gjr_m7": "GJR M7 первоначальная многошаговая (отвергнута)", "final": "HAR-J FINAL",
         "xgb": "XGBoost T2", "lgb": "LightGBM T3"}


def _rd(path, rv: str = "y", f: str = "f") -> pd.DataFrame:
    d = pd.read_parquet(path).rename(columns={rv: "rv", f: "f"})[["date", "ticker", "rv", "f"]]
    d["date"] = pd.to_datetime(d["date"])
    return d


def _ser(key: str):
    return {s.key: s for s in m17_series.series()}[key]


def load(name: str, scope: str, h: int) -> list:
    """Кадры ряда `name` для окна scope (dev | full) и горизонта h."""
    if name == "printed":
        d = evalq.from_saved(pd.read_parquet(str(V2B).format(h=h)))
        d["date"] = pd.to_datetime(d["date"])
        return [d]
    if name in ("print", "noirao"):
        return [_rd(OUT / f"M7-GJRZD-{name}-full_h{h}.parquet")]
    paths = {"gjrz": f"M7-GJRZ-{scope}_h{h}", "gjrd": f"M7-GJRD-{scope}_h{h}", "sym": f"M7-GJR3-SYM-{scope}_h{h}", "gjr_m7": f"M7-GJR-{scope}_h{h}"}
    if name in paths:
        return [_rd(OUT / f"{paths[name]}.parquet")]
    if name == "final":
        return [_rd(ROOT / f"data/regen/gl3v/T1/T1-FULL-FINAL_h{h}.parquet")]
    frames, _ = _ser({"xgb": "t2", "lgb": "t3"}[name]).load(h)
    return frames


def paths_of(scope: str) -> list:
    """Файлы входов отчёта (для sha в заморозке): ряды GJR, воспроизведение печати, HAR-J FINAL, печатный файл, k2."""
    ps = [OUT / f"{k}-{scope}_h{h}.parquet" for k in ("M7-GJRZ", "M7-GJRD", "M7-GJR3-SYM", "M7-GJR") for h in spec.HORIZONS]
    return ps + [OUT / f"M7-GJRZD-{k}-full_h{h}.parquet" for k in ("print", "noirao") for h in spec.HORIZONS]


def common_L(names: tuple, scope: str, h: int, years: tuple):
    """Таблица потерь на ключах, общих для всех рядов `names` в годах `years` (одна `align`); зёрна усредняются в столбец `name`."""
    fr = {n: [d[d["date"].dt.year.isin(years)].set_index(["date", "ticker"]) for d in load(n, scope, h)] for n in names}
    common = None
    for lst in fr.values():
        for d in lst:
            idx = d.index[d["rv"] > 0]
            common = idx if common is None else common.intersection(idx)
    flat = {f"{n}#{i}": d.loc[common].reset_index() for n, lst in fr.items() for i, d in enumerate(lst)}
    L = evalq.align(flat)
    for n, lst in fr.items():
        L[n] = L[[f"{n}#{i}" for i in range(len(lst))]].mean(axis=1)
    return L[["date", "ticker", "rv", "year", *names]], {n: sum(len(d) for d in lst) // len(lst) for n, lst in fr.items()}, len(common)
