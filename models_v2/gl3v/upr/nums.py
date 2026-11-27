"""Р2-U: числа ячеек упрощения — М17 (common/m17.py), D1, DM NW, число параметров, решение по правилу (10). Столбец a — точная, b — простая."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import data, evalq, m17, stats
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c2 import c2_engine, c2_feat, c2_spec
from models_v2.gl3v.upr import series, spec as S

TOL_EQ = 1e-9  # «равно» в счёте бумаг, как в M17_ALL.csv


def pair_L(fa: list, fb: list) -> pd.DataFrame:
    """Пара на общих ключах (пересечение по всем кадрам) через `evalq.align`; потеря строки — среднее потерь по зёрнам (толкование (9))."""
    idx = lambda d: pd.MultiIndex.from_frame(d[d["rv"] > 0][["date", "ticker"]])  # noqa: E731
    common = None
    for d in fa + fb:
        common = idx(d) if common is None else common.intersection(idx(d))
    cut = lambda d: d.set_index(["date", "ticker"]).loc[lambda x: x.index.isin(common)].reset_index()  # noqa: E731
    L = evalq.align({f"a{i}": cut(d) for i, d in enumerate(fa)} | {f"b{i}": cut(d) for i, d in enumerate(fb)})
    L["a"] = L[[f"a{i}" for i in range(len(fa))]].mean(axis=1)
    L["b"] = L[[f"b{i}" for i in range(len(fb))]].mean(axis=1)
    return L[["date", "ticker", "rv", "year", "a", "b"]]


def n_params_t1(cfg: dict) -> int:
    """Оцениваемые параметры HAR-J: столбцы признаков + константа (пул) или 17 констант бумаг (FE)."""
    cfg = c2_engine.cfg_full(cfg)
    X, _ = c2_feat.build(engine.panel("dev"), cfg, None)
    return int(X.shape[1] + (len(data.TICKERS) if cfg["het"] == "fe" else 1))


def n_params(cell: S.Cell, which: str) -> int:
    """Число параметров: T1 — коэффициенты; T2 — число входов при тех же гиперпараметрах (толкование (15))."""
    if cell.team == "T1":
        cfg = {"precise": c2_spec.B0, "simple": c2_spec.DIAG["K6x0"][0], "lower": c2_spec.cfg_of("K1", "K1r")}[which]
        return n_params_t1(cfg)
    return len(data.HARJ_D0) if which == "simple" else len(data.feature_names("diss"))


def dev_equal(new: list, dev: list) -> dict:
    """Dev-часть нового ряда full против записанного dev-ряда: ключи, максимум |Δf|/f; пустое множество → отказ."""
    out = {"n_dev": 0, "n_missing": 0, "max_rel": 0.0}
    for a, b in zip(new, dev):
        m = b.merge(a, on=["date", "ticker"], how="left", suffixes=("", "_new"), validate="one_to_one")
        out["n_dev"] += len(m)
        out["n_missing"] += int(m["f_new"].isna().sum())
        out["max_rel"] = max(out["max_rel"], float((m["f_new"] / m["f"] - 1).abs().max()))
    if not out["n_dev"]:
        raise ValueError("dev-ряд пуст: сверять нечего")
    return out


def decide(m_p: float, m_s: float, p1_dev: float, goal: float) -> dict:
    """Правило (10): простая — достигает цели (М17 full ≤ цели) и на dev не хуже точной (p1 ≥ 0,05); рекомендованная — простая,
    если простая и её М17 full не хуже точной больше чем на 2 %, иначе точная."""
    ok_goal, ok_dev = bool(m_s <= goal), bool(p1_dev >= S.P_DEV)
    simple = ok_goal and ok_dev
    return {"ok_goal": ok_goal, "ok_dev": ok_dev, "simple": simple, "ratio": float(m_s / m_p),
            "recommended": "простая" if simple and m_s <= S.MAX_WORSE * m_p else "точная"}


def dm_precise_better(L: pd.DataFrame, h: int) -> dict:
    """DM NW (лаг max(h−1,1)): p1 — одностороннее p «точная (a) лучше простой (b)»; правило (10) проходит при p1 ≥ 0,05."""
    return stats.dm(L, "b", "a", h)["nw"]


def _win(L: pd.DataFrame, years) -> dict:
    r = m17.robust(L, ["a", "b"], years, base="a", tol=TOL_EQ)
    return {"a": r["a"], "b": r["b"], "d1": evalq.d1(L, ["a", "b"], years)}


def cell_stats(cell: S.Cell, new_dir=None) -> dict:
    """Все числа ячейки по рядам: full (2017–2025, общие ключи точной и простой), dev (записанные dev-ряды), DM, сверка dev-части."""
    Fp, Fs = series.load(cell.precise_full, cell.h), series.load(cell.uid, cell.h, new_dir)
    Dp, Ds = series.load(cell.precise_dev, cell.h), series.load(cell.simple_dev, cell.h)
    L, Ld = pair_L(Fp, Fs), pair_L(Dp, Ds)
    full, dev = _win(L, S.FULL_YEARS), _win(Ld, S.DEV_YEARS)
    LF, LD = L[L["year"].isin(S.FULL_YEARS)], Ld[Ld["year"].isin(S.DEV_YEARS)]
    dm = {w: dm_precise_better(x, cell.h) for w, x in (("dev", LD), ("full", LF))}
    g = S.goal(cell)
    res = {"cell": cell, "goal": g, "full": full, "dev": dev, "n_full": len(LF), "n_dev": len(LD), "p1_dev": dm["dev"]["p1"],
           "p1_full": dm["full"]["p1"], "t_dev": dm["dev"]["t"], "eq_simple": dev_equal(Fs, Ds), "eq_precise": dev_equal(Fp, Dp),
           "params": {w: n_params(cell, w) for w in ("precise", "simple")},
           "decision": decide(full["a"]["m17"], full["b"]["m17"], dm["dev"]["p1"], g)}
    res["lower"] = [lower_dev(cell, i) for i in cell.lower_dev]
    return res


def lower_dev(cell: S.Cell, id_: str) -> dict:
    """Вариант с меньшим числом параметров на dev: М17 dev, p1 «точная лучше» (правило (10) не проходит при p1 < 0,05)."""
    Ld = pair_L(series.load(cell.precise_dev, cell.h), series.load(id_, cell.h))
    Ld = Ld[Ld["year"].isin(S.DEV_YEARS)]
    return {"id": id_, "params": n_params(cell, "lower"), "m17": float(m17.m17(m17.per_ticker(Ld, ["b"], S.DEV_YEARS))["b"]),
            "p1": dm_precise_better(Ld, cell.h)["p1"]}
