"""Метрики листа В2-H1A: М17 dev (среднее по 17 бумагам от QLIKE бумаги, шкала О), эффект к базе, годы, бумаги, зёрна, DM, вердикт по условиям.

Только существующие функции: `common.evalq` (align, by_ticker), `common.stats.dm` (Ньюи–Уэст, h = 1), `t3.c2final.geo` (геометрическое среднее зёрен).
Знак: плюс — кандидат лучше базы (QLIKE ниже). Окно — dev, годы 2017–2021 (пул строк года внутри бумаги).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, stats
from models_v2.gl3v.lgbm_h1a import guard
from models_v2.gl3v.t3 import c2final

YEARS = guard.YEARS
THR_TERM, THR_GATE = 0.5, 1.5  # слагаемое цепочки и ворота цепочки, % М17 dev (PORYADOK разд. 1)
P_DM, P_CTRL = 0.10, 0.10


def read(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(guard.guard_path(path))
    df["date"] = pd.to_datetime(df["date"])
    guard.check_dates(df)
    return df


def geo(frames: dict) -> pd.DataFrame:
    return c2final.geo([frames[s] for s in sorted(frames)])


def m17(L: pd.DataFrame, name: str, years=YEARS) -> float:
    t = evalq.by_ticker(L, [name], years)[name]
    if len(t) != 17:
        raise RuntimeError(f"бумаг {len(t)}, ожидалось 17")
    return float(t.mean())


def gain(L: pd.DataFrame, base: str, cand: str, years=YEARS) -> float:
    return float(evalq.rel_adv(m17(L, cand, years), m17(L, base, years)))


def compare(base: dict, cand: dict) -> dict:
    """base, cand — {seed: прогноз}. Эффект геометрических средних зёрен; по зёрнам — парные ряды одного seed."""
    L = evalq.align({"b": geo(base), "c": geo(cand)})
    yg = [gain(L, "b", "c", [Y]) for Y in YEARS]
    tb = evalq.by_ticker(L, ["b", "c"], YEARS)
    dm = stats.dm(L, "b", "c", 1)["nw"]
    seeds = {}
    for s in sorted(cand):
        Ls = evalq.align({"b": base[s], "c": cand[s]})
        seeds[s] = gain(Ls, "b", "c")
    return {"m17_base": m17(L, "b"), "m17": m17(L, "c"), "gain": gain(L, "b", "c"), "year_gain": yg,
            "years_better": int(sum(g > 0 for g in yg)), "worst_year": min(yg), "tickers_better": int((tb["c"] < tb["b"]).sum()),
            "seed_gain": seeds, "p_dm": float(dm["p1"]), "t_dm": float(dm["t"]), "n": int(len(L))}


def conditions(r: dict, thr: float = THR_TERM, p_ctrl=None) -> dict:
    """Условия (а)–(д) и (е) карточек; (е) — по p контроля (None — не применимо/не посчитан)."""
    c = {"a": r["gain"] >= thr, "b": r["years_better"] >= 3 and r["worst_year"] >= -5.0, "v": r["tickers_better"] >= 10,
         "g": all(g > 0 for g in r["seed_gain"].values()), "d": r["p_dm"] < P_DM}
    c["e"] = None if p_ctrl is None else bool(p_ctrl < P_CTRL)
    return c


def passed(c: dict) -> bool:
    return all(v for v in c.values() if v is not None) and c["e"] is not None


def control_p(real_gain: float, ctrl_gains: list) -> float:
    """p по перестановкам: (1 + число реализаций контроля с эффектом не меньше реального) / (1 + число реализаций)."""
    return (1 + sum(g >= real_gain for g in ctrl_gains)) / (1 + len(ctrl_gains))


def seed_gain(base: dict, cand: pd.DataFrame, seed: int) -> float:
    """Эффект одного ряда (seed) против парного ряда базы — статистика контроля."""
    return gain(evalq.align({"b": base[seed], "c": cand}), "b", "c")


def saved_f2f(ext: Path = guard.EXT) -> dict:
    """Сохранённый F2f dev: ряды `T3c2.RG4` (K1p в ряду) по зёрнам, из `ext`, только чтение."""
    return {s: read(ext / f"data/regen/gl3v/T3/T3c2.RG4.h1.s{s}.parquet") for s in (42, 43, 44)}
