"""Р4-H1: кадр пар full h1 для гибрида — каналы H, X, L из рядов full манифеста `CHANNELS_h1.json`, только строки с датой и t⁺ ≤ 2025-12-31 (фильтр при чтении).

Читаются только столбцы прогнозов (`f_s*`, `f`), `date`, `ticker`, `tp`; столбец факта `rv` (шкала О, у последних строк — RV 2026) не читается: цель шкалы С берётся
из склада M10 full (`frame2.with_states`). t⁺ берётся из ряда H (`tp`); ряды X и L обязаны иметь те же ключи, лишние строки L допускаются только как последняя строка бумаги
(её t⁺ после 2025-12-31). Кадр — формат `hchan.frame` (date, ticker, tp, lh, lh0, lx, lx42, ll, ll42); ничего из панели `data.load('full')` не читается.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from models_v2.gl3v.t4 import c1_m10 as M
from models_v2.gl3v.t4c2 import chan, hchan

END, FROM = M.END, pd.Timestamp("2017-01-01")
PAIRS = (("H", "lh", "lh0"), ("X", "lx", "lx42"), ("L", "ll", "ll42"))


def _cols(p) -> tuple:
    names = pq.ParquetFile(p).schema_arrow.names
    seeds = sorted(c for c in names if c.startswith("f_s")) or ["f"]
    return seeds, ("tp" in names)


def read_role(h: int, role: str) -> pd.DataFrame:
    """Ряд роли: date, ticker, [tp], lf (среднее ln по зёрнам/файлам), lf0 (первое зерно); даты 2017…2025-12-31, t⁺ ≤ 2025-12-31 там, где tp есть."""
    ln, base = [], None
    for rel in hchan.files_of(h, role)["full"]:
        p = hchan.ROOT / rel
        seeds, has_tp = _cols(p)
        cols = ["date", "ticker"] + (["tp"] if has_tp else []) + seeds
        flt = [("date", "<=", END), ("date", ">=", FROM)] + ([("tp", "<=", END)] if has_tp else [])
        d = pd.read_parquet(p, columns=cols, filters=flt)
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values(["date", "ticker"]).reset_index(drop=True)
        if base is None:
            base = d[["date", "ticker"] + (["tp"] if has_tp else [])]
        elif not (len(d) == len(base) and (d["date"].values == base["date"].values).all() and (d["ticker"].values == base["ticker"].values).all()):
            raise chan.SpecMismatch(f"{role}: ключи файлов зёрен не совпали")
        ln += [np.log(d[c].to_numpy(float)) for c in seeds]
    a = np.vstack(ln).T
    out = base.assign(lf=a.mean(axis=1), lf0=a[:, 0])
    out.attrs["n_seeds"] = a.shape[1]
    return out


def frame_full(h: int = 1) -> pd.DataFrame:
    """Кадр пар full: общие ключи трёх каналов (по H), t⁺ из H; L — те же ключи; шкала цели задаёт `frame2.with_states`."""
    hchan.load_manifest(h)
    rd = {r: read_role(h, r) for r, _, _ in PAIRS}
    base = rd["H"]
    if "tp" not in base or (base["tp"] > END).any() or (base["tp"] <= base["date"]).any():
        raise chan.SpecMismatch("ряд H: нет t⁺, t⁺ > 2025-12-31 или t⁺ ≤ даты")
    out = base[["date", "ticker", "tp"]].copy()
    for role, a, b in PAIRS:
        d = rd[role]
        if role != "H":
            d = _restrict(d, base, role)
        out[a], out[b] = d["lf"].to_numpy(float), d["lf0"].to_numpy(float)
    out.attrs["n_seeds"] = {r: rd[r].attrs["n_seeds"] for r, _, _ in PAIRS}
    return out.reset_index(drop=True)


def target_o(h: int = 1) -> pd.Series:
    """Цель шкалы О (RV диссертации) строк ряда H: индекс (date, ticker); читаются только строки с датой и t⁺ ≤ 2025-12-31 (фильтр при чтении) — диагностика шкалы О."""
    p = hchan.ROOT / hchan.files_of(h, "H")["full"][0]
    d = pd.read_parquet(p, columns=["date", "ticker", "tp", "rv"], filters=[("date", "<=", END), ("date", ">=", FROM), ("tp", "<=", END)])
    d["date"] = pd.to_datetime(d["date"])
    if (d["tp"] > END).any():
        raise chan.SpecMismatch("цель шкалы О: t⁺ > 2025-12-31")
    return d.set_index(["date", "ticker"])["rv"].sort_index()


def _restrict(d: pd.DataFrame, base: pd.DataFrame, role: str) -> pd.DataFrame:
    """Строки ряда роли по ключам H; лишние ключи допустимы только как последняя дата бумаги; нехватка ключей — отказ."""
    key = pd.MultiIndex.from_frame(base[["date", "ticker"]])
    dk = pd.MultiIndex.from_frame(d[["date", "ticker"]])
    keep = dk.isin(key)
    extra = d[~keep]
    last = d.groupby("ticker")["date"].transform("max")
    if (extra["date"] != last[~keep]).any():
        raise chan.SpecMismatch(f"{role}: лишние ключи не только последние даты бумаг")
    d = d[keep].reset_index(drop=True)
    if len(d) != len(base) or not (d["date"].values == base["date"].values).all() or not (d["ticker"].values == base["ticker"].values).all():
        raise chan.SpecMismatch(f"{role}: ключи не совпали с рядом H")
    return d
