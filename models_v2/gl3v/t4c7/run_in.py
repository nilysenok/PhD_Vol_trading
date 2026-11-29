"""Р5-C7R, K7-11: входы счёта цикла 7 (шкала О) — ключ-кадр, `Rows` (ln F⁰, ℓ, блоки x), ряды B0 и к1 из файлов цикла 5. Метрик кандидатов здесь нет.

B0 и к1 — пути рядов единицы dev `T4C5H<h>.unit_h<h>_O.pkl` (цикл 5), не живой FIX (№ 222 (б)); ключ единицы обязан совпасть с кадром C7 (`inputs.frame`) по (date, ticker, t⁺, y).
`rows_of` собирает `Rows` из кадра и таблицы блоков — одинаково для dev и для full (full-кадр и склад full строит `run_full.py`, ничего здесь не читая ≥ 2022).
Порядок столбцов X — `ladder.BLOCKS` (= `feat_h1.COLS`, `feat_h5.COLS5`, `feat_h22.COLS22`)."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c7 import feat_h1 as FE, feat_h22 as F22, feat_h5 as F5, inputs as I
from models_v2.gl3v.t4c7.lin import Rows

OUT = C2.ROOT / "data/regen/gl3v/T4"
COLS = {1: FE.COLS, 5: F5.COLS5, 22: F22.COLS22}


def c5_unit(h: int) -> Path:
    return OUT / f"T4C5H{h}.unit_h{h}_O.pkl"


def c5_snap(h: int) -> Path:
    return OUT / f"T4C5H{h}.full_in_h{h}.pkl"


def blocks_dev(h: int, fr: pd.DataFrame) -> pd.DataFrame:
    """Сырые блоки на строках кадра dev (бары и склад ≤ 2021-12-31; для h5 и h22 — разложение c, p, u dev)."""
    store = FE.load_store(I.DEV_END)
    if h == 1:
        K = I.keys(I.DEV_END, (1,))
        return FE.blocks(fr, store, K[["date", "ticker", "rv"]])
    if h == 5:
        K = I.keys(I.DEV_END, (5,))
        return F5.blocks5(fr, store, K[["date", "ticker", "rv"]], F5.load_parts("dev"), F5.closes(I.DEV_END))
    return F22.blocks22(fr, store, F5.load_parts("dev"))


def rows_of(h: int, fr: pd.DataFrame, B: pd.DataFrame) -> Rows:
    """`Rows`: tk — код бумаги (по алфавиту), ℓ, X = блоки в порядке `COLS[h]` (сырые), ln F⁰ = lk, y, d, t⁺. Строки кадра идут по (date, ticker)."""
    if not (B.index.equals(fr.index) and (B["ticker"].to_numpy() == fr["ticker"].to_numpy()).all() and (B["date"].to_numpy() == fr["date"].to_numpy()).all()):
        raise C2.SpecMismatch("блоки не выровнены с кадром C7")
    ns = lambda s: s.to_numpy("datetime64[ns]")  # noqa: E731
    return Rows(pd.factorize(fr["ticker"], sort=True)[0], fr["ell"].to_numpy(float), B[list(COLS[h])].to_numpy(float), fr["lk"].to_numpy(float),
                fr["y"].to_numpy(float), ns(fr["date"]), ns(fr["tp"]))


def check_key(fr: pd.DataFrame, key: pd.DataFrame) -> None:
    ok = len(fr) == len(key) and (fr["date"].to_numpy() == key["date"].to_numpy()).all() and (fr["ticker"].to_numpy() == key["ticker"].to_numpy()).all() \
        and (fr["tp"].to_numpy() == key["tp"].to_numpy()).all() and np.allclose(fr["y"], key["y"], rtol=1e-9, atol=0)
    if not ok:
        raise C2.SpecMismatch("ключ единицы цикла 5 не совпал с кадром C7 (date, ticker, t⁺, y)")


def load(h: int) -> dict:
    """Контекст dev: h, key (date, ticker, y, tp), rows, f0 = ln F⁰ (ядро + КЛ), b0 и c1k (ln прогноза, единица цикла 5), fr, B."""
    fr = I.frame(h, "dev")
    if fr["tp"].max() > I.DEV_END or fr["date"].max() > I.DEV_END:
        raise C2.SpecMismatch("dev: дата или t⁺ за границей 2021-12-31")
    with open(c5_unit(h), "rb") as f:
        u = pickle.load(f)
    key = u["key"][["date", "ticker", "y", "tp"]].reset_index(drop=True)
    check_key(fr, key)
    B = blocks_dev(h, fr)
    b0, c1k = np.asarray(u["series"]["B0"], float), np.asarray(u["series"]["C1k"], float)
    ctx = dict(h=h, scope="dev", key=key, rows=rows_of(h, fr, B), f0=fr["lk"].to_numpy(float), b0=b0, c1k=c1k, fr=fr, B=B, n_rows=len(key))
    if h == 5 and not np.array_equal(ctx["f0"], b0):
        raise C2.SpecMismatch("h5: F⁰ (HAR-C + КЛ1) ≠ B0 единицы цикла 5")
    return ctx
