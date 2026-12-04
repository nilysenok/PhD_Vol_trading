"""Чтение сохранённых рядов и панели RV (только чтением из data-root) и защита окна dev."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from models_v2.gl3v.lgbm_h22a import anchors

CUT = pd.Timestamp("2021-12-31")
SEEDS = (42, 43, 44)
TICKERS = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")
BAN = ("full", "fwd", "OTL", "PROTOKOL_OTLOZH")
T3 = "data/regen/gl3v/T3/"
PANEL = "moex_volatility/data/features/features_all.parquet"
M17_F3_DEV = 0.526468  # FIX/FIX_h22.json, COVERAGE/TSELI_12.csv


def src(root, rel: str, log: list | None = None) -> Path:
    """Путь входа внутри data-root; запрещённые имена и отсутствующий файл — отказ."""
    if any(b in rel for b in BAN):
        raise SystemExit(f"отказ: запрещённый вход {rel}")
    p = Path(root) / rel
    if not p.exists():
        raise SystemExit(f"нет входа {rel} в {root}")
    if log is not None:
        log.append({"file": rel, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()[:16]})
    return p


def guard_dev(df: pd.DataFrame, what: str) -> None:
    """Отказ, если в расчёт попала дата или дата цели позже 31.12.2021 (или цель без даты)."""
    if pd.to_datetime(df["date"]).max() > CUT:
        raise SystemExit(f"отказ: {what}: дата позже {CUT.date()}")
    if "tp" in df.columns and (df["tp"].isna().any() or pd.to_datetime(df["tp"]).max() > CUT):
        raise SystemExit(f"отказ: {what}: строка с t⁺ > {CUT.date()} или без t⁺")


def read_panel(root, log: list | None = None) -> pd.DataFrame:
    """RV 17 бумаг; даты > 31.12.2021 отсекаются при чтении (не загружаются)."""
    t = ds.dataset(src(root, PANEL, log)).to_table(columns=["date", "ticker", "rv"], filter=ds.field("date") <= CUT.to_pydatetime()).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    P = t[t["ticker"].isin(TICKERS)]
    if set(P["ticker"]) != set(TICKERS):
        raise SystemExit("отказ: в панели не все 17 бумаг")
    return P


def read_series(root, rel: str, log: list | None = None) -> pd.DataFrame:
    df = pd.read_parquet(src(root, rel, log))
    df["date"] = pd.to_datetime(df["date"])
    guard_dev(df, rel)
    return df


def geo(root, rels: list, keys: pd.DataFrame, log: list | None = None) -> np.ndarray:
    """exp(среднее ln f) рядов rels на ключах keys."""
    idx = pd.MultiIndex.from_frame(keys[["date", "ticker"]])
    lf = np.mean([np.log(read_series(root, r, log).set_index(["date", "ticker"])["f"].reindex(idx).to_numpy()) for r in rels], axis=0)
    if not np.isfinite(lf).all():
        raise SystemExit("отказ: ключи рядов не совпали")
    return np.exp(lf)


def build_frame(root, log: list | None = None, P: pd.DataFrame | None = None, base_rel: str = T3 + "T3c3.F3.h22.s0.parquet") -> pd.DataFrame:
    """Кадр dev: ключи, цель, t⁺, якоря am, ag и сохранённые ряды f3, n42…n44, m42…m44, mon, s10."""
    P = anchors.pairs_of(anchors.roll_anchors(read_panel(root, log) if P is None else P))
    D = read_series(root, base_rel, log).rename(columns={"f": "f3"})
    D = D.merge(P.drop(columns="rv"), on=["date", "ticker"], how="left", validate="one_to_one")
    guard_dev(D, "кадр")
    if not np.allclose(D["rv"], D["y"], rtol=1e-12):
        raise SystemExit("отказ: факт ряда ≠ RV панели дня t⁺")
    D = D[D["rv"] > 0].sort_values(["date", "ticker"]).reset_index(drop=True)
    for s in SEEDS:
        D[f"n{s}"] = geo(root, [T3 + f"T3c3.NOES.h22.s{s}.parquet"], D, log)
        D[f"m{s}"] = geo(root, [T3 + f"T3c11.M22.h22.s{s}.parquet"], D, log)
    D["mon"] = np.exp(np.mean([np.log(D[f"m{s}"]) for s in SEEDS], axis=0))
    D["s10"] = geo(root, [T3 + "T3c7.S10av.h22.s0.parquet"], D, log)
    D["yr"] = D["date"].dt.year
    return D
