"""Р5-C6H5: сборка входов ступеней h5 — кадр B0 h5 (ряд H = HAR-C + КЛ1, ln F), матрица признаков RB, ряд ln F_it пути AG; контроли. Без регистрации и счёта (83).

Кадр — `date, ticker, tp, y, lf` из `T4C4H5.unit_h5_O.pkl` (series B0), только dev (t⁺ ≤ 2021-12-31), упорядочен по (date, ticker).
Панель — `common/data.load("dev", "diss")`: признаки и окна кончаются днём d, цели ≥ 2022 в ней нет. Контроли применяются к панельным объектам ДО выравнивания на кадр.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.t1 import feat
from models_v2.gl3v.t1s import s_calc as S
from models_v2.gl3v.t4c6 import h5_ag as AG, h5_ctrl as K, h5_feat as F

ROOT = Path(__file__).resolve().parents[3]
PKL = ROOT / "data/regen/gl3v/T4/T4C4H5.unit_h5_O.pkl"
IMP = ROOT / "data/regen/gl3v/T4/T4C4K.full_h1.parquet"
DEV_END = pd.Timestamp("2021-12-31")


def load_h5(path: Path = PKL, series: str = "B0") -> pd.DataFrame:
    with open(path, "rb") as f:
        r = pickle.load(f)
    key, s = r["key"], np.asarray(r["series"][series], float)
    if len(key) != len(s):
        raise ValueError(f"ключ {len(key)} строк, ряд {len(s)}")
    fr = key.assign(lf=s)[["date", "ticker", "tp", "y", "lf"]]
    if fr["tp"].max() > DEV_END:
        raise RuntimeError(f"t⁺ {fr['tp'].max()} за границей dev")
    return fr.sort_values(["date", "ticker"]).reset_index(drop=True)


def to_fr(fr: pd.DataFrame, obj, p: pd.DataFrame) -> np.ndarray:
    """Значения панельного объекта (индекс как у `p`) на строках кадра по паре (date, ticker); нет строки — NaN."""
    mi = pd.MultiIndex.from_arrays([p["date"].to_numpy(), p["ticker"].to_numpy()])
    o = obj.set_axis(mi) if isinstance(obj, (pd.Series, pd.DataFrame)) else pd.Series(np.asarray(obj, float), index=mi)
    tgt = pd.MultiIndex.from_arrays([fr["date"].to_numpy(), fr["ticker"].to_numpy()])
    return o.reindex(tgt).to_numpy(float)


def rb_matrix(fr: pd.DataFrame, p: pd.DataFrame, control: str | None = None, seed: int | None = None) -> np.ndarray:
    """X (n, 7) признаков RB на строках кадра. control: None | "shift" (RBp, 252 строки бумаги без переноса) | "perm" (к2, блоки по 22, seed)."""
    f = F.features(p)
    if control == "shift":
        f = K.shift_by_ticker(f, p["ticker"], p["date"])
    elif control == "perm":
        f = K.perm_blocks_by_ticker(f, p["ticker"], p["date"], seed)
    elif control is not None:
        raise ValueError(f"control {control!r}")
    return to_fr(fr, f, p)


def ag_lnit(fr: pd.DataFrame, p: pd.DataFrame, models: dict, imp: pd.Series | None, control: str | None = None, seed: int | None = None, steps: int = AG.STEPS) -> np.ndarray:
    """ln F_it (путь h1, шаги 1…steps) на строках кадра. imp — ln A^{D1} с индексом (date, ticker); None — AG0 (без импульса). control — как у rb_matrix (AGp, к2)."""
    K._check_order(p["ticker"], p["date"])
    rv = feat.rv_pos(p)[0].to_numpy(float)
    W = AG.windows(rv, p["ticker"].to_numpy())
    X1, ok = S.x_of(p, "har3")
    X1 = np.where(ok[:, None], X1, np.nan)
    mi = pd.MultiIndex.from_arrays([p["date"].to_numpy(), p["ticker"].to_numpy()])
    iv = np.zeros(len(p)) if imp is None else imp.reindex(mi).to_numpy(float)
    ln_it = pd.Series(AG.ag_path(X1, W, p["date"].dt.year.to_numpy(), models, iv, steps), index=p.index)
    if control == "shift":
        ln_it = K.shift_by_ticker(ln_it, p["ticker"], p["date"])
    elif control == "perm":
        ln_it = K.perm_blocks_by_ticker(ln_it, p["ticker"], p["date"], seed)
    elif control is not None:
        raise ValueError(f"control {control!r}")
    return to_fr(fr, ln_it, p)
