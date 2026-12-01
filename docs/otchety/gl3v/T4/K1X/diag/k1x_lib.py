"""Р9-K1X (arhitektor): общие загрузчики диагностики. Только dev-ряды K1s (`T4K1SH1.*.dev_h1.parquet`, строки t⁺ ≤ 2021-12-31), реестр и ряды не пишутся.

Ряд K1s хранит date, ticker, tp, y, lnf (= база + K1s), lb0 (= база), g2 (строгий PIT: выплата утверждена к d). Строки гэпа — g2 > 0.
М17 — как `t4c2.rule.m17_dev` (строки с y > 0, годы 2017–2021 по дате строки, среднее по бумаге, затем по 17 бумагам); сверка с `t4c2.final.scores` — в `REPRO`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT))

T4 = ROOT / "data/regen/gl3v/T4"
OUT = Path(__file__).resolve().parents[1]
DEV_END = np.datetime64("2021-12-31")
SER = {"HGT": "T4K1SH1.K1.dev_h1.parquet", "HAR-J": "T4K1SH1.X.HARJ.dev_h1.parquet", "XGBoost": "T4K1SH1.X.XGB.dev_h1.parquet", "LightGBM": "T4K1SH1.X.LGBM.dev_h1.parquet"}
MDE_H1 = 1.63  # % М17 dev h1, MDE(0,5) `T4/MOSHCHNOST.md`


def load(name: str) -> pd.DataFrame:
    d = pd.read_parquet(T4 / SER[name])
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    if (d["tp"].to_numpy("datetime64[D]") > DEV_END).any():
        raise RuntimeError(f"{name}: строки за границей dev")
    return d.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True) if "seed" not in d.columns else d


def qlike(y, lnf) -> np.ndarray:
    r = np.asarray(y, float) / np.exp(np.asarray(lnf, float))
    return r - np.log(r) - 1.0


def m17(d: pd.DataFrame, lnf, mask=None) -> float:
    """М17 dev; mask — потери прочих строк обнуляются (вклад группы строк в М17)."""
    ok = d["y"].to_numpy(float) > 0
    q = qlike(np.where(ok, d["y"], 1.0), lnf)
    if mask is not None:
        q = np.where(mask, q, 0.0)
    s = pd.Series(q[ok]).groupby(d["ticker"].to_numpy()[ok]).mean()
    if len(s) != 17:
        raise RuntimeError(f"бумаг {len(s)}")
    return float(s.mean())


def k1s(lnf0, g2) -> np.ndarray:
    """Слой K1s (`t4k1.layer`): ln(F⁰ + g²) на строках g² > 0, прочие — побитно."""
    lnf0, g2 = np.asarray(lnf0, float), np.asarray(g2, float)
    return np.where(g2 > 0, np.log(np.exp(lnf0) + np.where(g2 > 0, g2, 0.0)), lnf0)


def pct(base: float, alt: float) -> float:
    """Выигрыш, %: плюс — alt лучше base."""
    return 100.0 * (base - alt) / base


def years_better(d: pd.DataFrame, lb, la) -> tuple:
    yr = d["date"].dt.year.to_numpy()
    out = []
    for Y in range(2017, 2022):
        m = yr == Y
        if m.any():
            sub = d[m].reset_index(drop=True)
            out.append(pct(m17(sub, np.asarray(lb)[m]), m17(sub, np.asarray(la)[m])))
    return sum(x > 0 for x in out), min(out), out
