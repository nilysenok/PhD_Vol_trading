"""Р7-POW: чтение сохранённых dev-рядов и сборка рядов разностей потерь по датам. Только чтение; dev: t⁺ ≤ 2021-12-31 (сторож), full не читается.

Гибрид: единицы `T4*.unit_h*_O.pkl` (ключ date, ticker, y, tp; ряды ln F), потери QLIKE, ряд D_t как в `t4c9.stat9.d_series` (STAT_CARD),
x_t = T·D_t, так что mean(x) = М17(base) − М17(alt) (Σ D_t = разность М17).
LightGBM / XGBoost: три зерна 42–44, потери усредняются по зёрнам (как `t3.post.compare`, `t2.rule._align_pair`), x_t = `stats.daily_diff`.
"""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ..common import evalq, stats

ROOT = Path(__file__).resolve().parents[3]
REG = ROOT / "data/regen/gl3v"
END = pd.Timestamp("2021-12-31")
SEEDS = (42, 43, 44)
N_KEYS = {1: 21454, 5: 21386, 22: 21097}        # строк строгого dev по горизонтам (t⁺ ≤ 2021-12-31): ключи единиц гибрида

# Основные пары (объявлены до счёта): гибрид — действующий F против B0; LightGBM — ступень S5b (дообучение) против S5a; XGBoost — X2b (дообучение) против X2a.
HYBRID = {1: ("T4/T4C10H1.unit_h1_O.pkl", "HG", "B0"), 5: ("T4/T4C9H5.unit_h5_O.pkl", "F5c", "B0"), 22: ("T4/T4C9H22.unit_h22_O.pkl", "HS22", "B0")}
LGB = {"base": "S5a", "alt": "S5b"}
XGB = {"base": "T2-X2a", "alt": "T2-X2b"}
# Дополнительные пары для размаха (объявлены вместе с основными): ступени одного семейства подряд по цепочке карточки.
LGB_EXTRA = (("S1a.r2", "S2a"), ("S2a", "S5a"))
XGB_EXTRA = (("T2-X0", "T2-X1a"), ("T2-X1a", "T2-X2a"))


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def qlike(y, lnf) -> np.ndarray:
    r = np.asarray(y, float) / np.exp(np.asarray(lnf, float))
    return r - np.log(r) - 1.0


def _as_ln(v) -> np.ndarray:
    """Ряды единиц хранятся то в ln, то в уровне RV: у ln медиана отрицательна (RV ≪ 1 по шкале проекта)."""
    v = np.asarray(v, float)
    return v if np.nanmedian(v) < 0 else np.log(v)


def _guard_dates(d: pd.DataFrame, cols=("date",)) -> None:
    for c in cols:
        if pd.to_datetime(d[c]).max() > END:
            raise SystemExit(f"сторож dev: {c} > {END.date()}")


def hybrid_pair(h: int) -> dict:
    """Пара «действующий гибрид против B0» горизонта h: x = T·D_t, M17 базы, ключи и sha входа."""
    rel, alt_name, base_name = HYBRID[h]
    p = REG / rel
    d = pickle.load(open(p, "rb"))
    u = d.get("u", d)
    k = u["key"].reset_index(drop=True).copy()
    _guard_dates(k, ("date", "tp"))
    if len(k) != N_KEYS[h]:
        raise SystemExit(f"единица {rel}: строк {len(k)} ≠ {N_KEYS[h]}")
    k["date"] = pd.to_datetime(k["date"])
    lb, la = qlike(k["y"], _as_ln(u["series"][base_name])), qlike(k["y"], _as_ln(u["series"][alt_name]))
    if not (np.isfinite(lb).all() and np.isfinite(la).all()) or (k["y"].to_numpy() <= 0).any():
        raise SystemExit(f"единица {rel}: нечисловые потери или RV ≤ 0")
    n_i = k.groupby("ticker")["y"].transform("size").to_numpy(float)
    nt = k["ticker"].nunique()
    D = pd.Series((lb - la) / (nt * n_i), index=k["date"].to_numpy()).groupby(level=0).sum().sort_index()
    m17b = float(pd.Series(lb).groupby(k["ticker"].to_numpy()).mean().mean())
    return {"dates": D.index.to_numpy(), "x": D.to_numpy() * len(D), "D": D.to_numpy(), "m17_base": m17b, "n_rows": len(k), "n_tickers": nt,
            "label": f"{alt_name} против {base_name}", "inputs": {rel: sha_file(p)}}


def _seed_frames(paths: dict) -> dict:
    out = {}
    for name, p in paths.items():
        d = pd.read_parquet(p)
        if "y" in d.columns:                                          # формат T2: y, F
            d = d.rename(columns={"y": "rv", "F": "f"})
        d = d[["date", "ticker", "rv", "f"]].copy()
        d["date"] = pd.to_datetime(d["date"])
        _guard_dates(d)
        out[name] = d
    return out


def _gbm_paths(family: str, stage: str, h: int) -> dict:
    if family == "lgb":
        return {s: REG / f"T3/T3.{stage}.h{h}.s{s}.parquet" for s in SEEDS}
    return {s: REG / f"T2/{stage}_h{h}_s{s}.parquet" for s in SEEDS}


def gbm_pair(family: str, base: str, alt: str, h: int) -> dict:
    """Пара ступеней семейства «lgb» (T3) или «xgb» (T2): потери усреднены по зёрнам, x = `stats.daily_diff`."""
    pb, pa = _gbm_paths(family, base, h), _gbm_paths(family, alt, h)
    fr = {f"b{s}": d for s, d in _seed_frames(pb).items()} | {f"c{s}": d for s, d in _seed_frames(pa).items()}
    L = evalq.align(fr)
    if len(L) != N_KEYS[h]:
        raise SystemExit(f"{family} {base}/{alt} h{h}: строк {len(L)} ≠ {N_KEYS[h]} (не строгий dev)")
    L["_b"] = L[[f"b{s}" for s in SEEDS]].mean(axis=1)
    L["_c"] = L[[f"c{s}" for s in SEEDS]].mean(axis=1)
    x = stats.daily_diff(L, "_b", "_c")
    m17b = float(L.groupby("ticker")["_b"].mean().mean())
    ins = {str(p.relative_to(REG)): sha_file(p) for p in list(pb.values()) + list(pa.values())}
    return {"dates": x.index.to_numpy(), "x": x.to_numpy(), "L": L, "m17_base": m17b, "n_rows": len(L), "n_tickers": L["ticker"].nunique(),
            "label": f"{alt} против {base}", "inputs": ins}
