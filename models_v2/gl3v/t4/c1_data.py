"""Цикл 1 гибрида (T4-D1, dev): каналы цикла 1 (HAR-J FINAL, XGBoost, LightGBM), панель пар и шкалы О / С.

Канал XGBoost / LightGBM — геометрическое среднее прогнозов трёх зёрен 42, 43, 44 (Q-T4-1); рядом — зерно 42.
Кадр пар `frame(h)`: date, ticker, y (RV дня t+h шкалы О), tp (дата t⁺), lh/lx/ll — ln прогноза HAR-J / XGBoost / LightGBM,
lx42/ll42 — те же для зерна 42. Только даты 2017…2021 (dev), строки rv <= 0 исключены (у всех рядов одинаково).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, evalq

ROOT = Path(__file__).resolve().parents[3]
CH = ROOT / "data/regen/gl3v"
SEEDS = (42, 43, 44)
H = (1, 5, 22)
DEV_YEARS = tuple(range(2017, 2022))
# D1 dev каналов по карточке C1 разд. 0 (T1/C1/C1_DEV, T2/C1/C1_DEV, T3/C1/C1_DEV)
D1_FROZEN = {"H": {1: 0.3025, 5: 0.3969, 22: 0.5355}, "X": {1: 0.2952, 5: 0.4364, 22: 0.5596},
             "L": {1: 0.2827, 5: 0.4137, 22: 0.5543}}


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def paths(h: int) -> dict:
    """Файлы рядов цикла 1: H (один), X и L (по зёрнам)."""
    x = f"T2/T2-X4a.r2_h5_s{{s}}.parquet" if h == 5 else f"T2/T2-X2a_h{h}_s{{s}}.parquet"
    return {"H": [CH / f"T1/T1-C1-CH-C2-K1+K5a_h{h}.parquet"],
            "X": [CH / x.format(s=s) for s in SEEDS], "L": [CH / f"T3/T3.F.h{h}.s{{s}}.parquet".format(s=s) for s in SEEDS]}


def _read(p: Path, col: str, ycol: str) -> pd.DataFrame:
    d = pd.read_parquet(p, columns=["date", "ticker", ycol, col])
    d["date"] = pd.to_datetime(d["date"])
    d = d[(d["date"] >= "2017-01-01") & (d["date"] <= "2021-12-31")]
    return d.rename(columns={ycol: "y", col: "f"}).sort_values(["date", "ticker"]).reset_index(drop=True)


def _lnf(frames: list) -> np.ndarray:
    return np.mean([np.log(f["f"].to_numpy(float)) for f in frames], axis=0)


def _same(base: pd.DataFrame, d: pd.DataFrame, name: str) -> None:
    if len(d) != len(base) or not (d["date"].values == base["date"].values).all() or \
            not (d["ticker"].values == base["ticker"].values).all():
        raise evalq.KeyMismatch(f"{name}: ключи не совпадают с каналом H")
    if not np.allclose(d["y"].to_numpy(float), base["y"].to_numpy(float), rtol=1e-9, atol=0):
        raise evalq.KeyMismatch(f"{name}: факт не совпадает с каналом H")


def frame(h: int) -> pd.DataFrame:
    """Кадр пар горизонта h (шкала О). Проверка: ключи и факт трёх каналов и панели L0 совпадают."""
    p = paths(h)
    hh = _read(p["H"][0], "f", "y")
    cols = {"lh": np.log(hh["f"].to_numpy(float))}
    for name, key, ycol, col in (("X", "lx", "y", "F"), ("L", "ll", "rv", "f")):
        fr = [_read(q, col, ycol) for q in p[name]]
        for i, d in enumerate(fr):
            _same(hh, d, f"{name}.s{SEEDS[i]}")
        cols[key], cols[key + "42"] = _lnf(fr), np.log(fr[0]["f"].to_numpy(float))
    out = hh[["date", "ticker", "y"]].copy()
    for k, v in cols.items():
        out[k] = v
    pr = data.pairs(data.load("dev"), h).set_index(["date", "ticker"])
    key = pd.MultiIndex.from_frame(out[["date", "ticker"]])
    if not key.isin(pr.index).all() or not np.allclose(pr.loc[key, "y"].to_numpy(float), out["y"].to_numpy(float), rtol=1e-9, atol=0):
        raise evalq.KeyMismatch("панель L0 (data.pairs) не совпадает с рядами каналов")
    out["tp"] = pr.loc[key, "tp"].to_numpy()
    out = out[out["y"] > 0].reset_index(drop=True)
    if out["tp"].max() > pd.Timestamp("2021-12-31") or out["date"].max() > pd.Timestamp("2021-12-31"):
        raise data.ScopeError("кадр цикла 1: дата или t⁺ > 2021-12-31")
    return out


def series(fr: pd.DataFrame, lf, name: str = "f") -> pd.DataFrame:
    """Прогноз в формате L0: date, ticker, rv, f."""
    return pd.DataFrame({"date": fr["date"], "ticker": fr["ticker"], "rv": fr["y"], "f": np.exp(np.asarray(lf, float))})


def d1_of(fr: pd.DataFrame, lf, years=DEV_YEARS) -> float:
    """D1 одного ряда прогноза на кадре."""
    L = evalq.align({"s": series(fr, lf)})
    return float(evalq.d1(L, ["s"], years)["s"])


def channel_rows(fr: pd.DataFrame) -> dict:
    """D1 dev каналов цикла 1 (геометрическое среднее зёрен и зерно 42) на кадре."""
    return {"H": d1_of(fr, fr["lh"]), "X": d1_of(fr, fr["lx"]), "L": d1_of(fr, fr["ll"]),
            "X42": d1_of(fr, fr["lx42"]), "L42": d1_of(fr, fr["ll42"])}


def h1_by_target() -> dict:
    """ln прогноза HAR-J FINAL h = 1 по дню цели (дата t⁺): прогноз дня d, выданный на закрытии d−1 (z1 ступени U1). Только dev (t⁺ ≤ 2021)."""
    d = pd.read_parquet(paths(1)["H"][0], columns=["ticker", "t_plus", "f"])
    d["t_plus"] = pd.to_datetime(d["t_plus"])
    d = d[d["t_plus"] <= "2021-12-31"]
    return {t: pd.Series(np.log(g["f"].to_numpy(float)), index=pd.DatetimeIndex(g["t_plus"])) for t, g in d.groupby("ticker")}


def seed_means(fr: pd.DataFrame, h: int) -> dict:
    """Среднее D1 по трём зёрнам (как в отчётах T2/T3, сверка с карточкой) и D1 каждого зерна."""
    p, out = paths(h), {}
    for name, col, ycol in (("X", "F", "y"), ("L", "f", "rv")):
        v = []
        for q in p[name]:
            d = _read(q, col, ycol).merge(fr[["date", "ticker"]], on=["date", "ticker"], how="inner")
            v.append(d_one(fr, np.log(d["f"].to_numpy(float))))
        out[name] = {"mean": float(np.mean(v)), "seeds": v}
    return out


def d_one(fr: pd.DataFrame, lf) -> float:
    return d1_of(fr, lf)


def to_scale_c(fr: pd.DataFrame, rvc: dict) -> pd.DataFrame:
    """Шкала С: цель — RV основной сессии (M10, ≥ 42 баров) дня t⁺; строки без неё исключены. rvc[ticker] — Series по дате."""
    y = np.full(len(fr), np.nan)
    for t, g in fr.groupby("ticker"):
        y[g.index] = rvc[t].reindex(pd.DatetimeIndex(g["tp"])).to_numpy(float)
    out = fr.assign(y=y)
    out = out[np.isfinite(out["y"]) & (out["y"] > 0)].reset_index(drop=True)
    return out


def scope_report(fr: pd.DataFrame) -> dict:
    return {"max_date": str(fr["date"].max().date()), "max_tp": str(fr["tp"].max().date()), "rows": len(fr)}
