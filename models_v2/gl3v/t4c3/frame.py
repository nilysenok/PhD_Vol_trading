"""Р4-T4C3: кадры пар гибрида на шкале О (RV панели, одно определение с моделями и М17, толкование (48)) для h = 1, 5, 22 и состояния M10.

Цель кадра — столбец факта рядов каналов (`rv`/`y`), шкала С (`c1_data.to_scale_c`) не применяется: M10 даёт только признаки и состояния (xD, xDr, режим r).
Full: ряды full каналов манифеста, строки с датой И t⁺ в 2017…2025-12-31 (фильтр при чтении; строки с t⁺ 2026 не читаются — решение владельца Ж-314 п. 5).
Dev h5 — dev-файлы КЛ (`chan.frame`), dev h22 — окно full-файлов по t⁺ ≤ 2021-12-31 (`full_frame(22, DEV_END)`; сверка с dev-единицей цикла 2 — в тесте).
Режим r = ln(RV_5/RV_22) бумаги на дату d: скользящие средние `rvc` (RV основной сессии, M10) по 5 и 22 сессиям, включая сессию d (PIT: всё известно на закрытии d).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from models_v2.gl3v.t4 import c1_m10 as M
from models_v2.gl3v.t4c2 import chan, fullframe as FF, hchan

END, DEV_END, FROM = M.END, chan.DEV_END, pd.Timestamp("2017-01-01")
ROLES, PAIRS = chan.ROLES, FF.PAIRS
HS = (1, 5, 22)


def role_files(h: int, role: str) -> list:
    """Файлы full роли: h1, h22 — по `hchan.SPEC`; h5 — full-двойники КЛ-файлов манифеста `CHANNELS_h5.json`."""
    if h in hchan.SPEC:
        return [hchan.ROOT / p for p in hchan.files_of(h, role)["full"]]
    return [Path(str(chan.load_manifest(h)[role].path).replace(".dev.", ".full."))]


def read_role(h: int, role: str, cut: pd.Timestamp = END) -> pd.DataFrame:
    """date, ticker, [tp], [y — только роль H], lf (среднее ln по зёрнам), lf0 (первое зерно); date ∈ [2017, cut], t⁺ ≤ cut там, где столбец t⁺ есть."""
    ln, base = [], None
    for p in role_files(h, role):
        names = pq.ParquetFile(p).schema_arrow.names
        raw = h in hchan.SPEC and hchan.SPEC[h][role][0] == "raw"
        seeds = [hchan.SPEC[h][role][5][1]] if raw else sorted(c for c in names if c.startswith("f_s"))
        tp = "tp" if "tp" in names else ("t_plus" if "t_plus" in names else None)
        ycol = ("rv" if "rv" in names else "y") if (role == "H" and tp) else None
        cols = ["date", "ticker"] + ([tp] if tp else []) + ([ycol] if ycol else []) + seeds
        flt = [("date", "<=", cut), ("date", ">=", FROM)] + ([(tp, "<=", cut)] if tp else [])
        d = pd.read_parquet(p, columns=cols, filters=flt)
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values(["date", "ticker"]).reset_index(drop=True)
        d = d.rename(columns={tp: "tp", ycol: "y"} if tp else {})
        if base is None:
            base = d[[c for c in ("date", "ticker", "tp", "y") if c in d]]
        elif not (len(d) == len(base) and (d["date"].values == base["date"].values).all() and (d["ticker"].values == base["ticker"].values).all()):
            raise chan.SpecMismatch(f"{role}: ключи файлов зёрен не совпали")
        ln += [np.log(d[c].to_numpy(float)) for c in seeds]
    a = np.vstack(ln).T
    out = base.assign(lf=a.mean(axis=1), lf0=a[:, 0])
    out.attrs["n_seeds"] = a.shape[1]
    return out


def restrict(d: pd.DataFrame, base: pd.DataFrame, role: str) -> pd.DataFrame:
    """Строки ряда роли по ключам H. Лишние ключи допустимы только позже последней даты H у бумаги (строки с t⁺ после границы: у X, L без столбца t⁺); нехватка или сдвиг — отказ."""
    key = pd.MultiIndex.from_frame(base[["date", "ticker"]])
    keep = pd.MultiIndex.from_frame(d[["date", "ticker"]]).isin(key)
    extra = d[~keep]
    if (extra["date"] <= extra["ticker"].map(base.groupby("ticker")["date"].max())).any():
        raise chan.SpecMismatch(f"{role}: лишние ключи не только позже последней даты ряда H")
    d = d[keep].reset_index(drop=True)
    if len(d) != len(base) or not (d["date"].values == base["date"].values).all() or not (d["ticker"].values == base["ticker"].values).all():
        raise chan.SpecMismatch(f"{role}: ключи не совпали с рядом H")
    return d


def full_frame(h: int, cut: pd.Timestamp = END) -> pd.DataFrame:
    """Кадр пар шкалы О: ключи ряда H (t⁺ ≤ cut), каналы X, L — по тем же ключам (лишнее — только последняя строка бумаги); y — факт ряда H, y > 0."""
    rd = {r: read_role(h, r, cut) for r in ROLES}
    base = rd["H"]
    if "tp" not in base or "y" not in base or (base["tp"] > cut).any() or (base["tp"] <= base["date"]).any():
        raise chan.SpecMismatch("ряд H: нет t⁺ или факта, t⁺ > границы или t⁺ ≤ даты")
    out = base[["date", "ticker", "tp", "y"]].copy()
    for role, a, b in PAIRS:
        d = rd[role] if role == "H" else restrict(rd[role], base, role)
        out[a], out[b] = d["lf"].to_numpy(float), d["lf0"].to_numpy(float)
    out = out[out["y"] > 0].reset_index(drop=True)
    out.attrs["n_seeds"] = {r: rd[r].attrs["n_seeds"] for r in ROLES}
    return out


def dev_frame(h: int) -> pd.DataFrame:
    """Кадр dev (даты и t⁺ ≤ 2021-12-31, шкала О): h5 — dev-файлы КЛ; h1, h22 — окно full-файлов."""
    return chan.frame(chan.load_manifest(5)) if h == 5 else full_frame(h, DEV_END)


def regime(fr: pd.DataFrame, m10: pd.DataFrame) -> np.ndarray:
    """r = ln(RV_5/RV_22) на дату d строки (NaN, если у бумаги нет 22 прошлых сессий склада или даты d нет в складе). Только даты ≤ d."""
    out = np.full(len(fr), np.nan)
    for t, g in fr.groupby("ticker"):
        s = m10[m10["ticker"] == t].set_index("date")["rvc"].sort_index()
        s = s[s > 0]
        r = np.log(s.rolling(5).mean() / s.rolling(22).mean())
        out[g.index] = r.reindex(pd.DatetimeIndex(g["date"])).to_numpy(float)
    return out


def with_state(fr: pd.DataFrame, m10: pd.DataFrame) -> pd.DataFrame:
    """Кадр + xD, xDr (состояния ступени D1) + r (режим); y и ключи не меняются (шкала О)."""
    out = fr.merge(m10[["date", "ticker", "xD", "xDr"]], on=["date", "ticker"], how="left")
    if len(out) != len(fr) or not np.array_equal(out["y"].to_numpy(), fr["y"].to_numpy()):
        raise RuntimeError("кадр шкалы О: слияние изменило строки или цель")
    out["r"] = regime(out, m10)
    out.attrs = dict(fr.attrs)
    return out


def hist_of(m10: pd.DataFrame) -> dict:
    """{бумага: ряд rvc по датам} — вход контроля к1 (расширяющееся среднее ln RV, даты ≤ d)."""
    return {t: g.set_index("date")["rvc"] for t, g in m10.groupby("ticker")}


def channels(fr: pd.DataFrame) -> dict:
    """Каналы двух треков (ln прогнозов шкалы О, без пересчёта уровня): geo — среднее зёрен, s42 — зерно 42."""
    return {"geo": {"H": fr["lh"].to_numpy(float), "X": fr["lx"].to_numpy(float), "L": fr["ll"].to_numpy(float)},
            "s42": {"H": fr["lh"].to_numpy(float), "X": fr["lx42"].to_numpy(float), "L": fr["ll42"].to_numpy(float)}}
