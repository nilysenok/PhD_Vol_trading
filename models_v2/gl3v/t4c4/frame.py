"""Р4-T4C4: кадры пар шкалы О для h = 1, 5, 22 (цель — факт ряда H, шкала С не применяется, толкование (48)) и вспомогательные столбцы ступеней E4, E5.

Кадр — те же правила, что у `t4c3.frame` (dev: даты и t⁺ ≤ 2021-12-31; full: ≤ 2025-12-31, строки с t⁺ 2026 не читаются), каналы цикла 4: свои файлы (`chan.SPEC4`: h1, L h5) или ряды манифеста цикла 3.
Столбцы: `ls` — ln прогноза ряда H другого горизонта на ту же дату d (h1 ← h5, h5 ← h1, h22 ← h5; известно на закрытии d; нет строки — NaN);
`lr` — ln среднего факта y по последним `K_ANCH` закрытым парам бумаги: пары с t⁺ ≤ d (PIT, цель текущей пары t⁺ > d не входит); меньше `MIN_ANCH` закрытых пар — NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from models_v2.gl3v.t4c2 import chan as C2, fullframe as FF
from models_v2.gl3v.t4c3 import frame as FR
from models_v2.gl3v.t4c4 import chan as CH

K_ANCH, MIN_ANCH = 250, 120
OTHER = {1: 5, 5: 1, 22: 5}
DEV_END, END = FR.DEV_END, FR.END


def read_spec(h: int, role: str, cut: pd.Timestamp = END) -> pd.DataFrame:
    """Ряд роли цикла 4 из `chan.SPEC4`: date, ticker, tp, [y — роль H], lf (среднее ln по зёрнам), lf0 (первое зерно); date ∈ [2017, cut], t⁺ ≤ cut."""
    rel, col = CH.SPEC4[h, role]
    p = CH.ROOT / rel
    names = pq.ParquetFile(p).schema_arrow.names
    seeds = [col] if col else sorted(c for c in names if c.startswith("f_s"))
    tp = "tp" if "tp" in names else None
    cols = ["date", "ticker"] + ([tp] if tp else []) + (["rv"] if role == "H" else []) + seeds
    flt = [("date", "<=", cut), ("date", ">=", FR.FROM)] + ([(tp, "<=", cut)] if tp else [])
    d = pd.read_parquet(p, columns=cols, filters=flt)
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values(["date", "ticker"]).reset_index(drop=True).rename(columns={"rv": "y"} if role == "H" else {})
    a = np.vstack([np.log(d[c].to_numpy(float)) for c in seeds]).T
    out = d[[c for c in ("date", "ticker", "tp", "y") if c in d]].assign(lf=a.mean(axis=1), lf0=a[:, 0])
    out.attrs["n_seeds"] = a.shape[1]
    return out


def read_role4(h: int, role: str, cut: pd.Timestamp = END) -> pd.DataFrame:
    """Ряд роли: свой файл (`SPEC4`) или ряд манифеста цикла 3 (`t4c3.frame.read_role`; dev-окно full-файла по t⁺ ≤ cut побитно равно dev-файлу — тест)."""
    return read_spec(h, role, cut) if (h, role) in CH.SPEC4 else FR.read_role(h, role, cut)


def full_frame(h: int, cut: pd.Timestamp = END) -> pd.DataFrame:
    """Кадр цикла 4 (формат `t4c3.frame.full_frame`): ключи ряда H, X и L по тем же ключам; y — факт ряда H, y > 0; даты и t⁺ ≤ cut."""
    rd = {r: read_role4(h, r, cut) for r in C2.ROLES}
    base = rd["H"]
    if "tp" not in base or "y" not in base or (base["tp"] > cut).any() or (base["tp"] <= base["date"]).any():
        raise C2.SpecMismatch(f"h{h} ряд H: нет t⁺ или факта, t⁺ > границы или t⁺ ≤ даты")
    out = base[["date", "ticker", "tp", "y"]].copy()
    for role, a, b in FF.PAIRS:
        d = rd[role] if role == "H" else FR.restrict(rd[role], base, role)
        out[a], out[b] = d["lf"].to_numpy(float), d["lf0"].to_numpy(float)
    out = out[out["y"] > 0].reset_index(drop=True)
    out.attrs["n_seeds"] = {r: rd[r].attrs["n_seeds"] for r in C2.ROLES}
    return out


def base_frame(h: int, scope: str) -> pd.DataFrame:
    """scope 'dev' (даты и t⁺ ≤ 2021-12-31) или 'full' (≤ 2025-12-31)."""
    return full_frame(h, DEV_END if scope == "dev" else END)


def anchor(fr: pd.DataFrame, k: int = K_ANCH, kmin: int = MIN_ANCH) -> np.ndarray:
    """lr: ln среднего y последних k закрытых пар бумаги на дату d; закрыта пара с t⁺ ≤ d. Меньше kmin закрытых — NaN."""
    out = np.full(len(fr), np.nan)
    for _, g in fr.groupby("ticker"):
        g = g.sort_values("date")
        tp, d, y = g["tp"].to_numpy("datetime64[ns]"), g["date"].to_numpy("datetime64[ns]"), g["y"].to_numpy(float)
        if (np.diff(tp) < np.timedelta64(0)).any():
            raise C2.SpecMismatch("t⁺ бумаги не неубывает по дате: префикс закрытых пар не определён")
        n = np.searchsorted(tp, d, side="right")
        cs, lo = np.r_[0.0, np.cumsum(y)], np.maximum(n - k, 0)
        m = (cs[n] - cs[lo]) / np.maximum(n - lo, 1)
        out[g.index.to_numpy()] = np.where(n >= kmin, np.log(np.where(m > 0, m, np.nan)), np.nan)
    return out


def other_channel(h: int, cut: pd.Timestamp) -> pd.DataFrame:
    """ln прогноза ряда H другого горизонта: date, ticker, lf (даты ≤ cut, t⁺ другого горизонта ≤ cut)."""
    return read_role4(OTHER[h], "H", cut)


def with_aux(fr: pd.DataFrame, h: int, cut: pd.Timestamp) -> pd.DataFrame:
    d = other_channel(h, cut)[["date", "ticker", "lf"]].rename(columns={"lf": "ls"})
    if d.duplicated(["date", "ticker"]).any():
        raise C2.SpecMismatch("ряд другого горизонта: дубли ключей")
    out = fr.merge(d, on=["date", "ticker"], how="left")
    if len(out) != len(fr) or not np.array_equal(out["y"].to_numpy(), fr["y"].to_numpy()):
        raise RuntimeError("кадр: слияние `ls` изменило строки или цель")
    out["lr"] = anchor(out)
    out.attrs = dict(fr.attrs)
    return out


def check_target(fr: pd.DataFrame, ref: pd.DataFrame) -> int:
    """Цель кадра — факт ряда H (шкала О): на общих ключах `y` кадра побитно равен `y` ряда; иначе (например, RV основной сессии, шкала С) — отказ. -> число общих ключей."""
    k = fr[["date", "ticker", "y"]].merge(ref[["date", "ticker", "y"]], on=["date", "ticker"], suffixes=("", "_ref"))
    if len(k) < 0.9 * len(fr) or not np.array_equal(k["y"].to_numpy(), k["y_ref"].to_numpy()):
        raise C2.SpecMismatch("цель кадра не равна факту ряда H: шкала не О (толкование (48))")
    return int(len(k))


def target_ref(h: int, cut: pd.Timestamp) -> pd.DataFrame:
    """Факт ряда H того же горизонта (читается из файла ряда с тем же фильтром по датам и t⁺)."""
    return read_role4(h, "H", cut)


def aux_of(fr: pd.DataFrame) -> dict:
    """Входы ступеней (шкала С — только состояния): lr, ls, xD (D1 на h1)."""
    return {"lr": fr["lr"].to_numpy(float), "ls": fr["ls"].to_numpy(float), "xD": fr["xD"].to_numpy(float)}
