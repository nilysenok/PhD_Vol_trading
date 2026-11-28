"""Р4-T4C4: кадры пар шкалы О для h = 1, 5, 22 (цель — факт ряда H, шкала С не применяется, толкование (48)) и вспомогательные столбцы ступеней E4, E5.

Кадр — те же правила, что у `t4c3.frame` (dev: даты и t⁺ ≤ 2021-12-31; full: ≤ 2025-12-31, строки с t⁺ 2026 не читаются), каналы цикла 4: свои файлы (`chan.SPEC4`: h1, L h5) или ряды манифеста цикла 3.
Столбцы: `ls` — ln прогноза ряда H другого горизонта на ту же дату d (h1 ← h5, h5 ← h1, h22 ← h5; известно на закрытии d; нет строки — NaN);
`lr` — ln среднего факта y по последним `K_ANCH` закрытым парам бумаги: пары с t⁺ ≤ d (PIT, цель текущей пары t⁺ > d не входит); меньше `MIN_ANCH` закрытых пар — NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from models_v2.gl3v.t4c2 import chan as C2, fullframe as FF, hchan
from models_v2.gl3v.t4c3 import frame as FR
from models_v2.gl3v.t4c4 import chan as CH

K_ANCH, MIN_ANCH = 250, 120
OTHER = {1: 5, 5: 1, 22: 5}
DEV_END, END = FR.DEV_END, FR.END
TP_END = pd.Timestamp("2026-02-27")  # t+ ключей FIX (январь–февраль 2026, толкование (60)): дневная цель только для оценки; с 02.03.2026 ничего не читается


def tp_bound(cut: pd.Timestamp, tp_cut: pd.Timestamp | None) -> pd.Timestamp:
    """Граница t+: по умолчанию равна границе даты; выше `TP_END` или дата выше 2025-12-31 — отказ (запрет данных с 02.03.2026 и баров 2026)."""
    t = cut if tp_cut is None else tp_cut
    if t > TP_END or cut > END:
        raise C2.SpecMismatch(f"граница чтения вне разрешённой: дата <= {END.date()}, t+ <= {TP_END.date()} (получено {cut.date()}, {t.date()})")
    return t


def read_spec(h: int, role: str, cut: pd.Timestamp = END, tp_cut: pd.Timestamp | None = None) -> pd.DataFrame:
    """Ряд роли цикла 4 из `chan.SPEC4`: date, ticker, tp, [y — роль H], lf (среднее ln по зёрнам), lf0 (первое зерно); date ∈ [2017, cut], t⁺ ≤ cut."""
    tpc = tp_bound(cut, tp_cut)
    rel, col = CH.SPEC4[h, role]
    p = CH.ROOT / rel
    names = pq.ParquetFile(p).schema_arrow.names
    seeds = [col] if col else sorted(c for c in names if c.startswith("f_s"))
    tp = "tp" if "tp" in names else None
    cols = ["date", "ticker"] + ([tp] if tp else []) + (["rv"] if role == "H" else []) + seeds
    flt = [("date", "<=", cut), ("date", ">=", FR.FROM)] + ([(tp, "<=", tpc)] if tp else [])
    d = pd.read_parquet(p, columns=cols, filters=flt)
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values(["date", "ticker"]).reset_index(drop=True).rename(columns={"rv": "y"} if role == "H" else {})
    a = np.vstack([np.log(d[c].to_numpy(float)) for c in seeds]).T
    out = d[[c for c in ("date", "ticker", "tp", "y") if c in d]].assign(lf=a.mean(axis=1), lf0=a[:, 0])
    out.attrs["n_seeds"] = a.shape[1]
    return out


def read_manifest(h: int, role: str, cut: pd.Timestamp, tp_cut: pd.Timestamp) -> pd.DataFrame:
    """Ряд роли манифеста цикла 3 с двумя границами (дата ≤ cut, t+ ≤ tp_cut); при tp_cut = cut побитно равен `t4c3.frame.read_role` (тест)."""
    ln, base = [], None
    for p in FR.role_files(h, role):
        names = pq.ParquetFile(p).schema_arrow.names
        raw = h in hchan.SPEC and hchan.SPEC[h][role][0] == "raw"
        seeds = [hchan.SPEC[h][role][5][1]] if raw else sorted(c for c in names if c.startswith("f_s"))
        tp = "tp" if "tp" in names else ("t_plus" if "t_plus" in names else None)
        ycol = ("rv" if "rv" in names else "y") if (role == "H" and tp) else None
        cols = ["date", "ticker"] + ([tp] if tp else []) + ([ycol] if ycol else []) + seeds
        flt = [("date", "<=", cut), ("date", ">=", FR.FROM)] + ([(tp, "<=", tp_cut)] if tp else [])
        d = pd.read_parquet(p, columns=cols, filters=flt)
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values(["date", "ticker"]).reset_index(drop=True)
        d = d.rename(columns={tp: "tp", ycol: "y"} if tp else {})
        if base is None:
            base = d[[c for c in ("date", "ticker", "tp", "y") if c in d]]
        elif not (len(d) == len(base) and (d["date"].values == base["date"].values).all() and (d["ticker"].values == base["ticker"].values).all()):
            raise C2.SpecMismatch(f"{role}: ключи файлов зёрен не совпали")
        ln += [np.log(d[c].to_numpy(float)) for c in seeds]
    a = np.vstack(ln).T
    out = base.assign(lf=a.mean(axis=1), lf0=a[:, 0])
    out.attrs["n_seeds"] = a.shape[1]
    return out


def read_role4(h: int, role: str, cut: pd.Timestamp = END, tp_cut: pd.Timestamp | None = None) -> pd.DataFrame:
    """Ряд роли: свой файл (`SPEC4`) или ряд манифеста цикла 3; t+ ≤ tp_cut (по умолчанию cut; выше `TP_END` отказ)."""
    tpc = tp_bound(cut, tp_cut)
    return read_spec(h, role, cut, tpc) if (h, role) in CH.SPEC4 else read_manifest(h, role, cut, tpc)


def full_frame(h: int, cut: pd.Timestamp = END, tp_cut: pd.Timestamp | None = None) -> pd.DataFrame:
    """Кадр цикла 4 (формат `t4c3.frame.full_frame`): ключи ряда H, X и L по тем же ключам; y — факт ряда H, y > 0; дата ≤ cut, t+ ≤ tp_cut (по умолчанию cut)."""
    tpc = tp_bound(cut, tp_cut)
    rd = {r: read_role4(h, r, cut, tpc) for r in C2.ROLES}
    base = rd["H"]
    if "tp" not in base or "y" not in base or (base["tp"] > tpc).any() or (base["tp"] <= base["date"]).any():
        raise C2.SpecMismatch(f"h{h} ряд H: нет t+ или факта, t+ > границы или t+ <= даты")
    out = base[["date", "ticker", "tp", "y"]].copy()
    for role, a, b in FF.PAIRS:
        d = rd[role] if role == "H" else FR.restrict(rd[role], base, role)
        out[a], out[b] = d["lf"].to_numpy(float), d["lf0"].to_numpy(float)
    out = out[out["y"] > 0].reset_index(drop=True)
    out.attrs["n_seeds"] = {r: rd[r].attrs["n_seeds"] for r in C2.ROLES}
    return out


def scope_cuts(scope: str) -> tuple:
    """(граница даты, граница t+): dev — 2021-12-31 обе; full — ключи FIX (дата ≤ 2025-12-31, t+ ≤ `TP_END`, толкование (60)); full_tp — чувствительность, t+ ≤ 2025-12-31."""
    if scope not in ("dev", "full", "full_tp"):
        raise ValueError(f"scope {scope!r}: ожидается dev, full или full_tp")
    return (DEV_END, DEV_END) if scope == "dev" else (END, TP_END if scope == "full" else END)


def base_frame(h: int, scope: str) -> pd.DataFrame:
    """scope 'dev' (дата и t+ ≤ 2021-12-31), 'full' (ключи FIX) или 'full_tp' (t+ ≤ 2025-12-31)."""
    return full_frame(h, *scope_cuts(scope))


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


def other_channel(h: int, cut: pd.Timestamp, tp_cut: pd.Timestamp | None = None) -> pd.DataFrame:
    """ln прогноза ряда H другого горизонта: date, ticker, lf (дата ≤ cut, t+ другого горизонта ≤ tp_cut)."""
    return read_role4(OTHER[h], "H", cut, tp_cut)


def with_aux(fr: pd.DataFrame, h: int, cut: pd.Timestamp, tp_cut: pd.Timestamp | None = None) -> pd.DataFrame:
    d = other_channel(h, cut, tp_cut)[["date", "ticker", "lf"]].rename(columns={"lf": "ls"})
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


def target_ref(h: int, cut: pd.Timestamp, tp_cut: pd.Timestamp | None = None) -> pd.DataFrame:
    """Факт ряда H того же горизонта (читается из файла ряда с тем же фильтром по датам и t+)."""
    return read_role4(h, "H", cut, tp_cut)


def aux_of(fr: pd.DataFrame) -> dict:
    """Входы ступеней (шкала С — только состояния): lr, ls, xD (D1 на h1)."""
    return {"lr": fr["lr"].to_numpy(float), "ls": fr["ls"].to_numpy(float), "xD": fr["xD"].to_numpy(float)}
