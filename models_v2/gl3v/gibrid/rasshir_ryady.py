"""Z04: дополнительные ряды прогнозов — готовые файлы соседних копий (только чтение, без переобучения) и числа источников для сверки М17.

`ryad(имя, период, h)` → таблица `ticker, date, f` или None (ряда нет). Периоды: full, T2019, Y2026. sha256 каждого прочитанного файла — в `SHA`.
Охрана данных: даты прогноза и цели позже 27.02.2026 — отказ. Форма `f_st`: exp(ŷ + s²_в/2), s²_в — дисперсия (ddof = 1) вневыборочных остатков валидации якорей 2017…Y
из `ostatki/T28st_0` (формула T2v шага st6 XGBoost; параметров не подбирается, файлы готовые).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import chtenie as C, puti

UP = puti.UP
HJ = UP / "PhD_Vol_trading_gl3v_harj"
GL = UP / "PhD_Vol_trading_gl3v/data/regen/gl3v"
XB = UP / "PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK"
LG = UP / "PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady"
RY = HJ / "docs/plany/harj/ITOG2/ryady"
OK = HJ / "data/regen/gl3v/HARJ/OKNO2"
EPS = 1e-10  # нижняя обрезка f, как `consts.EPS` пакета XGBoost
SHA: dict = {}  # путь → sha256 прочитанных файлов


@lru_cache(maxsize=None)
def chitat(path) -> pd.DataFrame:
    """parquet с записью sha256 и охраной дат (прогноз и цель не позже 27.02.2026)."""
    SHA[str(path)] = puti.sha256(path)
    d = pd.read_parquet(path)
    for c in ("date", "tp"):
        if c in d and d[c].max() > C.GRANICA:
            raise ValueError(f"{path.name}: {c} позже {C.GRANICA.date()} — охрана данных")
    return d


def _fcol(path, col: str) -> pd.DataFrame:
    d = chitat(path)
    return d[["ticker", "date", col]].rename(columns={col: "f"}).dropna(subset=["f"])


def s2v(h: int, god: int, t: str, stage: str = "T28st_0") -> float:
    """s²_в бумаги `t` для якоря `god`: дисперсия (ddof = 1) остатков y − ŷ (rv > 0) якорей 2017…god."""
    x = []
    for y in range(2017, god + 1):
        r = chitat(XB / f"ostatki/{stage}/{t}_h{h}_{y}.parquet")
        x.append((r["y"] - r["yhat"]).to_numpy(float)[(r["rv"] > 0).to_numpy()])
    return float(np.var(np.concatenate(x), ddof=1))


def opora_st(h: int, forma: bool = True) -> pd.DataFrame:
    """Опора `st` (без деревьев): forma=True — T2v по якорю (2017–2025), иначе exp(ŷ) (годится и для 2015–2016)."""
    d = chitat(XB / f"opora_k14/opora_st_h{h}.parquet")
    d = d[d["pravilo"] == "st"][["ticker", "date", "opora", "yakor"]].copy()
    if forma:
        d = d[d["yakor"].between(2017, 2025)]
        s2 = {(t, y): s2v(h, y, t) for t in d["ticker"].unique() for y in range(2017, 2026)}
        add = np.array([s2[(t, y)] for t, y in zip(d["ticker"], d["yakor"])]) / 2
        d["f"] = np.clip(np.exp(d["opora"].to_numpy(float) + add), EPS, None)
    else:
        d["f"] = np.exp(d["opora"].to_numpy(float))
    return d[["ticker", "date", "f"]]


def _paths(name: str, period: str, h: int):
    """Путь и столбец прогноза или None."""
    if name == "f_harj_ras":
        k = {"full": f"O2.RAS.h{h}.full", "T2019": f"O2.RAS.T2019_h{h}", "Y2026": f"O2.RAS.h{h}.y2026"}[period]
        return OK / f"{k}.parquet", "f"
    if name == "f_harj_k11":
        k = {"full": f"ryady/HARJ_K11.Jl15_h{h}", "T2019": f"ryady/HARJ_K11.Jl15_T2019_h{h}", "Y2026": f"ryady_2026/HARJ_K11.Jl15_Y2026_h{h}"}[period]
        return RY.parent / f"{k}.parquet", "f"
    if name == "f_harj_toch":
        if period == "T2019":
            return (GL / f"T2019/T2019.HARJ.exact_h{h}.parquet", "f_s0") if h in (1, 5) else None
        if h == 1:
            return GL / "KAL/KAL.HARJ.KL1.full.h1.parquet", "f_s0"
        if h == 5 and period == "full":
            return GL / "T1/T1c10.E1.KL1.full.h5.parquet", "f"
        return (GL / "UPR8/UPR8.HJ22.N1_full.parquet", "f") if h == 22 and period == "full" else None
    if name in ("f_gru", "f_lstm"):
        m = name[2:].upper()
        return (GL / f"T2019/T2019.{m}_h{h}.parquet", "f_s0") if period == "T2019" else (GL / f"KAL/KAL.{m}.KL1.full.h{h}.parquet", "f_s0")
    if name == "f_harc":
        if h == 5:
            return (GL / "T2019/T2019.HARC.both_h5.parquet", "f_s0") if period == "T2019" else (GL / "KAL/KAL.HARC.KL1.full.h5.parquet", "f_s0")
        return (GL / "T1/T1c9.HARC22.full.h22.parquet", "f") if h == 22 and period == "full" else None
    if name == "f_lgbm_bs" and h == 22:
        k = {"full": "LGBM_NH_full_h22", "T2019": "LGBM_NH_T2019_h22", "Y2026": "ryady_2026/LGBM_NH_Y2026_h22"}[period]
        return LG / f"{k}.parquet", "f"
    if name == "f_xgb_opora_exp":
        return (XB / f"period2/opora_lxc62g_h{h}.parquet", "f") if period == "Y2026" else (XB / f"opora_k14/opora_lxc62g_h{h}.parquet", "f")
    return None


NAMES = ("f_xgb_opora_exp", "f_st", "f_st_exp", "f_harj_ras", "f_harj_toch", "f_harj_k11", "f_lgbm_bs", "f_gru", "f_lstm", "f_harc")


def ryad(name: str, period: str, h: int):
    if name == "f_st":
        return opora_st(h) if period != "Y2026" else None  # ячеек остатков якоря 2026 для опоры нет
    if name == "f_st_exp":
        return opora_st(h, False) if period != "Y2026" else None  # period2 содержит опору только lxc62g
    p = _paths(name, period, h)
    if p is None:
        return None
    if name == "f_harc" and h == 22:  # готового ряда с КЛ1 нет: множитель по закрытым парам (t⁺ ≤ d) — `kal.pit.factor`, не обучение компоненты
        from ..kal import pit
        raw = chitat(p[0])[["date", "ticker", "rv", "f", "tp"]]
        return raw.assign(f=raw["f"].to_numpy(float) * pit.factor(raw, "KL1"))[["ticker", "date", "f"]]
    d = _fcol(*p)
    if name == "f_xgb_opora_exp":
        d = d[d["date"] >= "2015-01-01"] if period != "Y2026" else d[d["date"] >= "2026-01-01"]
    return d


# числа источников: (full, знаков, T2019, знаков); None — числа нет. Откуда — в RASSHIR.md (словарь).
EXP = {
    "f_xgb_opora": {1: (0.376777, 6, 0.279621, 6), 5: (0.656525, 6, 0.386649, 6), 22: (0.776789, 6, 0.444231, 6)},
    "f_st": {1: (0.3706, 4, 0.2846, 4), 5: (0.6380, 4, 0.3944, 4), 22: (0.7513, 4, 0.4487, 4)},
    "f_harj_ras": {1: (0.4409, 4, 0.298536, 6), 5: (0.6918, 4, 0.407206, 6), 22: (0.8363, 4, 0.462513, 6)},
    "f_harj_toch": {1: (0.3737, 4, None, 0), 5: (0.6334, 4, None, 0), 22: (0.8953, 4, None, 0)},
    "f_harj_k11": {1: (0.488425, 6, None, 0), 5: (0.725221, 6, None, 0), 22: (0.882000, 6, None, 0)},
    "f_lgbm_bs": {22: (0.848841, 6, 0.415257, 6)},
    "f_gru": {1: (0.4251, 4, None, 0), 5: (0.6992, 4, None, 0), 22: (0.7737, 4, None, 0)},
    "f_lstm": {1: (0.4375, 4, None, 0), 5: (0.7180, 4, None, 0), 22: (0.8148, 4, None, 0)},
    "f_harc": {5: (0.6106, 4, None, 0), 22: (0.7231, 4, None, 0)},
    "f_lgbm_zerna": {5: (0.625507, 6, None, 0)},
}


def sovpalo(got: float, ozhid: float, nd: int) -> bool:
    return round(got, nd) == round(ozhid, nd)
