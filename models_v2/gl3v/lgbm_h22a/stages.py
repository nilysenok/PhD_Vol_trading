"""Ступени H22-4 (S1 пол), H22-5 (S2 срез), H22-2 (S3 срез → пол) над F3, зёрнами, MON, S10 и контроли «соседняя бумага» и без якоря."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import layers as Ly
from models_v2.gl3v.lgbm_h22a.load import SEEDS, TICKERS

SHIFT = 1  # контроль: циклический сдвиг списка бумаг на 1 (сдвиг 0 — это сам якорь, а не контроль)


class Ctx:
    """Кадр dev, закрытые пары, номера дат и якоря (ln am — для среза, ag — для пола)."""

    def __init__(self, D: pd.DataFrame):
        self.D = D
        self.pr = Ly.Pairs(D["date"].to_numpy("datetime64[ns]"), D["tp"].to_numpy("datetime64[ns]"), D["rv"].to_numpy())
        self.dt = Ly.Dates(D["date"].to_numpy("datetime64[ns]"))
        self.la, self.g = np.log(D["am"].to_numpy()), D["ag"].to_numpy()


def neighbor(D: pd.DataFrame, col: str, shift: int = None) -> np.ndarray:
    """Значение столбца col у соседней бумаги (циклический сдвиг по списку TICKERS) на ту же дату; нет бумаги на дате — NaN."""
    shift = SHIFT if shift is None else shift
    W = D.pivot(index="date", columns="ticker", values=col).reindex(columns=list(TICKERS))
    j = (np.array([TICKERS.index(t) for t in D["ticker"]]) + shift) % len(TICKERS)
    return W.to_numpy()[W.index.get_indexer(D["date"]), j]


def market_g(C: Ctx) -> np.ndarray:
    """Общий рыночный якорь пола: exp(среднее ln ag по бумагам даты)."""
    lg = np.log(C.g)
    fin = np.isfinite(lg)
    cnt = np.bincount(C.dt.codes, weights=fin.astype(float), minlength=C.dt.k)
    s = np.bincount(C.dt.codes, weights=np.where(fin, lg, 0.0), minlength=C.dt.k)
    return np.where(cnt[C.dt.codes] > 0, np.exp((s / np.maximum(cnt, 1))[C.dt.codes]), np.nan)


def flat_la(C: Ctx, f: np.ndarray) -> np.ndarray:
    """Якорь без информации: одинаков у всех бумаг даты — срез сжимает отн. часть к нулю."""
    lf = np.log(f)
    return (np.bincount(C.dt.codes, weights=lf, minlength=C.dt.k) / np.bincount(C.dt.codes, minlength=C.dt.k))[C.dt.codes]


def controls_f3(C: Ctx, f: np.ndarray) -> dict:
    """Контроли над рядом f: пол и срез по якорю соседа, пол по рыночному якорю, сжатие без якоря (PIT и ×0,9, ×0,8), срез→пол по соседу."""
    D, nla, ng = C.D, np.log(neighbor(C.D, "am")), neighbor(C.D, "ag")
    flat = flat_la(C, f)
    sl, _ = Ly.slice_pit(C.pr, C.dt, f, nla)
    return {"c.S1.sosed": Ly.floor_pit(C.pr, f, ng)[0], "c.S1.rynok": Ly.floor_pit(C.pr, f, market_g(C))[0],
            "c.S2.sosed": sl, "c.S2.flat": Ly.slice_pit(C.pr, C.dt, f, flat)[0],
            "c.S2.x09": Ly.xs(f, flat, 0.1, C.dt), "c.S2.x08": Ly.xs(f, flat, 0.2, C.dt),
            "c.S3.sosed": Ly.floor_pit(C.pr, sl, ng)[0]}


def compute_all(C: Ctx) -> tuple:
    """Все ряды листа и параметры PIT: (series, params). Имена: «F3», «F3.S1», «N42.S3», «MON.c.S3.sosed» …"""
    D, S, P = C.D, {}, {}
    base = {"F3": "f3", "MON": "mon", "S10": "s10"} | {f"N{s}": f"n{s}" for s in SEEDS} | {f"M{s}": f"m{s}" for s in SEEDS}
    for name, col in base.items():
        f = D[col].to_numpy()
        S[name] = f
        r = Ly.three_stages(C.pr, C.dt, f, C.la, C.g)
        for k in ("S1", "S2", "S3"):
            S[f"{name}.{k}"] = r[k]
        P[name] = {k: r[k] for k in ("k1", "w2", "k3")}
    for name in ("F3", "MON", "S10"):
        S.update({f"{name}.{k}": v for k, v in controls_f3(C, D[base[name]].to_numpy()).items()})
    f = D["f3"].to_numpy()
    s2, _ = Ly.slice_pit(C.pr, C.dt, f, C.la, Ly.GW_DIAG)
    S["F3.S2.gd"], S["F3.S3.gd"] = s2, Ly.floor_pit(C.pr, s2, C.g)[0]
    return S, P
