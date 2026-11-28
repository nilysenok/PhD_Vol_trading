"""Р5-C7D, K7-6: блоки новой информации C7 h = 5 (карточка `C7_CARD_h5.md` разд. 3) — строго PIT: признак дня d — данные ≤ закрытия d. Без QLIKE.

Блоки (сырые; стандартизация — `FE.standardize` по T_i бумаги, ddof = 1, обрезка ±4, NaN → 0, Д4 объявлено в карточке):
- CMP5 — x_c = ln(c_d/c̄_d), x_p = ln(p_d/p̄_d), x_s = logit ŝ_c,d; c, p — разложение сессии (`cp_decomp`), c̄, p̄, ŝ_c — окно 22 строк d − 21…d, все 22 дня полные, иначе NaN;
- AGG5 — среднее `xD`, `z2`, `z3`, `xWs` склада M10 по 5 сессиям d − 4…d (NaN пропускаются; значений меньше 3 или сессий меньше 5 — NaN);
- LEV — min(ln(P_d/P_{d−5}), 0), P — закрытие основной сессии (`c1_m10.load_main`), d − 5 — пятая сессия бумаги назад;
- r^w — PIT-перцентиль RV^w_d = средняя RV^О за d − 4…d среди тех же средних бумаги, кончающихся < d (`FE.pit_pct`, ≥ 250, иначе 0,5); в LIN r̃ = r − 0,5.
Контроли: сдвиг на 252 сессии бумаги без переноса и перестановка блоками по 22 внутри бумаги — `feat_h1.shift_block`, `perm_block` (не `np.roll`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t4 import c1_m10 as M
from models_v2.gl3v.t4c7 import cp_decomp as CD, cp_load as L, feat_h1 as FE

COLS5 = ("xc", "xp", "xs", "er", "z2", "z3", "ws", "lev", "rt")  # CMP5 (3), AGG5 (4), LEV, r̃^w; последний столбец только NaN → 0
AGG5 = {"er": "xD", "z2": "z2", "z3": "z3", "ws": "xWs"}
WIN, MIN_N, LEV_K = 5, 3, 5
BLOCKS5 = {"CMP5": ("xc", "xp", "xs"), "AGG5": ("er", "z2", "z3", "ws"), "LEV": ("lev",), "r": ("rt",)}


def roll_mean(d: pd.DataFrame, col: str, win: int, min_n: int) -> pd.Series:
    """Среднее `col` по `win` строкам бумаги, кончающимся текущей (по возрастанию даты); NaN пропускаются; значений < `min_n` или строк < `win` — NaN. Индекс как у d."""
    d = d.sort_values(["ticker", "date"])
    r = d.groupby("ticker", sort=False)[col].rolling(win, min_periods=min_n).mean().reset_index(level=0, drop=True)
    return r.where(d.groupby("ticker", sort=False).cumcount() >= win - 1).reindex(d.index)


def agg_block(store: pd.DataFrame, cols: dict, win: int, min_n: int) -> pd.DataFrame:
    """Скользящие средние столбцов склада (имя блока -> столбец склада) на (ticker, date)."""
    s = store.sort_values(["ticker", "date"]).reset_index(drop=True)
    return pd.DataFrame({"ticker": s["ticker"], "date": s["date"], **{k: roll_mean(s, v, win, min_n) for k, v in cols.items()}})


def cmp_block(cp: pd.DataFrame) -> pd.DataFrame:
    """x_c, x_p, x_s по таблице разложения с долями (`cp_decomp.shares`): день и окно полные (ok), c, p, c̄, p̄ > 0, иначе NaN; s_c уже в [0,01; 0,99]."""
    good = cp["ok"].astype(bool) & (cp["c"] > 0) & (cp["p"] > 0) & (cp["c_bar"] > 0) & (cp["p_bar"] > 0)
    with np.errstate(all="ignore"):
        xc, xp = np.log(cp["c"] / cp["c_bar"]).where(good), np.log(cp["p"] / cp["p_bar"]).where(good)
        xs = np.log(cp["s_c"] / (1.0 - cp["s_c"]))
    return pd.DataFrame({"ticker": cp["ticker"].to_numpy(), "date": cp["date"].to_numpy(), "xc": xc.to_numpy(), "xp": xp.to_numpy(), "xs": xs.to_numpy()})


def load_parts(scope: str = "dev") -> pd.DataFrame:
    """Таблица разложения с долями: файл `C7_cp_parts_<scope>.parquet` (лист K7-5b), если есть, иначе пересчёт; даты ≤ границы окна."""
    f = L.OUT.with_name(f"C7_cp_parts_{scope}.parquet")
    cp = pd.read_parquet(f) if f.exists() else CD.shares(CD.decompose(L.load(scope)))
    cp["date"] = pd.to_datetime(cp["date"])
    if cp["date"].max() > L.END[scope]:
        raise data.ScopeError("разложение c/p/u: даты за границей окна")
    return cp


def closes(end: pd.Timestamp) -> pd.DataFrame:
    """Закрытие основной сессии бумаги: ticker, date, px; сессия — рабочий день с ≥ 42 барами (как `cp_load.ticker_days`); бары ≤ end."""
    out = []
    for t in data.TICKERS:
        main, _ = M.load_main(t)
        main = main[main["begin"] <= end + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)]
        g = main.groupby(main["begin"].dt.normalize())
        n, px = g.size(), g["close"].last()
        keep = (n >= M.MIN_BARS) & (n.index.dayofweek < 5)
        out.append(pd.DataFrame({"ticker": t, "date": n.index[keep], "px": px[keep].to_numpy(float)}))
    return pd.concat(out, ignore_index=True)


def leverage(px: pd.DataFrame, k: int = LEV_K) -> pd.DataFrame:
    """LEV: min(ln(P_d/P_{d−k}), 0) по k-й сессии бумаги назад (в строках `px`), первые k сессий — NaN."""
    p = px.sort_values(["ticker", "date"]).reset_index(drop=True)
    ret = np.log(p["px"] / p.groupby("ticker", sort=False)["px"].shift(k))
    return pd.DataFrame({"ticker": p["ticker"], "date": p["date"], "lev": np.minimum(ret, 0.0)})


def rw_pct(rv: pd.DataFrame) -> pd.DataFrame:
    """r̃^w = r − 0,5: перцентиль RV^w_d (среднее RV^О за 5 строк d − 4…d) среди средних бумаги, кончающихся < d; при < 250 прошлых или NaN — r = 0,5."""
    s = rv.sort_values(["ticker", "date"]).reset_index(drop=True)
    s["w"] = roll_mean(s, "rv", WIN, WIN)
    parts = [pd.DataFrame({"ticker": t, "date": g["date"].to_numpy(), "rt": FE.pit_pct(g["w"].to_numpy(float)) - 0.5}) for t, g in s.groupby("ticker", sort=False)]
    return pd.concat(parts, ignore_index=True)


def blocks5(fr: pd.DataFrame, store: pd.DataFrame, rv: pd.DataFrame, cp: pd.DataFrame, px: pd.DataFrame) -> pd.DataFrame:
    """Сырые блоки на строках кадра `fr` (столбцы ticker, date, COLS5); индекс как у `fr`."""
    out = fr[["ticker", "date"]]
    for t in (cmp_block(cp), agg_block(store, AGG5, WIN, MIN_N), leverage(px), rw_pct(rv)):
        out = out.merge(t, on=["ticker", "date"], how="left", validate="one_to_one")
    out["rt"] = out["rt"].fillna(0.0)
    out.index = fr.index
    return out[["ticker", "date", *COLS5]]


def design5(B: pd.DataFrame, mask_T: np.ndarray) -> np.ndarray:
    """Матрица LIN (n, 9): x̃ по T_i бумаги (μ, s по mask_T, ddof = 1, ±4), последний столбец r̃ — только NaN → 0."""
    return FE.standardize(B[list(COLS5)].to_numpy(float), B["ticker"].to_numpy(), mask_T)


def shift252(X: np.ndarray, tk: np.ndarray) -> np.ndarray:
    """Контроль LINk/GBMp: сдвиг на 252 сессии бумаги без переноса (первые 252 — NaN)."""
    return FE.shift_block(X, tk, 252)


def perm22(X: np.ndarray, tk: np.ndarray, seed: int) -> np.ndarray:
    """Контроль к2: блоки по 22 сессии внутри бумаги переставлены (все столбцы вместе)."""
    return FE.perm_block(X, tk, seed, 22)
