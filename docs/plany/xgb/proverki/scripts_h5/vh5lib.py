"""Проверка H5 (независимая): общие функции. Свой код; от проекта читаются только данные (features_all, x0_order, сохранённые ряды) и,
для сверки своей реализации с проектной, чистые функции `kal.pit`, `common.m17`, `common.evalq`, `stat.core.dm_from_d` — они ничего не читают с диска.
Строки с датой прогноза после 31.12.2025 нигде не материализуются: панель режется по дате ≤ 31.12.2025; t⁺ пар, чья цель в 2026, = «далеко в будущем»
(для калибровки КЛ1 даты прогноза ≤ 2025 это эквивалентно: такие пары не закрыты ни на одну дату ≤ 2025)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
R = ROOT / "data/regen/gl3v"
OUTDIR = ROOT / "docs/plany/xgb/proverki"
SCRATCH = Path("/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/e4bfa5d9-529c-4705-a3f5-d82cc04223f3/scratchpad/vh5")
LAST = pd.Timestamp("2025-12-31")
FAR = pd.Timestamp("2100-01-01")
H = 5
SEEDS = (42, 43, 44)
TICKERS = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")
MIN_PAIRS = 60


def panel(extra=()) -> pd.DataFrame:
    """Панель (ticker, date): rv, jump, rv_d0, rv_w0, rv_m0, y5 (RV через 5 строк бумаги), tp (дата цели; FAR, если цели нет до 31.12.2025). Только строки даты ≤ 31.12.2025."""
    cols = ["date", "ticker", "rv", "jump"] + list(extra)
    d = pd.read_parquet(ROOT / "moex_volatility/data/features/features_all.parquet", columns=cols, filters=[("date", "<=", LAST)])
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["ticker"].isin(TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    g = d.groupby("ticker", sort=False)
    d["rv_d0"] = d["rv"]
    d["rv_w0"] = g["rv"].transform(lambda s: s.rolling(5).mean())
    d["rv_m0"] = g["rv"].transform(lambda s: s.rolling(22).mean())
    d["y5"] = g["rv"].shift(-H)
    d["tp"] = g["date"].shift(-H).fillna(FAR)
    return d


def read_series(paths) -> pd.DataFrame:
    """Склейка файлов ряда одного зерна -> (date, ticker, y, f); строки даты > 31.12.2025 отбрасываются."""
    out = []
    for p in paths:
        d = pd.read_parquet(p, filters=[("date", "<=", LAST)])
        out.append(d[["date", "ticker", "y", "F"]].rename(columns={"F": "f"}))
    d = pd.concat(out, ignore_index=True)
    d["date"] = pd.to_datetime(d["date"])
    d["f"] = d["f"].astype(float)
    return d


def with_tp(frame: pd.DataFrame, P: pd.DataFrame) -> pd.DataFrame:
    m = frame.merge(P[["date", "ticker", "tp", "y5"]], on=["date", "ticker"], how="left", validate="one_to_one")
    assert m["tp"].notna().all(), "нет строки панели"
    ok = m["y5"].notna()
    assert np.allclose(m.loc[ok, "y"], m.loc[ok, "y5"], rtol=1e-9, atol=0), "цель ряда ≠ RV панели"
    return m.drop(columns="y5")


def kl1_factor(frame: pd.DataFrame, lag_days: int = 0, use_date_not_tp: bool = False) -> np.ndarray:
    """КЛ1 (определение проекта): c(d) = exp(Var(ln(y/F))/2), Var — выборочная (ddof = 1) по парам кадра с t⁺ ≤ d, y > 0, F > 0; при числе таких пар < 60 — 1.
    Свой алгоритм: для каждой даты прямой np.var по отсортированным по t⁺ парам (проект считает через накопленные суммы). Параметры lag_days и use_date_not_tp — только для мутантов."""
    y, f = frame["y"].to_numpy(float), frame["f"].to_numpy(float)
    good = (y > 0) & (f > 0) & np.isfinite(y) & np.isfinite(f)
    key = (frame["date"] if use_date_not_tp else frame["tp"]).to_numpy("datetime64[ns]")[good]
    e = np.log(y[good] / f[good])
    o = np.argsort(key, kind="stable")
    key, e = key[o], e[o]
    dates = frame["date"].to_numpy("datetime64[ns]")
    ud, inv = np.unique(dates, return_inverse=True)
    cu = np.ones(len(ud))
    for i, d in enumerate(ud):
        n = int(np.searchsorted(key, d + np.timedelta64(lag_days, "D"), side="right"))
        if n >= MIN_PAIRS:
            cu[i] = math.exp(float(np.var(e[:n], ddof=1)) / 2.0)
    return cu[inv]


def calibrated(frame: pd.DataFrame, **kw) -> pd.DataFrame:
    out = frame.copy()
    out["f"] = out["f"].to_numpy(float) * kl1_factor(frame, **kw)
    return out


def qlike(y, f):
    r = np.asarray(y, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def loss_table(frames: list) -> pd.DataFrame:
    """Среднее потерь по зёрнам на общих строках кадров (y > 0): date, ticker, year, tp, y, loss. Ключи всех кадров обязаны совпадать."""
    base = None
    ls = []
    for fr in frames:
        d = fr[fr["y"] > 0].sort_values(["date", "ticker"]).reset_index(drop=True)
        if base is None:
            base = d[["date", "ticker", "tp", "y"]].copy()
        else:
            assert len(d) == len(base) and (d["date"].values == base["date"].values).all() and (d["ticker"].values == base["ticker"].values).all(), "ключи зёрен не совпали"
        ls.append(qlike(d["y"], d["f"]))
    base["year"] = base["date"].dt.year
    base["loss"] = np.mean(ls, axis=0)
    return base


def m17(L: pd.DataFrame, col: str = "loss") -> float:
    t = L.groupby("ticker")[col].mean()
    assert len(t) == 17
    return float(t.mean())


def d1(L: pd.DataFrame, col: str = "loss") -> float:
    return float(L.groupby("year")[col].mean().mean())


WINDOWS = {  # имя -> функция отбора строк таблицы потерь
    "dev": lambda L: L[(L["tp"] <= pd.Timestamp("2021-12-31")) & (L["year"] >= 2017)],
    "full": lambda L: L[L["year"].between(2017, 2025)],
    "strict": lambda L: L[(L["tp"] <= LAST) & L["year"].between(2017, 2025)],
    "y2019": lambda L: L[L["year"] == 2019],
    "y22_25": lambda L: L[L["year"].between(2022, 2025)],
}


def dm_one_sided(D: np.ndarray, h: int = H) -> dict:
    """DM проекта (толкование (45)), своя реализация: Ньюи–Уэст с ядром Бартлетта, лаг h−1+⌈4(T/100)^{2/9}⌉, HLN, p1 = P(t_{T−1} > DM_hln)."""
    D = np.asarray(D, float)
    T = len(D)
    lag = h - 1 + math.ceil(4 * (T / 100.0) ** (2.0 / 9.0))
    xc = D - D.mean()
    v = float(xc @ xc) / T
    for k in range(1, min(lag, T - 1) + 1):
        v += 2.0 * (1.0 - k / (lag + 1.0)) * float(xc[k:] @ xc[:-k]) / T
    dm = D.mean() / math.sqrt(v / T)
    hln = math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dmh = dm * hln
    p1 = float(sps.t.sf(dmh, T - 1))
    return {"T": T, "lag": lag, "dm_hln": dmh, "p1": p1, "p_rev": 1 - p1, "p_two": 2 * min(p1, 1 - p1)}


def d_series(La: pd.DataFrame, Lb: pd.DataFrame) -> pd.Series:
    """D_t = Σ_i (потеря_b − потеря_a)/(17 n_i) по дате; La, Lb — таблицы потерь на ОДНИХ строках (одно окно)."""
    assert len(La) == len(Lb) and (La["date"].values == Lb["date"].values).all() and (La["ticker"].values == Lb["ticker"].values).all()
    n = La.groupby("ticker")["loss"].transform("size").to_numpy(float)
    z = (Lb["loss"].to_numpy() - La["loss"].to_numpy()) / (17 * n)
    return pd.Series(z, index=La["date"].to_numpy()).groupby(level=0).sum().sort_index()


def common_rows(La: pd.DataFrame, Lb: pd.DataFrame) -> tuple:
    """Пересечение по ключам (date, ticker), обе таблицы в порядке ключей."""
    ka = pd.MultiIndex.from_frame(La[["date", "ticker"]])
    kb = pd.MultiIndex.from_frame(Lb[["date", "ticker"]])
    c = ka.intersection(kb)
    a = La[ka.isin(c)].sort_values(["date", "ticker"]).reset_index(drop=True)
    b = Lb[kb.isin(c)].sort_values(["date", "ticker"]).reset_index(drop=True)
    assert (a["date"].values == b["date"].values).all() and (a["ticker"].values == b["ticker"].values).all()
    return a, b


def version(paths_by_seed: list, P: pd.DataFrame, cal: bool = True) -> list:
    """Кадры версии по зёрнам: ряд (склейка файлов зерна) + t⁺ + (КЛ1 на собственном кадре зерна)."""
    out = []
    for ps in paths_by_seed:
        fr = with_tp(read_series(ps), P)
        out.append(calibrated(fr) if cal else fr)
    return out


def xl6_paths() -> list:
    return [[R / f"LEST/XG5/LEST.XG5.XL6_{st}_s{s}.parquet" for st in ("dev", "add")] for s in SEEDS]


def k2_paths() -> list:
    return [[R / f"T2/T2S5.K2_h5_{st}_s{s}.parquet" for st in ("dev", "add")] for s in SEEDS]


def i5_paths() -> list:
    return [[R / f"UPR8/UPR8.XG5.I5_{st}_s{s}.parquet" for st in ("dev", "add")] for s in SEEDS]


def d1_paths() -> list:
    return [[R / f"U/T2S2/D1_h5_s{s}.parquet"] for s in SEEDS]


def save_csv(df: pd.DataFrame, name: str) -> Path:
    p = OUTDIR / name
    df.to_csv(p, index=False)
    return p
