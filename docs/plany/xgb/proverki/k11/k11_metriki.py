"""К11-П: свои метрики версии из файлов ячеек и панели (без кода пакета).

Строки ячеек: ticker, date, tdate, rv, y, yhat (ln прогноза RV), s2_tr, s2_val. У якоря 2025 строки конца декабря 2025 лежат с пустыми rv, tdate: их цель берётся из панели (rv дня t+h по строкам бумаги, не позже 03.02.2026).
Формы: exp = exp(yhat); T2a = exp(yhat + s2_tr/2); T2v = exp(yhat + s2_v/2), s2_v(бумага, Y) - дисперсия (ddof 1) вневыборочных остатков y - yhat валидационных лет якорей 2017..Y этой бумаги (ostatki/<ступень>/).
Потеря QLIKE = r - ln r - 1, r = rv/f; бумага: среднее потерь; М17: среднее по 17 бумагам. Чтение А: год даты прогноза 2017-2025, rv > 0, цель известна; Б: то же с датой цели не позже 31.12.2025;
тест 2019: чтение А, год 2019; dev: Б с датой цели не позже 31.12.2021, годы 2017-2021."""
from __future__ import annotations

import numpy as np
import pandas as pd

import k11_opora_svoya as S

CELLS = "data/regen/gl3v/XGBTIK/cells"
OST = "data/regen/gl3v/XGBTIK/ostatki"
TICKERS = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")
EPS = 1e-10
K14 = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h{h}.parquet"
_PANEL = {}


def panel():
    if "p" not in _PANEL:
        _PANEL["p"] = S.load_panel()
    return _PANEL["p"]


def read_cells(stage: str, h: int, years=range(2017, 2026)) -> pd.DataFrame:
    parts = [pd.read_parquet(f"{CELLS}/{stage}/{t}_h{h}_{y}.parquet") for y in years for t in TICKERS]
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def fill_targets(df: pd.DataFrame, h: int) -> pd.DataFrame:
    """Строки с пустой целью: rv и tdate из панели (rv цели по строкам бумаги)."""
    p = panel()[["ticker", "date", f"y{h}", f"tp{h}"]].rename(columns={f"y{h}": "rv_p", f"tp{h}": "tdate_p"})
    d = df.merge(p, on=["ticker", "date"], how="left")
    miss = d["rv"].isna()
    d.loc[miss, "rv"] = d.loc[miss, "rv_p"]
    d.loc[miss, "tdate"] = d.loc[miss, "tdate_p"]
    d["filled"] = miss.to_numpy()
    # строки с известной целью в ячейке обязаны совпасть с панелью
    ok = ~miss & d["rv_p"].notna()
    assert np.allclose(d.loc[ok, "rv"], d.loc[ok, "rv_p"], rtol=1e-12, atol=0), "rv ячейки и панели расходятся"
    return d.drop(columns=["rv_p", "tdate_p"])


def s2v_map(stage: str, h: int) -> dict:
    """{(бумага, Y): s2_v}: ddof 1 по остаткам валидации якорей 2017..Y бумаги, строки rv > 0; плюс проверка: цель остатков якоря a раньше 01.01.a."""
    out, last = {}, {}
    for t in TICKERS:
        res = {}
        for a in range(2017, 2026):
            r = pd.read_parquet(f"{OST}/{stage}/{t}_h{h}_{a}.parquet")
            assert (pd.to_datetime(r["tdate"]) < pd.Timestamp(a, 1, 1)).all(), f"остатки {t} {a}: цель не закрыта до 01.01.{a}"
            r = r[r["rv"] > 0]
            res[a] = (r["y"] - r["yhat"]).to_numpy(float)
        for Y in range(2017, 2026):
            x = np.concatenate([res[a] for a in range(2017, Y + 1)])
            out[(t, Y)] = float(np.var(x, ddof=1))
    return out


def forms(df: pd.DataFrame, stage: str, h: int, which=("exp", "T2a", "T2v")) -> dict:
    out = {}
    if "T2v" in which:
        s2 = s2v_map(stage, h)
        s2v = np.array([s2[(t, d.year)] for t, d in zip(df["ticker"], df["date"])])
    for w in which:
        add = {"exp": 0.0, "T2a": df["s2_tr"] / 2, "T2v": (s2v / 2 if "T2v" in which else 0)}[w]
        out[w] = np.clip(np.exp(df["yhat"].to_numpy(float) + np.asarray(add)), EPS, None)
    return out


def m17(df: pd.DataFrame, f: np.ndarray, years, tmax=None) -> float:
    """М17 по строкам df (rv, tdate, date) и прогнозу f: чтение по tmax (None - А)."""
    ok = df["rv"].notna() & df["tdate"].notna() & (df["rv"] > 0)
    if tmax is not None:
        ok &= df["tdate"] <= pd.Timestamp(tmax)
    ok &= df["date"].dt.year.isin(list(years))
    d = df[ok.to_numpy()]
    r = d["rv"].to_numpy(float) / f[ok.to_numpy()]
    loss = r - np.log(r) - 1.0
    T = pd.Series(loss).groupby(d["ticker"].to_numpy()).mean()
    assert len(T) == 17 and np.isfinite(T).all()
    return float(T.mean())


def four(df: pd.DataFrame, f: np.ndarray) -> dict:
    Y = range(2017, 2026)
    return {"full_A": m17(df, f, Y), "full_B": m17(df, f, Y, "2025-12-31"), "t2019": m17(df, f, [2019]), "dev": m17(df, f, range(2017, 2022), "2021-12-31")}


def k14_rows(h: int) -> pd.DataFrame:
    k = pd.read_parquet(K14.format(h=h))
    k["date"] = pd.to_datetime(k["date"])
    return k


def by_year(df: pd.DataFrame, f: np.ndarray, years=range(2017, 2026)) -> pd.Series:
    return pd.Series({y: m17(df, f, [y]) for y in years})
