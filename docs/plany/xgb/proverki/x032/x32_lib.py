"""X032-П: общая библиотека проверяющего (свой код; пакеты st42-st44 НЕ импортируются).

Строки ячеек: ticker, date, tdate, rv, y, yhat (ln прогноза RV), s2_tr, s2_val. Строки конца декабря 2025 лежат с пустыми rv, tdate: цель берётся из панели
(features_all.parquet, фильтр date <= 27.02.2026; rv дня t+h по строкам бумаги).
Формы: exp = exp(yhat); T2a = exp(yhat + s2_tr/2); T2v = exp(yhat + s2_v/2), s2_v - дисперсия (ddof 1) остатков валидации якорей 2017..Y бумаги (ostatki/<ступень>/);
T2cNN = exp(yhat + 0.NN * s2_tr). QLIKE = r - ln r - 1, r = rv/f; М17 = среднее по 17 бумагам среднего потерь бумаги.
Чтение А: год даты прогноза 2017-2025, rv > 0; Б: то же и дата цели не позже 31.12.2025; тест 2019: чтение А, год 2019; dev: Б, годы 2017-2021, цель не позже 31.12.2021;
без 2022: чтение А без дат 2022 года."""
from __future__ import annotations

import csv
import hashlib

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb"
FEAT = ROOT + "/moex_volatility/data/features/features_all.parquet"
CELLS = ROOT + "/data/regen/gl3v/XGBTIK/cells"
OST = ROOT + "/data/regen/gl3v/XGBTIK/ostatki"
TIK = ROOT + "/docs/plany/xgb/tik"
ZAK = TIK + "/zakrytie"
HARJ = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady/"
K14 = HARJ + "HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h{h}.parquet"
CUT = pd.Timestamp("2026-02-27")
TICKERS = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")
EPS = 1e-10
HS = (1, 5, 22)
_PANEL: dict = {}


def sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def panel() -> pd.DataFrame:
    if "p" not in _PANEL:
        d = ds.dataset(FEAT).to_table(columns=["date", "ticker", "rv"], filter=ds.field("date") <= CUT).to_pandas()
        d["date"] = pd.to_datetime(d["date"])
        assert d["date"].max() <= CUT
        d = d.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
        g = d.groupby("ticker", sort=False)
        for h in HS:
            d[f"y{h}"] = g["rv"].shift(-h)
            d[f"tp{h}"] = g["date"].shift(-h)
        _PANEL["p"] = d
    return _PANEL["p"]


def read_cells(stage: str, h: int, years=range(2017, 2026)) -> pd.DataFrame:
    parts = [pd.read_parquet(f"{CELLS}/{stage}/{t}_h{h}_{y}.parquet") for y in years for t in TICKERS]
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df["tdate"] = pd.to_datetime(df["tdate"])
    return df


def fill_targets(df: pd.DataFrame, h: int) -> pd.DataFrame:
    p = panel()[["ticker", "date", f"y{h}", f"tp{h}"]].rename(columns={f"y{h}": "rv_p", f"tp{h}": "tdate_p"})
    d = df.merge(p, on=["ticker", "date"], how="left")
    miss = d["rv"].isna()
    d.loc[miss, "rv"] = d.loc[miss, "rv_p"]
    d.loc[miss, "tdate"] = d.loc[miss, "tdate_p"]
    d["filled"] = miss.to_numpy()
    ok = ~miss & d["rv_p"].notna()
    assert np.allclose(d.loc[ok, "rv"], d.loc[ok, "rv_p"], rtol=1e-12, atol=0), "rv ячейки и панели расходятся"
    return d.drop(columns=["rv_p", "tdate_p"])


def s2v_map(stage: str, h: int) -> dict:
    out = {}
    for t in TICKERS:
        res = {}
        for a in range(2017, 2026):
            r = pd.read_parquet(f"{OST}/{stage}/{t}_h{h}_{a}.parquet")
            assert (pd.to_datetime(r["tdate"]) < pd.Timestamp(a, 1, 1)).all()
            r = r[r["rv"] > 0]
            res[a] = (r["y"] - r["yhat"]).to_numpy(float)
        for Y in range(2017, 2026):
            out[(t, Y)] = float(np.var(np.concatenate([res[a] for a in range(2017, Y + 1)]), ddof=1))
    return out


def forecast(df: pd.DataFrame, stage: str, h: int, form: str) -> np.ndarray:
    if form == "exp":
        add = 0.0
    elif form == "T2a":
        add = df["s2_tr"].to_numpy(float) / 2
    elif form == "T2v":
        s2 = s2v_map(stage, h)
        add = np.array([s2[(t, d.year)] for t, d in zip(df["ticker"], df["date"])]) / 2
    elif form.startswith("T2c"):
        add = float("0." + form[3:]) * df["s2_tr"].to_numpy(float)
    else:
        raise ValueError(form)
    return np.clip(np.exp(df["yhat"].to_numpy(float) + add), EPS, None)


def mask(df: pd.DataFrame, years, tmax=None) -> np.ndarray:
    ok = df["rv"].notna() & df["tdate"].notna() & (df["rv"] > 0)
    if tmax is not None:
        ok &= df["tdate"] <= pd.Timestamp(tmax)
    ok &= df["date"].dt.year.isin(list(years))
    return ok.to_numpy()


def loss_of(df: pd.DataFrame, f: np.ndarray) -> np.ndarray:
    r = df["rv"].to_numpy(float) / f
    return r - np.log(r) - 1.0


def m17(df: pd.DataFrame, f: np.ndarray, years, tmax=None) -> float:
    ok = mask(df, years, tmax)
    d = df[ok]
    L = loss_of(d, f[ok])
    T = pd.Series(L).groupby(d["ticker"].to_numpy()).mean()
    assert len(T) == 17 and np.isfinite(T).all()
    return float(T.mean())


def windows(df: pd.DataFrame, f: np.ndarray) -> dict:
    Y = range(2017, 2026)
    return {"full": m17(df, f, Y), "fullB": m17(df, f, Y, "2025-12-31"), "bez2022": m17(df, f, [y for y in Y if y != 2022]),
            "2019": m17(df, f, [2019]), "dev": m17(df, f, range(2017, 2022), "2021-12-31")}


def pair_windows(stage: str, form: str, h: int) -> dict:
    df = fill_targets(read_cells(stage, h), h)
    return windows(df, forecast(df, stage, h, form))


def k14_rows(h: int) -> pd.DataFrame:
    k = pd.read_parquet(K14.format(h=h))
    k["date"] = pd.to_datetime(k["date"])
    k["tdate"] = pd.to_datetime(k["tp"])
    return k


def num(s: str) -> float:
    return float(s.replace(",", "."))


def read_semi(path: str, delimiter=";") -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader((ln for ln in f if not ln.startswith("#")), delimiter=delimiter))


def goals() -> dict:
    out = {}
    for r in csv.DictReader(open(TIK + "/krug_11/CELI_K11.csv")):
        out[(r["id"], int(r["h"]))] = float(r["value"])
    return out


def checks(h: int, g: dict) -> list:
    """[(название, окно, граница)]: full, 2019 и на h5, h22 дополнительная full+ (всего 2 + 3 + 3 = 8)."""
    c = [("full", "full", g[("full", h)]), ("2019", "2019", g[("test2019", h)])]
    if ("full_plus", h) in g:
        c.append(("full+", "full", g[("full_plus", h)]))
    return c


def taken(w: dict, h: int, g: dict) -> tuple:
    bad = [n for n, win, b in checks(h, g) if round(w[win], 12) > round(b, 12)]
    return len(checks(h, g)) - len(bad), bad
