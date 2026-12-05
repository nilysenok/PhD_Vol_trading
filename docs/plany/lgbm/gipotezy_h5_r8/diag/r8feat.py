"""В17-H5T: признаки состояния цены бумаги на день d (PORYADOK.md, 13 признаков; окна записаны до диагностики).

Всё — по данным ≤ закрытия дня d: панель `features_all` (date ≤ 2021-12-31: close, rv, rsv_pos, rsv_neg) и бары M10 основной сессии
(`data/iss_check/bars_10m_full/<T>.parquet`, begin < 2021-12-31). Чтения пишутся в `h5lib.READS` (гейт G3).
cut — усечение входов по дате (проверка G4: значение на d ≤ cut не меняется); lead = 1 — МУТАНТ (признак дня d+1).
Дефектный день (правило HARJ `PRAVILO.md`: |ln(C_t / C_{t−1})| > ln 5 — консолидация IRAO 2015-01-20): значения признаков цены и RV,
окно которых содержит этот день, — пусто (дополнение PORYADOK.md до диагностики).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gipotezy_h5_r2" / "diag"))
import r2lib as R  # noqa: E402  (r2lib → h5lib вставляет корень копии)
from r2lib import K  # noqa: E402
from models_v2 import daily as DL  # noqa: E402
from models_v2.gl3v.common.data import FEATURES_DISS, TICKERS  # noqa: E402

EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
BARS = EXT / "data/iss_check/bars_10m_full/{t}.parquet"
BAR_CUT = pd.Timestamp("2021-12-31")  # бары: begin < BAR_CUT (последний день 2021-12-30)
NAMES = ("r5", "r22", "r66", "hi252", "brk22", "onsh5", "onsh22", "asym5", "asym22", "updn66", "lh5", "an5", "turn5")
GROUP = {"r5": "а", "r22": "а", "r66": "а", "hi252": "а", "brk22": "а", "onsh5": "б", "onsh22": "б", "asym5": "в", "asym22": "в",
         "updn66": "в", "lh5": "г", "an5": "г", "turn5": "г"}
# число строк бумаги в окне признака (с предыдущим закрытием) — для пометки дефектного дня; признаки оборота цену не используют
DEFECT_WIN = {"r5": 6, "r22": 23, "r66": 67, "hi252": 252, "brk22": 23, "onsh5": 6, "onsh22": 23, "asym5": 5, "asym22": 22, "updn66": 67}
DEFECT_LN = np.log(5.0)
ZMIN, ZCLIP, XMIN = 250, 4.0, 12  # ≥ 250 значений для z; обрезка ±4; ≥ 12 бумаг с z на дате
LAST_HOUR = "17:50"  # бары 17:50…18:40 — последний час основной сессии
AN_MULT, AN_WIN = 10.0, 22


def read_panel(cut: pd.Timestamp = K.CUT) -> pd.DataFrame:
    K.READS.append(str(FEATURES_DISS))
    P = pd.read_parquet(FEATURES_DISS, columns=["date", "ticker", "close", "rv", "rsv_pos", "rsv_neg"],
                        filters=[("date", "<=", min(cut, K.CUT))])
    P["date"] = pd.to_datetime(P["date"])
    assert P["date"].max() <= K.CUT
    return P[P["ticker"].isin(TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)


def bar_days(t: str, cut: pd.Timestamp = BAR_CUT) -> pd.DataFrame:
    """Дневные величины из баров основной сессии: O (open первого бара), Cb (close последнего), val, lh (доля val последнего часа), an (аномальные бары)."""
    p = Path(str(BARS).format(t=t))
    assert "fwd" not in str(p) and "OTL" not in str(p) and ".full." not in str(p)
    K.READS.append(str(p))
    b = pd.read_parquet(p, columns=["begin", "open", "close", "value"], filters=[("begin", "<", min(cut, BAR_CUT))])
    assert len(b) and b["begin"].max() < BAR_CUT
    b = DL.main_session(b).sort_values("begin").reset_index(drop=True)
    b["date"] = b["begin"].dt.normalize()
    g = b.groupby("date", sort=True)
    D = pd.DataFrame({"O": g["open"].first(), "Cb": g["close"].last(), "val": g["value"].sum(), "med": g["value"].median()})
    late = b[b["begin"].dt.strftime("%H:%M") >= LAST_HOUR].groupby("date")["value"].sum()
    D["lh"] = late.reindex(D.index).fillna(0.0) / D["val"]
    thr = AN_MULT * D["med"].shift(1).rolling(AN_WIN, min_periods=AN_WIN).median()  # 22 предыдущие сессии, без дня d
    b["thr"] = thr.reindex(b["date"]).to_numpy()
    D["an"] = b.assign(hit=(b["value"] > b["thr"]).astype(float).where(b["thr"].notna())).groupby("date")["hit"].sum(min_count=1)
    D.loc[thr.isna(), "an"] = np.nan
    return D.reset_index()


def raw(cut: pd.Timestamp = K.CUT, lead: int = 0) -> pd.DataFrame:
    """date, ticker + 13 сырых признаков (PORYADOK.md, таблица). lead = 1 — мутант: все входы сдвинуты на день вперёд."""
    P = read_panel(cut)
    bars_cut = min(BAR_CUT, cut + pd.Timedelta(days=1))
    out = []
    for t, q in P.groupby("ticker", sort=False):
        q = q.reset_index(drop=True).merge(bar_days(t, bars_cut), on="date", how="left")
        if lead:
            for c in ("close", "rv", "rsv_pos", "rsv_neg", "O", "Cb", "val", "lh", "an"):
                q[c] = q[c].shift(-lead)
        lc = np.log(q["close"])
        f = pd.DataFrame({"date": q["date"], "ticker": t})
        for k in (5, 22, 66):
            f[f"r{k}"] = lc - lc.shift(k)
        f["hi252"] = lc - lc.rolling(252, min_periods=252).max()
        f["brk22"] = lc - lc.shift(1).rolling(22, min_periods=22).max()
        on2 = np.log(q["O"] / q["Cb"].shift(1)) ** 2
        for w in (5, 22):
            f[f"onsh{w}"] = on2.rolling(w, min_periods=w).sum() / (on2 + q["rv"]).rolling(w, min_periods=w).sum()
            f[f"asym{w}"] = (q["rsv_pos"] - q["rsv_neg"]).rolling(w, min_periods=w).sum() / q["rv"].rolling(w, min_periods=w).sum()
        r1 = lc.diff()
        up, dn = (r1 > 0).astype(float).where(r1.notna()), (r1 < 0).astype(float).where(r1.notna())
        nu, nd = up.rolling(66, min_periods=66).sum(), dn.rolling(66, min_periods=66).sum()
        su, sd = (q["rv"] * up).rolling(66, min_periods=66).sum(), (q["rv"] * dn).rolling(66, min_periods=66).sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            f["updn66"] = np.log((su / nu) / (sd / nd)).where((nu >= 10) & (nd >= 10))
        f["lh5"] = q["lh"].rolling(5, min_periods=5).mean()
        f["an5"] = q["an"].rolling(5, min_periods=5).sum()
        f["turn5"] = np.log(q["val"].rolling(5, min_periods=5).mean() / q["val"].rolling(66, min_periods=66).mean())
        bad = np.flatnonzero((r1.abs() > DEFECT_LN).to_numpy())
        for c, w in DEFECT_WIN.items():
            for p0 in bad:
                f.loc[p0:p0 + w - 1, c] = np.nan
        out.append(f)
    F = pd.concat(out, ignore_index=True)
    F[list(NAMES)] = F[list(NAMES)].replace([np.inf, -np.inf], np.nan)
    return F


def defect_days(cut: pd.Timestamp = K.CUT) -> pd.DataFrame:
    P = read_panel(cut)
    P["r1"] = np.log(P["close"]).groupby(P["ticker"]).diff()
    return P.loc[P["r1"].abs() > DEFECT_LN, ["date", "ticker", "close", "r1", "rv"]]


def standardize(F: pd.DataFrame, names=NAMES) -> pd.DataFrame:
    """z — PIT по своей бумаге (расширяющиеся среднее и sd по d включительно, ≥ 250 значений), обрезка ±4; z̃ — минус среднее z по бумагам даты (≥ 12)."""
    F = F.sort_values(["ticker", "date"]).reset_index(drop=True)
    Z = F[["date", "ticker"]].copy()
    g = F.groupby("ticker", sort=False)
    for c in names:
        mu = g[c].transform(lambda s: s.expanding(min_periods=ZMIN).mean())
        sd = g[c].transform(lambda s: s.expanding(min_periods=ZMIN).std())
        z = ((F[c] - mu) / sd).where(sd > 0).clip(-ZCLIP, ZCLIP)
        Z["z_" + c] = z
        n = z.groupby(F["date"]).transform("count")
        Z["zt_" + c] = (z - z.groupby(F["date"]).transform("mean")).where((n >= XMIN) & z.notna())
    return Z


def controls(Z: pd.DataFrame, names=NAMES) -> pd.DataFrame:
    """Контроли (vii): zn_ — z̃ соседней бумаги (циклический сдвиг списка 17 на 1, та же дата); zs_ — z̃ своей бумаги на 252 сессии раньше."""
    Z = Z.sort_values(["ticker", "date"]).reset_index(drop=True)
    j = (np.array([TICKERS.index(t) for t in Z["ticker"]]) + 1) % len(TICKERS)
    for c in names:
        W = Z.pivot(index="date", columns="ticker", values="zt_" + c).reindex(columns=list(TICKERS))
        Z["zn_" + c] = W.to_numpy()[W.index.get_indexer(Z["date"]), j]
        Z["zs_" + c] = Z.groupby("ticker", sort=False)["zt_" + c].shift(R.LAG)
    return Z


def build(cut: pd.Timestamp = K.CUT, lead: int = 0) -> pd.DataFrame:
    F = raw(cut, lead)
    return controls(standardize(F)).merge(F, on=["date", "ticker"], how="left", validate="one_to_one")
