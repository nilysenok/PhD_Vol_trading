"""G2: PIT признаков на боевом пути (функции автора вызываются как есть: rng.lx_feats, vol.volume_feats, feats.attach).
(а) усечение баров на конец дня d (и на 18:41 дня d, без вечера) не меняет lx, lx5 дня d; порча баров после d — тоже;
(б) усечение панели на d не меняет vol20/vol60 дня d; изменение V_d сдвигает признак ровно на Δ ln V_d (медиана без дня d);
    изменение V после d не меняет;
(в) подключение признаков к паре идёт по date строки (не tp); tp = следующая строка бумаги в панели.
5 бумаг, 6 дат на бумагу (30 дат), включая первые дни года и дату сразу после 60-го дня истории."""
import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1a import feats, rng, vol

from pathlib import Path

EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
TICK = ["SBER", "AFLT", "LKOH", "MOEX", "HYDR"]
K = {t: i for i, t in enumerate(data.TICKERS)}
bad = []
panel = data.load("dev", "diss")
F = pd.read_parquet("data/regen/gl3v_lgbm/h1a/FEATURES.parquet")
rg = np.random.default_rng(777)
n_checked = 0
for t in TICK:
    bars = rng.load_bars(EXT, t)
    full = rng.lx_feats(bars, K[t]).set_index("date")
    dates = full.index[full["lx5"].notna()]
    first_year = [dates[dates.year == y][0] for y in (2018, 2019, 2020, 2021)]
    pick = sorted(set(first_year[:2] + list(rg.choice(dates[dates >= "2017-03-01"], 4, replace=False))))
    pr = panel[panel.ticker == t].set_index("date")
    # дата сразу после 60-й строки истории бумаги в панели (первое определённое vol60)
    d60 = pr.index[60]
    for d in pick:
        d = pd.Timestamp(d)
        cut_eod = bars[bars["begin"] < d + pd.Timedelta(days=1)]
        cut_main = bars[bars["begin"] < d + pd.Timedelta(hours=18, minutes=41)]
        junk = bars.copy()
        m = junk["begin"] >= d + pd.Timedelta(days=1)
        junk.loc[m, ["open", "high", "low", "close"]] = junk.loc[m, ["open", "high", "low", "close"]].to_numpy()[::-1] * 1.7
        junk = junk.sort_values("begin").reset_index(drop=True)
        for name, bb in (("усечение на конец d", cut_eod), ("усечение на 18:41 d (без вечера)", cut_main), ("порча после d", junk)):
            got = rng.lx_feats(bb, K[t]).set_index("date").loc[d, ["lx", "lx5"]].to_numpy(float)
            exp = full.loc[d, ["lx", "lx5"]].to_numpy(float)
            if not np.array_equal(got, exp, equal_nan=True):
                bad.append(f"{t} {d.date()} {name}: {got} != {exp}")
        n_checked += 1
    # объём: усечение панели и возмущения
    vfull = vol.volume_feats(panel[panel.ticker == t]).set_index("date")
    vdates = [d60] + list(rg.choice(pr.index[61:], 5, replace=False))
    for d in vdates:
        d = pd.Timestamp(d)
        sub = panel[(panel.ticker == t) & (panel.date <= d)]
        g = vol.volume_feats(sub).set_index("date").loc[d, ["vol20", "vol60"]].to_numpy(float)
        if not np.allclose(g, vfull.loc[d, ["vol20", "vol60"]].to_numpy(float), atol=0, rtol=0, equal_nan=True):
            bad.append(f"{t} {d.date()}: усечение панели изменило vol")
        p2 = panel[panel.ticker == t].copy()
        p2.loc[p2.date > d, "volume"] = p2.loc[p2.date > d, "volume"] * 9.0
        g2 = vol.volume_feats(p2).set_index("date").loc[d, ["vol20", "vol60"]].to_numpy(float)
        if not np.array_equal(g2, vfull.loc[d, ["vol20", "vol60"]].to_numpy(float), equal_nan=True):
            bad.append(f"{t} {d.date()}: порча объёма после d изменила vol")
        p3 = panel[panel.ticker == t].copy()
        p3.loc[p3.date == d, "volume"] *= 3.0
        g3 = vol.volume_feats(p3).set_index("date").loc[d, ["vol20", "vol60"]].to_numpy(float)
        dif = g3 - vfull.loc[d, ["vol20", "vol60"]].to_numpy(float)
        if not np.allclose(dif, np.log(3.0), atol=1e-12):
            bad.append(f"{t} {d.date()}: изменение V_d сдвигает признак на {dif}, ожидалось ln 3 (медиана видит день d?)")
        n_checked += 1
# (в) подключение по date и выравнивание tp
pp = data.pairs(panel, 1)
Z = feats.attach(pp, F, ["vol20", "lx"])
chk = pp[["date", "ticker"]].merge(F[["date", "ticker", "vol20", "lx"]], on=["date", "ticker"], how="left")[["vol20", "lx"]].to_numpy(float)
if not np.array_equal(Z, chk, equal_nan=True):
    bad.append("attach != слияние по date")
nxt = panel.sort_values(["ticker", "date"]).groupby("ticker")["date"].shift(-1)
nx = panel.assign(nxt=nxt).set_index(["ticker", "date"])["nxt"]
tp_exp = nx.loc[list(zip(pp["ticker"], pp["date"]))].to_numpy()
share_tp = float((pd.DatetimeIndex(tp_exp) == pd.DatetimeIndex(pp["tp"])).mean())
print("tp = следующая строка бумаги в панели: доля", share_tp, " пар:", len(pp), " max tp:", pp["tp"].max().date(), " max date:", pp["date"].max().date())
print("проверок (бумага×дата):", n_checked, " замечаний:", len(bad))
for b in bad:
    print(" -", b)
