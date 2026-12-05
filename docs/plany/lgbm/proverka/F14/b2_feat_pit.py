"""G7: PIT признаков H1-5.OBA на ≥ 40 датах 2017–2025 (все 17 бумаг): значение на день d — только бары ≤ закрытия d.
Опорное значение W — окно баров [d−30 суток (после остановки 2022 — 75), d+9 суток] без искажений (признак дня d от баров после d зависеть не должен).
(а) усечение: бары begin < d+1 сутки, ТО ЖЕ начало окна → lx, lx5 на d = W побитно;
(б) переворот: бары после конца дня d умножены на случайные множители 0,5…2 по каждому полю, вечерние бары дня d (18:50…) ×3 → прежние побитно;
(в) мутант «бар d+1»: признак дня d = признак следующей сессии — отличается от W на ≥ 90 % дат с определённым признаком;
(г) W против значения полного счёта (b1, начало окна с 2014 г.): допуск 1e-12 (rolling.mean накапливает сумму от начала ряда: окно с иным началом даёт шум порядка 4e-16 — не утечка).
Объём (vol20, vol60): панель усечена ≤ d / будущий объём искажён — значение на d побитно прежнее. Бары читаются один раз потоком с отсечкой begin < 2026-03-02."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/F14")
import numpy as np
import pandas as pd

import bars14 as B
import pc14 as pc

M = pd.read_parquet(pc.SCR / "mine_oba_full.parquet").set_index(["date", "ticker"])
bars = {t: B.load_bars(t) for t in B.TICKERS}
panel = pc.read_panel()
ud = np.array(sorted(M.index.get_level_values("date").unique()))
ud = ud[(ud >= pd.Timestamp("2017-01-01").to_datetime64()) & (ud <= pd.Timestamp("2025-12-30").to_datetime64())]
pick = list(ud[np.linspace(0, len(ud) - 1, 36).astype(int)])
dow = pd.DatetimeIndex(ud).dayofweek
weekend = [x for x, w in zip(ud, dow) if w >= 5 and x >= np.datetime64("2025-03-01")]
udset = set(pd.Timestamp(x) for x in ud)
special = [pd.Timestamp(x) for x in ("2022-03-24", "2022-03-25", "2022-03-28", "2022-04-05", "2018-12-28", "2021-06-30")]
dates = sorted(set(pd.Timestamp(x) for x in pick + weekend[:: max(1, len(weekend) // 4)][:4]) | {s for s in special if s in udset})
print(f"дат d0: {len(dates)} (по всем годам 2017–2025; 24–28.03 и 05.04.2022 после остановки; выходные сессии 2025), пар дата-бумага {len(dates) * 17}")


def pair(tab, d0):
    f = B.feats_of(tab, "honest")
    r = f[f["date"] == d0]
    return (np.nan, np.nan) if len(r) == 0 else (float(r["lx"].iloc[0]), float(r["lx5"].iloc[0]))


def nxt(tab, d0):
    f = B.feats_of(tab, "next")
    r = f[f["date"] == d0]
    return (np.nan, np.nan) if len(r) == 0 else (float(r["lx"].iloc[0]), float(r["lx5"].iloc[0]))


def window(t, d0, back, fwd_days=0):
    b = bars[t]
    return b[(b["begin"] >= d0 - pd.Timedelta(days=back)) & (b["begin"] < d0 + pd.Timedelta(days=1 + fwd_days))].reset_index(drop=True)


def dif(x, y):
    x, y = np.array(x, float), np.array(y, float)
    return float(np.max(np.abs(np.where(np.isnan(x) & np.isnan(y), 0.0, np.where(np.isnan(x) | np.isnan(y), np.inf, x - y)))))


rng = np.random.default_rng(7)
rows = []
for d0 in dates:
    back = 75 if pd.Timestamp("2022-03-20") <= d0 <= pd.Timestamp("2022-05-15") else 30
    da = db = dc = dfull = 0.0
    nmut = 0
    for t in B.TICKERS:
        k = B.TICKERS.index(t)
        ref = (M.loc[(d0, t), "lx"], M.loc[(d0, t), "lx5"]) if (d0, t) in M.index else (np.nan, np.nan)
        nx = window(t, d0, back, 9)
        tabw = B.day_table(nx, k)
        W = pair(tabw, d0)
        va = pair(B.day_table(window(t, d0, back), k), d0)  # (а) усечение
        ft = nx.copy()
        fut = (ft["begin"] >= d0 + pd.Timedelta(days=1)).to_numpy()
        mins = (ft["begin"].dt.hour * 60 + ft["begin"].dt.minute).to_numpy()
        eve = ((ft["begin"].dt.normalize() == d0) & (mins > 1120)).to_numpy()
        for c in ("open", "high", "low", "close"):
            ft.loc[fut, c] = ft.loc[fut, c].to_numpy() * rng.uniform(0.5, 2.0, fut.sum())
            ft.loc[eve, c] = ft.loc[eve, c].to_numpy() * 3.0
        vb = pair(B.day_table(ft, k), d0)  # (б) переворот
        da, db, dfull = max(da, dif(W, va)), max(db, dif(W, vb)), max(dfull, dif(W, ref))
        if not np.isnan(np.array(W)).all():
            nmut += 1
            dc = max(dc, dif(W, nxt(tabw, d0)))  # (в) мутант
    sub = panel[(panel["date"] >= d0 - pd.Timedelta(days=170)) & (panel["date"] <= d0 + pd.Timedelta(days=12))].copy()
    fv = sub["date"] > d0
    ref_v = pc.vol_feats(sub)
    sub.loc[fv, "volume"] = sub.loc[fv, "volume"].to_numpy() * rng.uniform(0.3, 3.0, fv.sum())
    V = pc.vol_feats(sub)
    Vt = pc.vol_feats(sub[sub["date"] <= d0])
    g0 = ref_v[ref_v["date"] == d0].set_index("ticker")[["vol20", "vol60"]]
    g1 = V[V["date"] == d0].set_index("ticker")[["vol20", "vol60"]].reindex(g0.index)
    g2 = Vt[Vt["date"] == d0].set_index("ticker")[["vol20", "vol60"]].reindex(g0.index)
    full = M.xs(d0, level="date")[["vol20", "vol60"]].reindex(g0.index)
    dv = max(float(np.nanmax(np.abs(g0.to_numpy() - g1.to_numpy()))), float(np.nanmax(np.abs(g0.to_numpy() - g2.to_numpy()))))
    dvf = float(np.nanmax(np.abs(g0.to_numpy() - full.to_numpy())))
    rows.append({"d0": d0.date(), "усечение_max_abs": da, "переворот_max_abs": db, "окно_против_полного_счёта_max_abs": dfull, "мутант_бар_d+1_max_abs": dc, "мутант_пар_с_числом": nmut,
                 "объём_усечение_переворот_max_abs": dv, "объём_окно_против_полного_max_abs": dvf})
R = pd.DataFrame(rows)
R.to_csv("docs/plany/lgbm/proverka/F14/OBA_PIT_PRIZNAKI.csv", index=False)
print(R.to_string(index=False))
n, nm = len(R), int((R["мутант_пар_с_числом"] > 0).sum())
print(f"\nдат {n}, пар {n * 17}; расхождений при тех же началах окон: усечение {(R['усечение_max_abs'] > 0).sum()}, переворот {(R['переворот_max_abs'] > 0).sum()}, объём {(R['объём_усечение_переворот_max_abs'] > 0).sum()}; "
      f"окно против полного счёта: max {R['окно_против_полного_счёта_max_abs'].max():.2e} (объём {R['объём_окно_против_полного_max_abs'].max():.2e}); "
      f"мутант «бар d+1» ловится на {(R.loc[R['мутант_пар_с_числом'] > 0, 'мутант_бар_d+1_max_abs'] > 0).sum()} из {nm} дат с определённым признаком (остальные {n - nm} — выходные, признак пуст)")
good = (R["усечение_max_abs"] == 0).all() and (R["переворот_max_abs"] == 0).all() and (R["объём_усечение_переворот_max_abs"] == 0).all() and R["окно_против_полного_счёта_max_abs"].max() <= 1e-12
caught = (R.loc[R["мутант_пар_с_числом"] > 0, "мутант_бар_d+1_max_abs"] > 0).mean() >= 0.9
print("G7", "OK" if good and caught else f"FAIL (честное {good}, мутант {caught})")
sys.exit(0 if good and caught else 1)
