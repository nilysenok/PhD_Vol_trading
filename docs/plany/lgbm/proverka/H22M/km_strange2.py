"""G4 (продолжение п. 3б): 2025 — какие даты порождают расхождение «плановая ≠ фактической»: по группам причин — диапазон d, даты-источники, бумаги."""
import pickle
import sys
from collections import Counter

import numpy as np
import pandas as pd

P = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22M"
sys.path.insert(0, P)
import km_own as Q  # noqa: E402
import km_cal as KC  # noqa: E402


def main():
    S = pickle.load(open(Q.SCR + "own_full_k.pkl", "rb"))
    Z = pickle.load(open(Q.SCR + "strange_k.pkl", "rb"))
    D, tcal = S["D"], pd.to_datetime(pd.Series(S["tp_cal"])).to_numpy()
    tp = D["tp"].to_numpy()
    yr = D["date"].dt.year.to_numpy()
    rows = np.flatnonzero(Z["diff"] & (yr == 2025))
    cal, *_ = KC.default_cal(True)
    Pn = Q.read_panel()
    pdates = {t: g["date"].to_numpy("datetime64[ns]") for t, g in Pn.groupby("ticker")}
    ds_ = sorted({D["date"].iat[i] for i in rows})
    sw = {d: v for d, v in cal.sweep(ds_)}
    out = []
    for i in rows:
        d, t = D["date"].iat[i], D["ticker"].iat[i]
        vis, td = sw[d], pdates[t]
        hi = max(tcal[i], tp[i])
        cs = vis[(vis > d.to_datetime64()) & (vis <= hi)]
        ts = td[(td > d.to_datetime64()) & (td <= hi)]
        out.append(dict(d=d, t=t, miss=[str(pd.Timestamp(x).date()) for x in np.setdiff1d(cs, ts)], extra=[str(pd.Timestamp(x).date()) for x in np.setdiff1d(ts, cs)], tcal=pd.Timestamp(tcal[i]), tp=pd.Timestamp(tp[i])))
    R = pd.DataFrame(out)
    R["kind"] = np.where(R["miss"].map(len) > 0, "календарь ⊃ панель бумаги", "панель бумаги ⊃ календарь")
    print(R.groupby("kind").agg(rows=("d", "size"), dmin=("d", "min"), dmax=("d", "max"), nd=("d", "nunique"), nt=("t", "nunique")).to_string())
    dflt = {"2025-08-09", "2025-08-10", "2025-11-22", "2025-11-23"}
    inv = R["miss"].map(lambda l: bool(dflt & set(l)))
    only_d = R["miss"].map(lambda l: bool(l) and set(l) <= dflt)
    print("строк 2025 plan≠fact, где причина — умолчание ❓ (дни 09–10.08, 22–23.11 в календаре как сессии до даты):", int(inv.sum()), "| только они:", int(only_d.sum()), "| прочие 'календарь ⊃ панель':", int(((R['kind'] == 'календарь ⊃ панель бумаги') & ~inv).sum()))
    for k in R["kind"].unique():
        g = R[R["kind"] == k]
        cm = Counter(x for l in g["miss"] for x in l)
        ce = Counter(x for l in g["extra"] for x in l)
        print(k, "| даты, которых нет у бумаги (miss):", dict(sorted(cm.items())) if len(cm) < 40 else f"{len(cm)} дат, топ {cm.most_common(6)}")
        print("    даты бумаги, которых нет в календаре на d (extra):", dict(sorted(ce.items())) if len(ce) < 40 else f"{len(ce)} дат, топ {ce.most_common(6)}")
        print("    по бумагам:", g["t"].value_counts().to_dict())
        print("    d по месяцам:", g["d"].dt.to_period("M").value_counts().sort_index().to_dict())
    # у каких бумаг нет сессий выходного дня вообще: число выходных сессий 2025 в панели бумаги
    wk = {t: int((pd.DatetimeIndex(v[(v >= np.datetime64("2025-01-01"))]).dayofweek >= 5).sum()) for t, v in pdates.items()}
    print("выходных дат в панели 2025 по бумагам:", wk)
    allp = pd.DatetimeIndex(np.unique(Pn["date"].to_numpy("datetime64[ns]")))
    allp = allp[allp.year == 2025]
    print("выходных дат (объединение 17 бумаг) 2025:", int((allp.dayofweek >= 5).sum()), "| в календаре на конец (мой):", int(sum(1 for x, tr in cal.state_at(pd.Timestamp("2026-03-01")).items() if tr and x.year == 2025 and x.dayofweek >= 5)))
    # доля бумаг-сессий: на каждую выходную дату 2025 — сколько из 17 бумаг торговались
    cnt = Pn[(Pn["date"].dt.year == 2025) & (Pn["date"].dt.dayofweek >= 5)].groupby("date")["ticker"].nunique()
    print("выходных сессий 2025 в панели 17 бумаг: бумаг на сессию min/median/max:", int(cnt.min()), float(cnt.median()), int(cnt.max()), "| сессий, где торговались не все 17:", int((cnt < 17).sum()), "из", len(cnt))
    print("   даты с неполным составом:", {str(k.date()): int(v) for k, v in cnt[cnt < 17].items()})


if __name__ == "__main__":
    main()
