"""G3, G4, G5: PIT слоя на моём пути (усечение на d, порча после d, закрытая пара t⁺ <= d). Только dev."""
import sys, pickle
import numpy as np
import pandas as pd
sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22A")
import h22a_own as O
from repro_main import SCR

P = O.read_panel()
F3 = O.read_f("T3c3.F3.h22.s0.parquet")
print("панель: даты", P["date"].min().date(), P["date"].max().date(), "строк", len(P), "rv NaN", int(P["rv"].isna().sum()), "rv<=0", int((P["rv"] <= 0).sum()))


def run(Pn, Fn, keep_unknown=True):
    """Конвейер на (панель, ряд F): строки с неизвестной целью остаются (y=NaN), в закрытые пары не входят."""
    A = O.anchors(Pn)
    D = Fn.merge(A, on=["date", "ticker"], how="left", validate="one_to_one").sort_values(["date", "ticker"]).reset_index(drop=True)
    D.loc[D["tp"].isna(), "rv"] = np.nan
    D = O.prep(D)
    f = D["f"].to_numpy()
    s1, _ = O.S1(D, f); s2, _ = O.S2(D, f); s3, _, _ = O.S3(D, f)
    return D[["date", "ticker"]].assign(s1=s1, s2=s2, s3=s3)


full = run(P, F3)
dates = np.sort(F3["date"].unique())
# число закрытых пар по датам (по t⁺ <= d), как независимый счёт
A = O.anchors(P)
M = F3.merge(A, on=["date", "ticker"]).dropna(subset=["tp"])
ncl = np.array([(M["tp"] <= d).sum() for d in dates])
k60 = int(np.argmax(ncl >= 60))
rng = np.random.default_rng(20241204)
pick = set(rng.choice(len(dates), 30, replace=False).tolist())
pick |= {k60 - 1, k60, k60 + 1, k60 + 2}
for y in range(2017, 2022):
    i = int(np.argmax(pd.DatetimeIndex(dates).year == y)); pick |= {i, i + 1}
pick |= {len(dates) - 1, len(dates) - 2, 0, 1}
pick = sorted(pick)
print("дат в проверке", len(pick), "первая дата с >=60 закрытых пар:", pd.Timestamp(dates[k60]).date(), "n=", ncl[k60], "(до неё n=", ncl[k60 - 1], ")")

res_a, res_b = [], []
for i in pick:
    d = dates[i]
    ref = full[full["date"] == d].reset_index(drop=True)
    # (а) усечение: панель и F только по день d
    Pt, Ft = P[P["date"] <= d], F3[F3["date"] <= d]
    ta = run(Pt, Ft); ta = ta[ta["date"] == d].reset_index(drop=True)
    eqa = all(np.array_equal(ref[c].to_numpy(), ta[c].to_numpy()) for c in ("s1", "s2", "s3"))
    # (б) порча: RV панели после d, f и rv файла строк после d, rv файла строк с t⁺ > d
    Pc = P.copy(); m = Pc["date"] > d
    Pc.loc[m, "rv"] = Pc.loc[m, "rv"] * rng.uniform(3, 30, m.sum())
    Fc = F3.copy(); mf = Fc["date"] > d
    Fc.loc[mf, "f"] = Fc.loc[mf, "f"] * rng.uniform(0.1, 10, mf.sum())
    tpmap = M.set_index(["date", "ticker"])["tp"]
    tpf = pd.MultiIndex.from_frame(Fc[["date", "ticker"]]).map(lambda k: tpmap.get(k, pd.NaT))
    mr = (pd.Series(tpf).to_numpy("datetime64[ns]") > np.datetime64(d)) | pd.isna(tpf)
    Fc.loc[mr, "rv"] = Fc.loc[mr, "rv"] * rng.uniform(3, 30, int(mr.sum()))
    tb = run(Pc, Fc); tb = tb[tb["date"] == d].reset_index(drop=True)
    eqb = all(np.array_equal(ref[c].to_numpy(), tb[c].to_numpy()) for c in ("s1", "s2", "s3"))
    res_a.append(eqa); res_b.append(eqb)
    if not (eqa and eqb):
        print("РАСХОЖДЕНИЕ на", pd.Timestamp(d).date(), eqa, eqb)
print(f"(а) усечение на d: совпало {sum(res_a)} из {len(res_a)}; (б) порча после d: совпало {sum(res_b)} из {len(res_b)}")

# (в) закрытая пара: t⁺ = d + 22 сессии бумаги; число закрытых пар по t⁺ vs по d
chk = []
for t, g in P.groupby("ticker"):
    g = g.reset_index(drop=True)
    exp_tp = g["date"].shift(-22)
    m = A[A["ticker"] == t].reset_index(drop=True)
    chk.append(((m["tp"].to_numpy() == exp_tp.to_numpy()) | (m["tp"].isna().to_numpy() & exp_tp.isna().to_numpy())).all())
print("(в) t⁺ = дата строки +22 панели своей бумаги по всем бумагам:", all(chk))
cal = M["date"] + pd.Timedelta(days=22)
print("(в) t⁺ календарно ≠ d+22 дня (доля строк с t⁺ ≠ d+22 календ.):", float((M["tp"] != cal).mean()), "; мин/макс (t⁺−d) в днях:", int((M["tp"] - M["date"]).dt.days.min()), int((M["tp"] - M["date"]).dt.days.max()))
print("(в) число пар с d<=D, но t⁺>D на примере D=2019-06-03:", int(((M["date"] <= "2019-06-03") & (M["tp"] > "2019-06-03")).sum()))
