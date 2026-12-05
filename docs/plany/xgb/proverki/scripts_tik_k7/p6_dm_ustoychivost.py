"""Пункт 6: XGBoost версии (h5: T12_20v100·T2c30; h22: T19u25·T2a) против HAR-J K11.Jl15 на full — свой расчёт, затем устойчивость.
Вход: потери XGBoost — из ячеек моей формулой (libk7.loss_form); HAR-J — data/regen/gl3v/XGBTIK/harj/HARJ_K11.Jl15_h{h}.parquet (копии ряда ветки gl3-v-harj; sha256 сверяется с README sha в sravn_data
и, независимо, с `git show gl3-v-harj:docs/plany/harj/ITOG2/ryady/...` — см. VERIFY). Общие строки: inner по (бумага, дата прогноза); окно строгое: дата прогноза 2017–2025, дата цели ≤ 31.12.2025, rv > 0 в обоих рядах.
М17 = среднее по 17 бумагам среднего QLIKE бумаги. DM: d_t = среднее по бумагам даты t от (L_xgb − L_harj), DM = d̄/√(LRV/T), Ньюи–Уэст, ядро Бартлетта, лаг max(5, h−1), двусторонний p по N(0,1).
Устойчивость: без 2022 (год даты прогноза); без каждой из 17 бумаг; без 2022 и без каждой бумаги; по годам; без замен фильтром HAR-J (repl); чувствительность p к лагу. -> VK7_DM.csv, VK7_DM_BUMAGI.csv, VK7_DM_GODY.csv.
Запуск: python3 -W ignore p6_dm_ustoychivost.py"""
import math
from scipy import stats
from libk7 import *

PAIRS = {5: ("T12_20v100", "T2c30"), 22: ("T19u25", "T2a")}


def nw_lrv(x, lag):
    x = np.asarray(x, float)
    T = len(x)
    xc = x - x.mean()
    v = float(xc @ xc) / T
    for k in range(1, min(lag, T - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(xc[k:] @ xc[:-k]) / T
    return v


def dm(d, lag):
    T = len(d)
    lrv = nw_lrv(d, lag)
    z = float(np.mean(d)) / math.sqrt(lrv / T)
    return z, float(2 * stats.norm.sf(abs(z)))


def merged(h):
    st, form = PAIRS[h]
    x = loss_form(load_stage(st, h), form)[["ticker", "date", "tdate", "rv", "L"]].rename(columns={"rv": "rv_x", "L": "Lx"})
    hj = pd.read_parquet(HARJ / f"HARJ_K11.Jl15_h{h}.parquet")
    hj = hj[hj["rv"] > 0].copy()
    r = hj["rv"] / hj["f"]
    hj["Lh"] = r - np.log(r) - 1
    m = x.merge(hj[["ticker", "date", "tp", "rv", "Lh", "repl"]], on=["ticker", "date"], how="inner")
    m["year"] = m["date"].dt.year
    assert (m["tdate"] == m["tp"]).all()
    assert (np.abs(m["rv_x"] / m["rv"] - 1) < 1e-9).all()
    assert (m["date"].dt.year.between(2017, 2025)).all()
    return m[m["tp"] <= F_END]


def stat(M, h, lag=None):
    T = M.groupby("ticker")[["Lx", "Lh"]].mean()
    mx, mh = float(T["Lx"].mean()), float(T["Lh"].mean())
    day = M.assign(d=M["Lx"] - M["Lh"]).groupby("date")["d"].mean().sort_index()
    z, p = dm(day.to_numpy(), lag or max(5, h - 1))
    return dict(rows=len(M), n_t=len(T), m17_x=mx, m17_h=mh, ratio=mx / mh, ratio_pct_better=(1 - mx / mh) * 100, n_better=int((T["Lx"] < T["Lh"]).sum()), T=len(day), dm=z, p=p)


rows, bum, gody = [], [], []
for h in (5, 22):
    M = merged(h)
    full = stat(M, h)
    rows.append(dict(h=h, case="full", **full))
    print(h, "full", {k: round(v, 5) if isinstance(v, float) else v for k, v in full.items()}, flush=True)
    rows.append(dict(h=h, case="full_bez_repl", **stat(M[~M["repl"]], h)))
    rows.append(dict(h=h, case="full_bez_2022", **stat(M[M["year"] != 2022], h)))
    rows.append(dict(h=h, case="full_bez_2022_2023", **stat(M[~M["year"].isin([2022, 2023])], h)))
    rows.append(dict(h=h, case="dev_2017_2021", **stat(M[(M["year"] <= 2021) & (M["tp"] <= D_END)], h)))
    rows.append(dict(h=h, case="2019", **stat(M[M["year"] == 2019], h)))
    rows.append(dict(h=h, case="2022_2025", **stat(M[M["year"] >= 2022], h)))
    for lag in (max(5, h - 1), 10, 21, 44):
        r = stat(M, h, lag)
        rows.append(dict(h=h, case=f"full_lag{lag}", **r))
    for t in TK:
        r1 = stat(M[M["ticker"] != t], h)
        r2 = stat(M[(M["ticker"] != t) & (M["year"] != 2022)], h)
        bum.append(dict(h=h, bez=t, ratio_full=r1["ratio"], p_full=r1["p"], ratio_bez2022=r2["ratio"], p_bez2022=r2["p"]))
    for y in range(2017, 2026):
        S = M[M["year"] == y]
        Ty = S.groupby("ticker")[["Lx", "Lh"]].mean()
        gody.append(dict(h=h, year=y, rows=len(S), m17_x=Ty["Lx"].mean(), m17_h=Ty["Lh"].mean(), ratio=Ty["Lx"].mean() / Ty["Lh"].mean(), n_better=int((Ty["Lx"] < Ty["Lh"]).sum())))
R_ = pd.DataFrame(rows)
B = pd.DataFrame(bum)
G = pd.DataFrame(gody)
R_.to_csv(OUT / "VK7_DM.csv", index=False)
B.to_csv(OUT / "VK7_DM_BUMAGI.csv", index=False)
G.to_csv(OUT / "VK7_DM_GODY.csv", index=False)
pd.set_option("display.width", 250)
print(R_[["h", "case", "rows", "m17_x", "m17_h", "ratio", "ratio_pct_better", "n_better", "dm", "p"]].round(5).to_string())
for h in (5, 22):
    b = B[B["h"] == h]
    print(h, "без одной бумаги (full): отношение min..max", round(b["ratio_full"].min(), 4), round(b["ratio_full"].max(), 4), "бумаг, где лучше 3 %:", int((b["ratio_full"] < 0.97).sum()), " лучше 4 %:", int((b["ratio_full"] < 0.96).sum()),
          "| без 2022 и бумаги: min..max", round(b["ratio_bez2022"].min(), 4), round(b["ratio_bez2022"].max(), 4), " лучше 3 %:", int((b["ratio_bez2022"] < 0.97).sum()), " лучше 0 %:", int((b["ratio_bez2022"] < 1).sum()),
          "| p full без бумаги max", round(b["p_full"].max(), 3), "min", round(b["p_full"].min(), 3))
    print(b.round(4).to_string())
print(G.round(4).to_string())
