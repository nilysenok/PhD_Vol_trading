"""В11-H5R1: описательные таблицы — стыки лет, типы даты цели, прокси без модели, печатная модель, хвост 85 строк и оракулы (не PIT)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import h5lib as K

OUT = Path(__file__).resolve().parent
BAR5 = 0.3906
LAST19 = pd.Timestamp("2019-12-30")
GRID = np.exp(np.linspace(-3, 3, 601))


def styki(D: dict, B: dict) -> pd.DataFrame:
    """Стыки лет: строки с t⁺ в первых 5 сессиях года Y (d — последние 5 сессий года Y−1); прочие — остальные строки года d."""
    rows = []
    for name, L in (("dev", B["Ld"]), ("тест 2019 (заморожен)", B["Lt"])):
        ny = K.ny_rank(L["date"], D["S"]) > 0
        for y in sorted(L.loc[ny, "tp"].dt.year.unique()):
            m = ny & (L["tp"].dt.year == y).to_numpy()
            iy = (L["date"].dt.year == y - 1).to_numpy()
            Ly, my = L[iy], m[iy]
            c = K.contrib(Ly, my)
            tk = (Ly["L"].where(my, 0.0).groupby(Ly["ticker"]).sum() / Ly.groupby("ticker").size() / 17.0).sort_values()
            rows.append({"ряд": name, "год цели": int(y), "строк": int(m.sum()), "средняя потеря строки": L.loc[m, "L"].mean(),
                         "средняя потеря прочих строк года": Ly.loc[~my, "L"].mean(), "средняя ln(RV/F)": L.loc[m, "e"].mean(),
                         "ln(RV/F) прочих строк года": Ly.loc[~my, "e"].mean(), "разность ln(RV/F)": L.loc[m, "e"].mean() - Ly.loc[~my, "e"].mean(),
                         "медиана ln(RV/F)": L.loc[m, "e"].median(), "доля строк RV<F": float((L.loc[m, "e"] < 0).mean()),
                         "М17 года d": K.m17(Ly), "вклад стыка": c, "доля потери года, %": 100 * c / K.m17(Ly),
                         "главная бумага": tk.index[-1], "её вклад": tk.iloc[-1], "вклад без неё": c - tk.iloc[-1]})
    return pd.DataFrame(rows)


def tipy(D: dict, B: dict) -> tuple:
    L = B["Ld"]
    T = K.types(L["tp"], D["S"], D["expq"])
    T["ny_pit"] = K.ny_rank(L["date"], D["S"]) > 0
    cols = ["ny_pit", "first5_of_year", "jan_legal_holiday", "between_holidays", "after_long_break", "pre_holiday", "saturday", "exp_quarter", "exp_month_3thu"]
    masks = {c: T[c].to_numpy(bool) for c in cols} | {f"dow{k}": (T["dow"] == k).to_numpy() for k in range(5)}
    rows, yr = [], []
    for c, m in masks.items():
        rows.append({"тип t⁺": c, "строк": int(m.sum()), "средняя потеря": L.loc[m, "L"].mean(), "средняя потеря прочих": L.loc[~m, "L"].mean(),
                     "средняя ln(RV/F)": L.loc[m, "e"].mean(), "ln(RV/F) прочих": L.loc[~m, "e"].mean(), "доля М17 dev, %": 100 * K.contrib(L, m) / B["m17_dev"]})
        for y in range(2017, 2022):
            iy = (L["tp"].dt.year == y).to_numpy()
            my, oy = m & iy, ~m & iy
            yr.append({"тип t⁺": c, "год t⁺": y, "строк": int(my.sum()), "ln(RV/F) − прочие": L.loc[my, "e"].mean() - L.loc[oy, "e"].mean() if my.any() else np.nan,
                       "потеря − прочие": L.loc[my, "L"].mean() - L.loc[oy, "L"].mean() if my.any() else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(yr)


def proxy(D: dict) -> pd.DataFrame:
    """Без модели: прогноз = среднее RV 22 сессий по d; ln(RV(t⁺)/прогноз) на стыке против прочих строк года d (январь 2015–2021)."""
    P = D["P"].copy()
    P["Fp"] = P.groupby("ticker")["rv"].transform(lambda s: s.rolling(22).mean())
    P = P[P["tp"].notna() & (P["y"] > 0) & P["Fp"].notna()].copy()
    P["e"], P["L"] = np.log(P["y"] / P["Fp"]), K.qlike(P["y"], P["Fp"])
    ny = K.ny_rank(P["date"], D["S"]) > 0
    rows = []
    for y in range(2015, 2022):
        m, o = ny & (P["tp"].dt.year == y).to_numpy(), ~ny & (P["date"].dt.year == y - 1).to_numpy()
        top = P[m].groupby("ticker")["L"].sum().sort_values()
        rows.append({"год цели": y, "строк": int(m.sum()), "ln(RV/прокси) стык": P.loc[m, "e"].mean(), "ln(RV/прокси) прочие": P.loc[o, "e"].mean(),
                     "разность": P.loc[m, "e"].mean() - P.loc[o, "e"].mean(), "медиана разности": P.loc[m, "e"].median() - P.loc[o, "e"].median(),
                     "потеря стык": P.loc[m, "L"].mean(), "потеря прочие": P.loc[o, "L"].mean(), "главная бумага стыка": top.index[-1],
                     "её доля потери стыка, %": 100 * top.iloc[-1] / top.sum()})
    return pd.DataFrame(rows)


def pechat(B: dict) -> pd.DataFrame:
    Pr = K.printed()
    Lp = Pr.assign(L=K.qlike(Pr["rv"], Pr["F"]), e=np.log(Pr["rv"] / Pr["F"]))
    m = B["Lt"][["date", "ticker", "rv", "tp", "L", "e"]].merge(Lp, on=["date", "ticker"], suffixes=("", "_p"), how="left", validate="one_to_one")
    tail = (m["tp"] > LAST19).to_numpy()
    LpT = m.assign(L=m["L_p"])
    rows = [{"ряд": "печатный h5 (определение Б)", "строк": len(Lp), "М17": K.m17(Lp), "строк хвоста": int(tail.sum()), "вклад хвоста": K.contrib(LpT, tail),
             "средняя потеря хвоста": m.loc[tail, "L_p"].mean(), "средняя ln(RV/F) хвоста": m.loc[tail, "e_p"].mean(),
             "ln(RV/F) прочих": m.loc[~tail, "e_p"].mean(), "max |Δ ln RV| к ряду теста": float(np.abs(np.log(m["rv"] / m["rv_p"])).max()), "М17 без хвоста": K.m17(LpT[~tail])},
            {"ряд": "GF175 заморожен", "строк": len(m), "М17": B["m17_t19"], "строк хвоста": int(tail.sum()), "вклад хвоста": B["c_tail"],
             "средняя потеря хвоста": m.loc[tail, "L"].mean(), "средняя ln(RV/F) хвоста": m.loc[tail, "e"].mean(), "ln(RV/F) прочих": m.loc[~tail, "e"].mean(),
             "max |Δ ln RV| к ряду теста": 0.0, "М17 без хвоста": K.m17(m[~tail])}]
    k = tail & (m["ticker"] == "MTLR").to_numpy()
    rows += [{"ряд": "печатный, хвост MTLR", "строк хвоста": int(k.sum()), "средняя потеря хвоста": m.loc[k, "L_p"].mean(), "средняя ln(RV/F) хвоста": m.loc[k, "e_p"].mean(),
              "вклад хвоста": K.contrib(LpT, k)},
             {"ряд": "GF175, хвост MTLR", "строк хвоста": int(k.sum()), "средняя потеря хвоста": m.loc[k, "L"].mean(), "средняя ln(RV/F) хвоста": m.loc[k, "e"].mean(),
              "вклад хвоста": K.contrib(m, k)},
             {"ряд": "печатный, хвост без MTLR", "строк хвоста": int((tail & ~k).sum()), "вклад хвоста": K.contrib(LpT, tail & ~k)},
             {"ряд": "GF175, хвост без MTLR", "строк хвоста": int((tail & ~k).sum()), "вклад хвоста": K.contrib(m, tail & ~k)}]
    by = m[tail].groupby("tp").agg(GF175_L=("L", "mean"), print_L=("L_p", "mean"), GF175_e=("e", "mean"), print_e=("e_p", "mean"))
    by.reset_index().to_csv(OUT / "PECHAT_HVOST_PO_DATAM.csv", index=False, float_format="%.6g")
    return pd.DataFrame(rows)


def _mult(B: dict, c: float, mask_fn) -> pd.DataFrame:
    """Потери теста, если прогноз строк mask_fn(кадр) умножить на c (по зёрнам)."""
    return K.losses([f.assign(G=np.where(mask_fn(f), f["F"] * c, f["F"])) for f in B["test_frames"]], "G")


def hvost(B: dict) -> tuple:
    Lt, tail = B["Lt"], B["tail"]
    T = Lt[tail]
    piv, e_piv = T.pivot(index="ticker", columns="tp", values="L"), T.pivot(index="ticker", columns="tp", values="e")
    tk = (T.groupby("ticker")["L"].sum() / Lt.groupby("ticker").size() / 17.0).sort_values(ascending=False).rename("вклад в М17")
    no = Lt.copy()
    mt = tail & (no["ticker"] == "MTLR").to_numpy()
    no.loc[mt, "L"] = Lt.loc[(~tail) & (Lt["ticker"] == "MTLR").to_numpy(), "L"].mean()
    is_tail = lambda f: (f["tp"] > LAST19).to_numpy()  # noqa: E731
    not_mtlr = lambda f: is_tail(f) & (f["ticker"] != "MTLR").to_numpy()  # noqa: E731
    Lc = [K.m17(_mult(B, c, is_tail)) for c in GRID]
    Ln = [K.m17(_mult(B, c, not_mtlr)) for c in GRID[::5]]
    i, j = int(np.argmin(Lc)), int(np.argmin(Ln))
    gain = 0.0
    for dt in sorted(T["tp"].unique()):
        gain += B["m17_t19"] - min(K.m17(_mult(B, c, lambda f, dt=dt: (f["tp"] == dt).to_numpy())) for c in GRID[::10])
    c_need = next((c for c in GRID if c >= 1 and K.m17(_mult(B, c, is_tail)) <= BAR5), np.nan)
    o = {"М17 тест": B["m17_t19"], "вклад хвоста": B["c_tail"], "М17 без хвоста (голова)": K.m17(Lt[~tail]), "нужно снять до 0,3906": B["m17_t19"] - BAR5,
         "доля MTLR во вкладе хвоста, %": 100 * tk.get("MTLR", 0) / B["c_tail"], "М17, если хвост MTLR = средней потере MTLR вне хвоста": K.m17(no),
         "оракул: лучший общий множитель хвоста": float(GRID[i]), "оракул: М17 тест": Lc[i], "оракул: снято": B["m17_t19"] - Lc[i],
         "оракул по дате цели (5 множителей): М17 тест": B["m17_t19"] - gain,
         "оракул без MTLR (16 бумаг хвоста): множитель": float(GRID[::5][j]), "оракул без MTLR: снято": B["m17_t19"] - Ln[j],
         "наименьший множитель хвоста ≥ 1 до 0,3906": float(c_need), "множитель 0,5: М17": K.m17(_mult(B, 0.5, is_tail)), "множитель 2: М17": K.m17(_mult(B, 2.0, is_tail))}
    return piv, e_piv, tk, pd.Series(o)
