"""Пункт 3: метрики dev Т3а своим кодом из сохранённых прогнозов (якоря 2017–2021, цель t⁺ <= 31.12.2021) и сверка с OCENKA_dev.csv.
QLIKE для дат прогноза > 2021 не считается: parquet читается с фильтром tdate <= 2021-12-31, якоря >= 2022 не открываются.
Год 2019 отдельной строкой не печатается (окно закрыто); внутри М17/D1 dev он входит по карточке (dev = t⁺ <= 31.12.2021)."""
import numpy as np, pandas as pd
from vt_lib import R, CELLS, panel, OWN23, EPS

TK = ["AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR"]
CUT = pd.Timestamp("2021-12-31")
ref = pd.read_csv(R / "docs/plany/xgb/tik/OCENKA_dev.csv")
P = panel(OWN23)
res, chk = [], []
for h in (1, 5, 22):
    parts = []
    for Y in range(2017, 2022):
        for t in TK:
            q = pd.read_parquet(CELLS / "T3a" / f"{t}_h{h}_{Y}.parquet", filters=[("tdate", "<=", CUT)])
            q["anchor"] = Y
            parts.append(q)
    d = pd.concat(parts, ignore_index=True)
    d["date"] = pd.to_datetime(d["date"])
    # данные: rv и tdate строки совпадают с моей панелью
    m = d.merge(P[["ticker", "date", f"y{h}", f"tp{h}"]], on=["ticker", "date"], how="left", validate="one_to_one")
    chk.append((h, len(d), int((m["rv"] != m[f"y{h}"]).sum()), int((pd.to_datetime(m["tdate"]) != m[f"tp{h}"]).sum()),
                int(d.duplicated(["ticker", "date"]).sum()), str(d["tdate"].max())[:10], int((d["date"].dt.year != d["anchor"]).sum())))
    d = d[d["rv"] > 0]
    s2 = {"exp": 0.0, "T2a": d["s2_tr"] / 2, "T2b": d["s2_val"] / 2}
    for f, add in s2.items():
        d["L_" + f] = (lambda r: r - np.log(r) - 1)(d["rv"] / np.clip(np.exp(d["yhat"].astype(float) + add), EPS, None))
        yr = d.groupby(d["date"].dt.year)["L_" + f].mean()
        T = d.groupby("ticker")["L_" + f].mean()
        res.append((h, f, "M17", T.mean()))
        res.append((h, f, "M16_bez_IRAO", T.drop("IRAO").mean()))
        res.append((h, f, "D1", yr.loc[[y for y in range(2017, 2022) if y in yr.index]].mean()))
        for t in TK:
            res.append((h, f, f"bumaga_{t}", T[t]))
        by = d.groupby([d["date"].dt.year, "ticker"])["L_" + f].mean().groupby(level=0).mean()
        for y in (2017, 2018, 2020, 2021):
            res.append((h, f, f"god_{y}", by[y]))
R_ = pd.DataFrame(res, columns=["h", "forma", "metrika", "moe"])
j = ref[ref["stupen"] == "T3a"].merge(R_, left_on=["h", "forma", "metrika"], right_on=["h", "forma", "metrika"], how="outer", indicator=True)
j["raz"] = (j["znachenie"] - j["moe"]).abs()
print("строки: только в OCENKA", int((j["_merge"] == "left_only").sum()), "только у меня", int((j["_merge"] == "right_only").sum()),
      "обе", int((j["_merge"] == "both").sum()))
print("max |разница|:", j["raz"].max(), "\n", j.sort_values("raz", ascending=False).head(3)[["h", "forma", "metrika", "znachenie", "moe", "raz"]].to_string())
print("проверка строк (h, n, rv!=панель, tdate!=панель, дубли, max tdate, год даты != якорь):")
for c in chk:
    print(c)
print(R_[R_["metrika"].isin(["M17", "M16_bez_IRAO", "D1"])].round(4).to_string(index=False))
j.to_csv("VT_METRIKI.csv", index=False)
