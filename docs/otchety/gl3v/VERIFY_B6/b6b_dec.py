"""VERIFY_B6 (Р7-VB6b): М17 dev и full, потеря и граница (42), КЛ (24) на собственном ряде, роли (92) — три версии, актуальные имена файлов (T3S3 после переименования).
Новая версия `b6_dec.py`: те же расчёты и та же библиотека проверяющего Р5-VERS (`vlib`, `vsel`, `vboot`); модули авторов не импортируются. Отличие — только пути T3S3 (`T3S3.h5.S1.h5.s42`, `T3S3.h5.S1.full.h5.s42`)
и вывод в `*_b6b.csv`. В конце — сверка с таблицами 29.11 (`dec_b6.csv`, `full_b6.csv`, `years_b6.csv`) и с числами (119).

Запуск: PYTHONPATH=<корень> python3 -W ignore b6b_dec.py → dec_b6b.csv, full_b6b.csv, years_b6b.csv, cal_b6b.csv, diff_b6b.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/VERIFY_R5S"))
import vboot as B  # noqa: E402
import vlib as V  # noqa: E402
import vsel as S  # noqa: E402

V.ROOT = str(ROOT) + "/"
V.RG = V.ROOT + "data/regen/gl3v/"
warnings.filterwarnings("ignore")
np.seterr(all="ignore")
RD = lambda p: pd.read_parquet(V.RG + p)  # noqa: E731


def fr(df, h, rv, f):
    return V.frame(df, h, rv=rv, f=f)


def cases():
    seeds = (42, 43, 44)
    yield dict(name="XGB h22 Kc", h=22, base_kl_author="KL0", cand_kl_author="KL0",
               base=[fr(RD(f"U/T2S2/K3_h22_s{s}.parquet"), 22, "y", "F") for s in seeds], cand=[fr(RD("U/T2S4/Kc_h22_s42.parquet"), 22, "y", "F")],
               auth=dict(m17_dev=0.5349, base_dev=0.5358, loss=-0.169, up=0.101, full=1.0532, base_full=1.0494, years_ok=2, tick_ok=11))
    yield dict(name="XGB h1 S1", h=1, base_kl_author="KL2", cand_kl_author="KL1",
               base=[fr(RD(f"T2/T2-FULL_h1_s{s}.parquet"), 1, "y", "F") for s in seeds],
               cand=[fr(pd.concat([RD("U/T2S3/S1_h1_dev_s42.parquet"), RD("U/T2S3/S1_h1_add_s42.parquet")], ignore_index=True), 1, "y", "F")],
               auth=dict(m17_dev=0.2804, base_dev=0.2850, loss=-1.611, up=0.267, full=0.3643, base_full=0.3751, years_ok=3, tick_ok=14))
    yield dict(name="LGBM h5 S1", h=5, base_kl_author="KL1", cand_kl_author="KL1",
               base=[fr(pd.concat([RD(f"T3/T3S2.R2.h5.s{s}.parquet"), RD(f"T3/T3S2.R2.full.h5.s{s}.parquet")], ignore_index=True), 5, "rv", "f") for s in seeds],
               cand=[fr(pd.concat([RD("T3/T3S3.h5.S1.h5.s42.parquet"), RD("T3/T3S3.h5.S1.full.h5.s42.parquet")], ignore_index=True), 5, "rv", "f")],
               auth=dict(m17_dev=0.3681, base_dev=0.3680, loss=0.032, up=0.147, full=0.6335, base_full=0.6357, years_ok=3, tick_ok=8))


dec, full, yrs, cal = [], [], [], []
for c in cases():
    h, a = c["h"], c["auth"]
    sb, sc = S.select(c["base"], h), S.select(c["cand"], h)
    bfin, cfin = S.final_frames(c["base"], sb["pick"]), S.final_frames(c["cand"], sc["pick"])
    for who, sel in (("база", sb), ("кандидат", sc)):
        for v, r in sel["rows"].items():
            cal.append({"объект": c["name"], "ряд": who, "вариант": v, **{k: r[k] for k in ("M17", "rel", "yb", "p1", "acc")}})
    L = V.pair(cfin, bfin, h, "dev")
    d = B.decision(L, h)
    q = L.groupby("ticker")[["a", "b"]].mean()
    ty = int((q["a"] <= q["b"]).sum())
    yy = [int(L[L["year"] == y].groupby("ticker")["a"].mean().mean() <= L[L["year"] == y].groupby("ticker")["b"].mean().mean()) for y in range(2017, 2022)]
    dec.append({"объект": c["name"], "КЛ_база_моя": sb["pick"], "КЛ_база_авт": c["base_kl_author"], "КЛ_кандидат_моя": sc["pick"], "КЛ_кандидат_авт": c["cand_kl_author"],
                "М17_dev_кандидат": V.m17(L, "a"), "М17_dev_база": V.m17(L, "b"), "потеря_%": d["loss"], "верх_replica_%": d["up_replica"], "верх_own_5xB2000_%": d["up_own_mean"],
                "σMC": d["up_own_sd"], "верх_own_B20000_%": d["up_own_big"], "(а)": d["loss"] <= 0.5, "(б)_replica": d["up_replica"] <= 1.0, "(б)_own20000": d["up_own_big"] <= 1.0,
                "лет_не_хуже_из5": sum(yy), "бумаг_не_хуже_из17": ty, "строк": len(L),
                "авт_М17_dev": a["m17_dev"], "авт_база_dev": a["base_dev"], "авт_потеря": a["loss"], "авт_верх": a["up"], "авт_лет": a["years_ok"], "авт_бумаг": a["tick_ok"]})
    print(dec[-1], flush=True)
    Lf = V.pair(cfin, bfin, h, "full")
    full.append({"объект": c["name"], "М17_full_кандидат": V.m17(Lf, "a"), "М17_full_база": V.m17(Lf, "b"), "кандидат_без_HYDR": V.m17(Lf, "a", drop=("HYDR",)),
                 "база_без_HYDR": V.m17(Lf, "b", drop=("HYDR",)), "строк": len(Lf), "авт_full_кандидат": a["full"], "авт_full_база": a["base_full"]})
    for y in range(2017, 2026):
        yrs.append({"объект": c["name"], "год": y, "кандидат": V.m17(Lf, "a", years=[y]), "база": V.m17(Lf, "b", years=[y])})
D, F, Y, C = pd.DataFrame(dec), pd.DataFrame(full), pd.DataFrame(yrs), pd.DataFrame(cal)
D.to_csv(OUT / "dec_b6b.csv", index=False)
F.to_csv(OUT / "full_b6b.csv", index=False)
Y.to_csv(OUT / "years_b6b.csv", index=False)
C.to_csv(OUT / "cal_b6b.csv", index=False)

# сверка с таблицами 29.11 (прежние файлы только читаются) и с числами (119)
dif = []
for new, old, key in ((D, "dec_b6.csv", ["объект"]), (F, "full_b6.csv", ["объект"]), (Y, "years_b6.csv", ["объект", "год"]), (C, "cal_b6.csv", ["объект", "ряд", "вариант"])):
    o = pd.read_csv(OUT / old)
    m = new.merge(o, on=key, suffixes=("_new", "_old"), validate="one_to_one")
    for col in new.columns:
        if col in key or f"{col}_old" not in m.columns:
            continue
        x, z = m[f"{col}_new"], m[f"{col}_old"]
        if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x):
            dif.append({"таблица": old, "столбец": col, "строк": len(m), "макс_разн": float(np.nanmax(np.abs(x.astype(float) - z.astype(float)))), "равны_1e-12": bool(np.allclose(x.astype(float), z.astype(float), rtol=0, atol=1e-12, equal_nan=True))})
        else:
            dif.append({"таблица": old, "столбец": col, "строк": len(m), "макс_разн": np.nan, "равны_1e-12": bool((x.astype(str) == z.astype(str)).all())})
DF = pd.DataFrame(dif)
DF.to_csv(OUT / "diff_b6b.csv", index=False)
print(D.round(4).T.to_string())
print(F.round(4).to_string())
print("столбцов сверено:", len(DF), "равны прежним 29.11:", int(DF["равны_1e-12"].sum()))
print(DF[~DF["равны_1e-12"]].to_string())
