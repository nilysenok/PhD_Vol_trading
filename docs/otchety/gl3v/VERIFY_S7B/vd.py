"""VERIFY_S7B (G8, G10, G11): решение (42), КЛ (24) на собственном ряде, М17 dev/full, годы и бумаги для принятых версий бустингов — по МОИМ рядам (переобучены в vx1/vx2/vl1).
Библиотека проверяющего Р5-VERS (`vlib`, `vsel`, `vboot`) используется как вход; модули авторов не импортируются.
Запуск: PYTHONPATH=<корень> python3 -W ignore vd.py -> dec_s7b.csv, full_s7b.csv, years_s7b.csv, cal_s7b.csv"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/VERIFY_R5S"))
import vboot as B  # noqa: E402
import vlib as V  # noqa: E402
import vsel as S  # noqa: E402

V.ROOT = str(ROOT) + "/"
V.RG = V.ROOT + "data/regen/gl3v/"
warnings.filterwarnings("ignore")
np.seterr(all="ignore")
RD = lambda p: pd.read_parquet(V.RG + p)  # noqa: E731
MX = lambda tag: pd.read_parquet(HERE / f"mine_{tag}.parquet")  # noqa: E731


def fr(df, h, rv, f):
    return V.frame(df, h, rv=rv, f=f)


SEEDS = (42, 43, 44)


def cases():
    yield dict(name="XGB h1 S1 (T2S5.S1) против базы решений G120", h=1, base_kl_author="KL1", cand_kl_author="KL1",
               base=[fr(MX(f"x1_G120_s{s}"), 1, "y", "F") for s in SEEDS], cand=[fr(MX("x1_D4_s42"), 1, "y", "F")],
               auth=dict(m17_dev=0.2792, base_dev=0.2808, loss=-0.583, up=0.404, full=0.3695, base_full=0.3672, years_ok=4, tick_ok=12))
    yield dict(name="XGB h1 S1 против действующей рекомендованной T2S3.S1 (зерно 42)", h=1, base_kl_author="KL1", cand_kl_author="KL1",
               base=[fr(MX("x1_G120_s42"), 1, "y", "F")], cand=[fr(MX("x1_D4_s42"), 1, "y", "F")],
               auth=dict(m17_dev=0.2792, base_dev=0.2804, loss=-0.450, up=0.325, full=0.3695, base_full=0.3643, years_ok=-1, tick_ok=-1))
    yield dict(name="XGB h5 K2 (T2S5.K2) против базы решений D1", h=5, base_kl_author="KL1", cand_kl_author="KL1",
               base=[fr(MX(f"x2_D1_s{s}"), 5, "y", "F") for s in SEEDS], cand=[fr(MX(f"x2_K2_s{s}"), 5, "y", "F") for s in SEEDS],
               auth=dict(m17_dev=0.3789, base_dev=0.3774, loss=0.399, up=0.877, full=0.6258, base_full=0.6239, years_ok=1, tick_ok=7))
    yield dict(name="XGB h5 S1 (одно зерно 42 на K2; по карточке не принята)", h=5, base_kl_author="KL1", cand_kl_author="KL1",
               base=[fr(MX(f"x2_D1_s{s}"), 5, "y", "F") for s in SEEDS], cand=[fr(MX("x2_K2_s42"), 5, "y", "F")],
               auth=dict(m17_dev=0.3792, base_dev=0.3774, loss=0.468, up=1.056, full=np.nan, base_full=0.6239, years_ok=1, tick_ok=7))
    yield dict(name="LightGBM h5 S1 (T3S4.h5.S1) против базы решений R2", h=5, base_kl_author="KL1", cand_kl_author="KL1",
               base=[fr(MX(f"l1_R2_s{s}"), 5, "rv", "f") for s in SEEDS], cand=[fr(MX("l1_S1_s42"), 5, "rv", "f")],
               auth=dict(m17_dev=0.3685, base_dev=0.3680, loss=0.130, up=0.826, full=0.6280, base_full=0.6357, years_ok=3, tick_ok=9))
    yield dict(name="LightGBM h5 K2 (T3S4.h5.K2, 3 зерна, та же конфигурация)", h=5, base_kl_author="KL1", cand_kl_author="KL1",
               base=[fr(MX(f"l1_R2_s{s}"), 5, "rv", "f") for s in SEEDS], cand=[fr(MX(f"l1_S1_s{s}"), 5, "rv", "f") for s in SEEDS],
               auth=dict(m17_dev=0.3683, base_dev=0.3680, loss=0.085, up=0.786, full=0.6261, base_full=0.6357, years_ok=2, tick_ok=10))
    yield dict(name="LightGBM h5 S1 против действующей рекомендованной T3S3.h5.S1 (зерно 42)", h=5, base_kl_author="KL1", cand_kl_author="KL1",
               base=[fr(pd.concat([RD("T3/T3S3.h5.S1.h5.s42.parquet"), RD("T3/T3S3.h5.S1.full.h5.s42.parquet")], ignore_index=True), 5, "rv", "f")], cand=[fr(MX("l1_S1_s42"), 5, "rv", "f")],
               auth=dict(m17_dev=0.3685, base_dev=0.3681, loss=0.098, up=0.862, full=0.6280, base_full=0.6335, years_ok=-1, tick_ok=-1))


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
D.to_csv(HERE / "dec_s7b.csv", index=False)
F.to_csv(HERE / "full_s7b.csv", index=False)
Y.to_csv(HERE / "years_s7b.csv", index=False)
C.to_csv(HERE / "cal_s7b.csv", index=False)
pd.set_option("display.width", 250)
print(D.round(4).T.to_string())
print(F.round(4).to_string())
