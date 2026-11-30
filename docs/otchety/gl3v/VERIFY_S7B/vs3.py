"""VERIFY_S7B, часть 3 (G2): PIT HAR-J h5 (группы бумаг по обучающим парам якоря, КЛ1 по закрытым парам), мутанты, состав групп по якорям, окно данных.
Запуск: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore vs3.py"""
import json
import pickle

import numpy as np
import pandas as pd

from slib import *  # noqa: F401,F403

SER = pickle.load(open("_ser_s7.pkl", "rb"))
RAW = raw_file()
log, out = [], {}
rng = np.random.default_rng(20261130)


def pr(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


def perturb(df, lo):
    d2 = df.copy()
    m = d2["date"] >= lo
    n = int(m.sum())
    d2.loc[m, "rv"] = d2.loc[m, "rv"].where(d2.loc[m, "rv"] > 0, 1e-4) * np.exp(0.7 * rng.standard_normal(n))
    for c in JB:
        d2.loc[m, c] = d2.loc[m, c] * np.exp(0.7 * rng.standard_normal(n)) + 1e-6
    return d2


def build(df, name):
    F = feats(df)
    dn, het, ng = {"E2": ("E2", "fe", 0), "P6": ("E1", "grp", 6), "Z.E2P6": ("E2", "grp", 6), "E1": ("E1", "fe", 0)}[name]
    return forecast2(df, F, design_of(F, df, dn), 5, "full", het=het, ng=ng, k=1)


dfF = load("full", RAW)
pr("=== A. окно данных: максимум даты чтения ===")
pr(f"  фильтр чтения date <= 2026-02-27; последняя дата панели full {dfF['date'].max().date()}; строк {len(dfF)}; (данные >= 2026-03-02 в файле отсутствуют)")
out["last_date"] = str(dfF["date"].max().date())

pr("")
pr("=== B. состав групп по якорям (Z.E2P6 и P6): только обучающие пары якоря ===")
hon = {nm: build(dfF, nm) for nm in ("Z.E2P6", "P6", "E2")}
for nm in ("Z.E2P6", "P6"):
    g = hon[nm].attrs["groups"]
    prev = None
    n_changes = 0
    for A in sorted(g):
        comp = [",".join(g[A][i]) for i in range(6)]
        ch = (prev is not None and comp != prev)
        n_changes += int(ch)
        pr(f"  {nm} якорь {A}: " + " | ".join(comp) + ("  [состав изменился]" if ch else ""))
        prev = comp
    out[f"groups_{nm}"] = {int(A): {int(i): v for i, v in g[A].items()} for A in g}
    out[f"group_changes_{nm}"] = n_changes
    pr(f"  {nm}: смен состава между якорями: {n_changes} из {len(g) - 1}")
mx = hon["Z.E2P6"]["max_tp_train"].max()
pr(f"  max t⁺ обучения по шагам Z.E2P6: {mx.date()} (обучение шага 2025 — год t < 2024)")

pr("")
pr("=== C. PIT: порча rv и скачков с 2020-01-01 не меняет состав групп якорей <= 2020 и прогнозы шагов <= 2019; контроль: прогнозы 2020+ меняются ===")
dfP = perturb(dfF, pd.Timestamp("2020-01-01"))
for nm in ("Z.E2P6", "P6", "E2"):
    a, b = hon[nm], build(dfP, nm)
    m = a.merge(b, on=["date", "ticker"], suffixes=("", "_2"))
    old = m["date"] < pd.Timestamp("2020-01-01")
    d_old = float(np.abs(m.loc[old, "lnf"] - m.loc[old, "lnf_2"]).max())
    d_new = float(np.abs(m.loc[~old, "lnf"] - m.loc[~old, "lnf_2"]).max())
    ga, gb = a.attrs["groups"], b.attrs["groups"]
    same_g = all(ga[A] == gb[A] for A in ga if A <= 2020) if ga else None
    diff_g = [A for A in ga if A > 2020 and ga[A] != gb[A]] if ga else None
    # КЛ1: строки с датой до 2020-01-01 не должны зависеть от порчи
    ka, kb = calibrated(a, "KL1"), calibrated(b, "KL1")
    mk = ka.merge(kb, on=["date", "ticker"], suffixes=("", "_2"))
    oldk = mk["date"] < pd.Timestamp("2020-01-01")
    dk_old = float(np.abs(np.log(mk.loc[oldk, "f"]) - np.log(mk.loc[oldk, "f_2"])).max())
    pr(f"  {nm}: шаги <= 2019: Δ ln F (КЛ0) = {d_old:.1e} ({int(old.sum())} строк); контроль 2020+: {d_new:.3f}; состав групп якорей <= 2020 тот же: {same_g}; изменился у якорей > 2020: {diff_g}; "
       f"КЛ1 на датах < 2020-01-01: Δ ln F = {dk_old:.1e}")
    out[f"pit_{nm}"] = {"d_old": d_old, "d_new": d_new, "groups_same_le2020": same_g, "groups_changed_after": diff_g, "kl1_old": dk_old}

pr("")
pr("=== D. мутанты (расхождение с рядом автора по ln F, full, КЛ1; должны быть > 1e-6) ===")
AU = {nm: read_author(f"T1/T1S7.h5.{nm}.KL1.full.parquet") for nm in ("Z.E2P6", "P6", "E2")}


def md(mine, auth):
    m = mine.merge(auth.rename(columns={"f": "fa"})[["date", "ticker", "fa"]], on=["date", "ticker"])
    return float(np.abs(np.log(m["f"]) - np.log(m["fa"])).max()), len(m)


F = feats(dfF)
for nm, (dn, ng) in (("Z.E2P6", ("E2", 6)), ("P6", ("E1", 6))):
    X = design_of(F, dfF, dn)
    # 1) группы по всей выборке
    mu = forecast2(dfF, F, X, 5, "full", het="grp", ng=ng, k=1, group_mode="whole")
    d1, n1 = md(calibrated(mu, "KL1"), AU[nm])
    # 2) обучение включает год A−1 (один лишний год) и год A (цели года теста)
    mu2 = forecast2(dfF, F, X, 5, "full", het="grp", ng=ng, k=1, train_hook=lambda tr, A, yr, tp: np.where(np.isin(np.arange(len(yr)), tr) | ((yr == A - 1) & F["ok"].to_numpy() & np.isfinite(targets(dfF, 5)[0])))[0])
    d2, _ = md(calibrated(mu2, "KL1"), AU[nm])
    mu3 = forecast2(dfF, F, X, 5, "full", het="grp", ng=ng, k=1, train_hook=lambda tr, A, yr, tp: np.where(np.isin(np.arange(len(yr)), tr) | (((yr == A - 1) | (yr == A)) & F["ok"].to_numpy() & np.isfinite(targets(dfF, 5)[0])))[0])
    d3, _ = md(calibrated(mu3, "KL1"), AU[nm])
    # 3) КЛ1 по датам (t⁺ заменён датой d: в оценку входят пары с неизвестной целью)
    hn = hon[nm]
    d4, _ = md(calibrated(hn.assign(tp=hn["date"]), "KL1"), AU[nm])
    # 4) позитивный контроль: честный расчёт против автора
    d0, _ = md(calibrated(hn, "KL1"), AU[nm])
    pr(f"  {nm}: честный {d0:.1e}; группы по всей выборке {d1:.3e}; обучение + год A−1 {d2:.3e}; обучение + годы A−1 и A {d3:.3e}; КЛ1 по датам вместо t⁺ {d4:.3e}")
    out[f"mut_{nm}"] = {"honest": d0, "groups_whole": d1, "train_plus_Am1": d2, "train_plus_Am1_A": d3, "kl1_by_date": d4}
    gw = mu.attrs["groups"]
    gh = hon[nm].attrs["groups"]
    pr(f"     якорей, где состав при «всей выборке» отличается от честного: {sum(gw[A] != gh[A] for A in gh)} из {len(gh)}")
    out[f"mut_{nm}"]["anchors_group_diff"] = int(sum(gw[A] != gh[A] for A in gh))

pr("")
pr("=== E. h1 full: 442 строки только у автора ===")
a = read_author("T1/T1s5.Z.K1E1.KL0.full.h1.parquet")
m = a.merge(SER[("BASE", "KL0", "full", 1)][["date", "ticker"]], on=["date", "ticker"], how="left", indicator=True)
ex = m[m["_merge"] == "left_only"]
pr(f"  строк только у автора: {len(ex)}, даты {ex['date'].min().date()}…{ex['date'].max().date()} (вне окна оценки 2017–2025; шаг 2026 до 02.02.2026)")
out["h1_only_author"] = {"n": int(len(ex)), "min": str(ex["date"].min().date()), "max": str(ex["date"].max().date())}
json.dump(out, open("vs3_res.json", "w"), indent=1, default=lambda x: float(x) if isinstance(x, (np.floating,)) else (bool(x) if isinstance(x, np.bool_) else str(x)))
open("vs3_log.txt", "w").write("\n".join(log))
