"""VERIFY_J10, часть 3: PIT, мутанты, Д4, select.accepted (G8–G11). Нужен _ser.pkl из vj1.py."""
import json
import math
import pickle

import numpy as np
import pandas as pd
from scipy import stats as sps

from vlib import *

SER = pickle.load(open("_ser.pkl", "rb"))
RAW = raw_file()
log = []
out = {}


def pr(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


# ---- A. полная статистика (45) для full: воспроизведение p автора ----
def dm45(L, h):
    n = L.groupby("ticker")["a"].transform("size").to_numpy(float)
    D = pd.Series((L["b"] - L["a"]).to_numpy() / (17 * n), index=L["date"].to_numpy()).groupby(level=0).sum().sort_index().to_numpy()
    T = len(D)
    lag = h - 1 + math.ceil(4 * (T / 100.0) ** (2.0 / 9.0))
    xc = D - D.mean()
    v = float(xc @ xc) / T
    for k in range(1, lag + 1):
        v += 2.0 * (1.0 - k / (lag + 1.0)) * float(xc[k:] @ xc[:-k]) / T
    dm = D.mean() / math.sqrt(v / T)
    hln = math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return float(sps.t.sf(dm * hln, T - 1)), lag, T


fa = pd.read_csv(R / "docs/otchety/gl3v/T1/C10/full_simp_rows.csv").set_index("cand")
pr("=== A. p DM по (45) (лаг h−1+⌈4(T/100)^(2/9)⌉, HLN, Стьюдент T−1) на full ===")
for v, kl, h, bk in [("J1a", "KL0", 22, ("B0", "KL0")), ("J1b", "KL0", 22, ("B0", "KL0")), ("E1", "KL1", 5, ("B0", "KL1"))]:
    L = common_L({"a": SER[(v, kl, "full", h)], "b": SER[(bk[0], bk[1], "full", h)]}, "full")
    p, lag, T = dm45(L, h)
    pr(f"  {v} full: p по (45) {p:.6f} (автор {fa.loc[v, 'dm_p1']:.6f}), лаг {lag}, T {T}")
    out[f"dm45_{v}"] = {"mine": p, "author": float(fa.loc[v, "dm_p1"])}
pr("  (в vj2 p считался по лагу max(h−1,1) правила (24) и даёт 0.064/0.073/0.065 — другая статистика, не расхождение рядов)")

# ---- B. PIT признаков: возмущение данных ----
pr("")
pr("=== B. PIT признаков (full-панель): возмущение строк с даты d* не меняет признаки на датах < d* ===")
rng = np.random.default_rng(20261130)
dfF = load("full", RAW)
F0 = feats(dfF)


def perturb(df, lo, hi=None):
    d2 = df.copy()
    m = (d2["date"] >= lo) & (d2["date"] <= (hi if hi is not None else pd.Timestamp("2100-01-01")))
    f = np.exp(0.7 * rng.standard_normal(int(m.sum())))
    d2.loc[m, "rv"] = d2.loc[m, "rv"].where(d2.loc[m, "rv"] > 0, 1e-4) * f
    for c in JB:
        d2.loc[m, c] = d2.loc[m, c] * np.exp(0.7 * rng.standard_normal(int(m.sum()))) + 1e-6
    return d2


def feat_diff(F1, F2, mask_past):
    cols = [c for c in F1.columns if c != "ok"]
    return float(np.nanmax(np.abs(F1.loc[mask_past, cols].to_numpy() - F2.loc[mask_past, cols].to_numpy())))


for mode in ("honest", "forward", "whole"):
    Fm = feats(dfF, js_mode=mode)
    d_star = pd.Timestamp("2019-06-03")
    d2 = perturb(dfF, d_star)
    Fm2 = feats(d2, js_mode=mode)
    past = (dfF["date"] < d_star).to_numpy()
    dp = feat_diff(Fm, Fm2, past)
    win = ((dfF["date"] >= d_star) & (dfF["date"] <= d_star + pd.Timedelta(days=60))).to_numpy()
    dw = feat_diff(Fm, Fm2, win)
    # возмущение одного дня
    d1 = pd.Timestamp("2019-06-03")
    d3 = dfF.copy()
    mm = d3["date"] == d1
    d3.loc[mm, "rv"] = d3.loc[mm, "rv"] * 3.0
    d3.loc[mm, JB] = d3.loc[mm, JB].to_numpy() * 3.0 + 1e-6
    Fm3 = feats(d3, js_mode=mode)
    dp1 = feat_diff(Fm, Fm3, past)
    ch = np.where(~np.isclose(Fm["js22"].to_numpy(), Fm3["js22"].to_numpy(), rtol=0, atol=1e-15))[0]
    dts = pd.Series(dfF["date"].to_numpy()[ch])
    rng_d = f"{dts.min().date()}…{dts.max().date()}" if len(dts) else "—"
    pr(f"  js_mode={mode}: порча с {d_star.date()}: max|ΔF| на датах < d* = {dp:.3e}; на 60 днях после = {dw:.3e}; порча одного дня {d1.date()}: на датах < d* = {dp1:.3e}; js22 меняется на датах {rng_d}")
    out[f"pit_feat_{mode}"] = {"past_all_after": dp, "after": dw, "past_single_day": dp1, "js22_changed_range": rng_d}

# ---- C. PIT прогнозов ----
pr("")
pr("=== C. PIT прогнозов (full-панель, J1a/J1b h22, E1 h5) ===")


def cmpf(a, b, mask):
    m = a.merge(b, on=["date", "ticker"], suffixes=("", "_2"))
    m = m[mask(m)]
    return float(np.abs(m["lnf"] - m["lnf_2"]).max()) if len(m) else float("nan"), len(m)


def both(variant, h, d2):
    return forecast(dfF, variant, h, "full", F=F0), forecast(d2, variant, h, "full")


dA = perturb(dfF, pd.Timestamp("2020-01-01"))
dB = perturb(dfF, pd.Timestamp("2019-03-01"), pd.Timestamp("2019-12-31"))
for v, h in (("J1a", 22), ("J1b", 22), ("E1", 5)):
    a, b = both(v, h, dA)
    d_old, n_old = cmpf(a, b, lambda m: m["date"] < pd.Timestamp("2020-01-01"))
    d_new, _ = cmpf(a, b, lambda m: m["date"] >= pd.Timestamp("2020-01-01"))
    a2, b2 = both(v, h, dB)
    d_mid, n_mid = cmpf(a2, b2, lambda m: (m["date"] >= pd.Timestamp("2020-03-02")) & (m["date"] < pd.Timestamp("2021-01-01")))
    d_pos, _ = cmpf(a2, b2, lambda m: m["date"] >= pd.Timestamp("2021-01-01"))
    mt = a[a["step"] == 2020]["max_tp_train"].iloc[0]
    pr(f"  {v} h{h}: порча с 2020-01-01 → прогнозы 2017–2019: Δ {d_old:.1e} ({n_old} строк), прогнозы с 2020 (контроль): Δ {d_new:.3e}; "
       f"порча 2019-03-01…2019-12-31 → прогнозы 2020-03-02…2020-12-31: Δ {d_mid:.1e} ({n_mid} строк), прогнозы 2021 (контроль): Δ {d_pos:.3e}; max t⁺ обучения шага 2020: {pd.Timestamp(mt).date()}")
    out[f"pit_fc_{v}"] = {"old": d_old, "new_control": d_new, "mid": d_mid, "mid_control": d_pos, "max_tp_train_2020": str(pd.Timestamp(mt).date())}

# ---- D. мутанты ----
pr("")
pr("=== D. мутанты (dev, против ряда автора): ln F и М17 ===")
dfD = load("dev", RAW)
FD = feats(dfD)
auth = {"J1b": read_author("T1/T1c10.J1b.KL0.dev.h22.parquet"), "J1a": read_author("T1/T1c10.J1a.KL0.dev.h22.parquet"), "E1": read_author("T1/T1c10.E1.KL0.dev.h5.parquet")}
B0 = SER[("B0", "KL0", "dev", 22)]
B5 = SER[("B0", "KL1", "dev", 5)]


def report(name, fr, v, h, base):
    a = auth[v]
    m = fr.merge(a[["date", "ticker", "f"]].rename(columns={"f": "fa"}), on=["date", "ticker"])
    d = float(np.abs(np.log(m["f"]) - np.log(m["fa"])).max())
    L = common_L({"a": fr, "b": base}, "dev")
    loss = 100 * (m17(L, "a") / m17(L, "b") - 1)
    pr(f"  {name}: max|ΔlnF| против автора {d:.3e}; М17 {m17(L, 'a'):.6f}; потеря против базы {loss:+.4f} %")
    out[f"mut_{name}"] = {"dlnF": d, "m17": m17(L, "a"), "loss": loss}


report("честный J1b", forecast(dfD, "J1b", 22, "dev", F=FD), "J1b", 22, B0)
report("J1b: окно ΣJ/ΣRV на [t, t+21] (с будущим)", forecast(dfD, "J1b", 22, "dev", F=feats(dfD, js_mode="forward")), "J1b", 22, B0)
report("J1b: ΣJ/ΣRV по всей выборке бумаги", forecast(dfD, "J1b", 22, "dev", F=feats(dfD, js_mode="whole")), "J1b", 22, B0)
y22, _ = targets(dfD, 22)
okD = FD["ok"].to_numpy() & np.isfinite(y22)
yrD = dfD["date"].dt.year.to_numpy()
report("J1b: обучение с годом Y−1 (год t < Y)", forecast(dfD, "J1b", 22, "dev", F=FD, train_hook=lambda tr, Y, yr, tp: np.where(okD & (yrD < Y))[0]), "J1b", 22, B0)
report("J1b: обучение с годом Y (цели теста в обучении)", forecast(dfD, "J1b", 22, "dev", F=FD, train_hook=lambda tr, Y, yr, tp: np.where(okD & (yrD <= Y))[0]), "J1b", 22, B0)
y5, _ = targets(dfD, 5)
ok5 = FD["ok"].to_numpy() & np.isfinite(y5)
report("E1: обучение с годом Y (цели теста в обучении)", forecast(dfD, "E1", 5, "dev", F=FD, train_hook=lambda tr, Y, yr, tp: np.where(ok5 & (yrD <= Y))[0]), "E1", 5, B5)

# ---- E. Д4 ----
pr("")
pr("=== E. Д4: RV ≤ 0 (full; на dev строк нет) ===")
bad = RAW[RAW["rv"] <= 0][["ticker", "date", "rv", "jump"]]
pr("  строки rv ≤ 0 в источнике: " + "; ".join(f"{r.ticker} {r.date.date()} ({r.date.day_name()})" for r in bad.itertuples()))
for v, h, base_key in (("J1a", 22, ("B0", "KL0")), ("J1b", 22, ("B0", "KL0")), ("B0", 22, None), ("E1", 5, None)):
    a = SER[(v, "KL0", "full", h)]
    Fn = feats(dfF, subst=False)
    b = forecast(dfF, v, h, "full", F=Fn)
    m = a.merge(b, on=["date", "ticker"], suffixes=("", "_n"))
    dl = np.abs(m["lnf"] - m["lnf_n"])
    L = common_L({"a": a, "b": b}, "full")
    pr(f"  {v} h{h}: без подстановки меняется {(dl > 1e-12).sum()} из {len(m)} прогнозов, max|ΔlnF| {dl.max():.3e}, первая дата {m.loc[dl > 1e-12, 'date'].min().date() if (dl > 1e-12).any() else '—'}; "
       f"М17 full с подстановкой {m17(L, 'a'):.8f}, без {m17(L, 'b'):.8f}")
    out[f"d4_{v}"] = {"n_changed": int((dl > 1e-12).sum()), "max_dlnF": float(dl.max()), "m17_subst": m17(L, "a"), "m17_raw": m17(L, "b")}
# цели y = 0 в обучении шагов <= 2025?
yF22, tpF = targets(dfF, 22)
zero_t = dfF.loc[yF22 == 0, ["date", "ticker"]]
pr(f"  пар с целью y = 0 (h22): {len(zero_t)}; даты t: " + ", ".join(str(x.date()) for x in zero_t["date"]) + "; в обучении шагов ≤ 2025 (год t < Y−1 ≤ 2024): " + str(int((zero_t["date"].dt.year < 2024).sum())))

# ---- F. select.accepted ----
pr("")
pr("=== F. select.accepted ===")
v = pd.read_csv(R / "docs/otchety/gl3v/T1/C10/dev_variants.csv")
naive = [r["variant"] for _, r in v.iterrows() if r["accepted"]]
good = [r["variant"] for _, r in v.iterrows() if str(r["accepted"]) == "True"]
dec = json.load(open(R / "docs/otchety/gl3v/T1/C10/decision.json"))
pr(f"  как в c10_run.py:114 (truthiness): {naive}; в decision.json: {dec['select']['accepted']}; по значению True: {good}")
SEL = ("RS1", "Q1", "RSQ")
todo_now = [x for x in SEL if x in dec["select"]["accepted"]]
todo_fix = [x for x in SEL if x in good]
pr(f"  потребитель c10_full.todo: берёт {todo_now}; при исправленном поле: {todo_fix}; → full-расчёты совпадают: {todo_now == todo_fix}")
out["accepted"] = {"naive": naive, "json": dec["select"]["accepted"], "true_only": good, "todo_now": todo_now, "todo_fix": todo_fix}

json.dump(out, open("vj3_res.json", "w"), indent=1, default=lambda x: float(x) if isinstance(x, np.floating) else str(x))
open("vj3_log.txt", "w").write("\n".join(log))
