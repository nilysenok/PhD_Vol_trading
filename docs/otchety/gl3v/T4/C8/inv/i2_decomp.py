"""INV_P22, шаг 2 (только чтение): независимая формула P22 по снимкам RFit и разложение ln A = clip(w·ℓ) − ln mean_T e^{w·ℓ}.
1) Пересборка ln F_P22 из w месяца (RFit), пула t⁺ < D по бумаге и формулы оператора S (без `s_op`): совпадение с записанным рядом (гипотезы 5, 8).
2) a_i: сокращаются в S (константа по бумаге внутри clip и ln mean e^h) — проверка числом (гипотеза 2).
3) Вклад уровня S (−ln mean_T e^{wℓ}) и обрезки по месяцам; февраль 2020.
4) Контроли без S по записанным w: ln F = ln L + w·ℓ (S ≡ 1, без a_i); только уровень; только обрезка.
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C8/inv/i2_decomp.py [h]  (h = 22 по умолчанию; 1 — HH, 5 — ANC-L)"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import i0_load as L0  # noqa: E402
from models_v2.gl3v.t4c7 import walk as W  # noqa: E402

H = int(sys.argv[1]) if len(sys.argv) > 1 else 22
u = L0.unit(H)
c = L0.ctx(u)
s, col, key = u["series"], u["col"], u["key"]
# (имя, core, ℓ, пул без параметров для сравнения)
SPEC = {22: ("P22", col["ll"], 0.5 * (col["lx"] - col["ll"]), "M22"),
        1: ("HH", col["lb0"], col["llin"] - col["lb0"] if "llin" in col else None, "HH½"),
        5: ("ANC-L", col["lf0"], col["ll"] - col["lf0"], "P5½")}[H]
name, core, ell, pool_name = SPEC
saved = np.asarray(s[name], float)
rf = u["rfit"][name]
tk, d, tp = c["tk"], c["d"], c["tp"]

refit = W.refit_dates(d)
ends = list(refit[1:]) + [d.max() + np.timedelta64(1, "D")]
rebuilt = core.copy()
lvl = np.zeros(len(d))          # −ln mean_T e^{wℓ}
clp = np.zeros(len(d))          # clip(wℓ) − wℓ
wrow = np.zeros(len(d))
amax = 0.0
for (D, E), (_, r) in zip(zip(refit, ends), rf.iterrows()):
    assert np.datetime64(pd.Timestamp(r["D"]), "ns") == D
    days = np.flatnonzero((d >= D) & (d < E))
    pt = json.loads(r["point"])
    if not r["active"] or pt is None:
        continue
    w = json.loads(r["params"])["w"]
    P = W.closed(tp, D)
    for t in np.unique(tk[days]):
        T = P[tk[P] == t]
        dd = days[tk[days] == t]
        hT = w * ell[T]
        lo, hi = hT.min(), hT.max()
        mx = hT.max()
        lme = mx + np.log(np.mean(np.exp(hT - mx)))
        h = w * ell[dd]
        rebuilt[dd] = core[dd] + np.clip(h, lo, hi) - lme
        lvl[dd], clp[dd], wrow[dd] = -lme, np.clip(h, lo, hi) - h, w
        a_try = 0.37 * (t + 1)      # произвольный свободный член бумаги: ln A не должен измениться
        hTa, ha = a_try + hT, a_try + h
        mxa = hTa.max()
        la = np.clip(ha, hTa.min(), hTa.max()) - (mxa + np.log(np.mean(np.exp(hTa - mxa))))
        amax = max(amax, float(np.abs(la - (np.clip(h, lo, hi) - lme)).max()))
print(f"h{H} {name}: пересборка формулой против записанного: max |Δ ln F| = {np.abs(rebuilt - saved).max():.3e}; a_i в S: max |Δ ln A| = {amax:.3e}")

y = c["y"]
q = lambda lf: L0.QLIKE(y, lf)  # noqa: E731
variants = {"B0/core": core, name: saved, pool_name: np.asarray(s[pool_name], float),
            "S≡1, без a_i: core + w·ℓ": core + wrow * ell,
            "только уровень S (без обрезки)": core + wrow * ell + lvl,
            "только обрезка (без уровня)": core + wrow * ell + clp}
print("М17 dev:")
for k, v in variants.items():
    print(f"  {k:34s} {L0.m17(c, v):.6f}  к core {100 * (L0.m17(c, v) / L0.m17(c, core) - 1):+.2f} %")

dts = pd.to_datetime(key["date"])
df = pd.DataFrame(dict(ym=dts.dt.to_period("M").astype(str), yr=dts.dt.year, lvl=lvl, clp=clp, w=wrow, ell=ell, lyc=np.log(y) - core,
                       q_core=q(core), q_s=q(saved), q_nos=q(core + wrow * ell)))
act = df[df.w > 0]
print(f"\nактивные строки (w > 0): {len(act)} из {len(df)}; уровень S −ln mean_T e^(wℓ): среднее {act.lvl.mean():+.4f}, мин {act.lvl.min():+.4f}, макс {act.lvl.max():+.4f};"
      f" обрезка: доля строк с обрезкой {(act.clp != 0).mean():.3f}, среднее {act.clp.mean():+.5f}")
print("по годам (активные строки): уровень S, обрезка, ℓ, ln y − ln core; Σ QLIKE − Σ QLIKE core: с S и без S")
g = act.groupby("yr").agg(lvl=("lvl", "mean"), clp=("clp", "mean"), ell=("ell", "mean"), lyc=("lyc", "mean"), n=("w", "size"))
g["dS"] = act.groupby("yr").apply(lambda x: (x.q_s - x.q_core).sum())
g["dNoS"] = act.groupby("yr").apply(lambda x: (x.q_nos - x.q_core).sum())
print(g.round(4).to_string())
mo = act.groupby("ym").agg(lvl=("lvl", "mean"), clp=("clp", "mean"), ell=("ell", "mean"), w=("w", "mean"))
mo["dS"] = act.groupby("ym").apply(lambda x: (x.q_s - x.q_core).sum())
mo["dNoS"] = act.groupby("ym").apply(lambda x: (x.q_nos - x.q_core).sum())
print("\nпять худших месяцев с S:\n", mo.sort_values("dS", ascending=False).head(5).round(4).to_string())
if H == 22:
    f = df.ym == "2020-02"
    print(f"\n2020-02: строк {f.sum()}; ln y − ln L среднее {df.lyc[f].mean():+.3f}; ℓ {df.ell[f].mean():+.4f}; уровень S {df.lvl[f].mean():+.4f};"
          f" Σ ΔQLIKE: P22 {(df.q_s - df.q_core)[f].sum():+.1f}, без S {(df.q_nos - df.q_core)[f].sum():+.1f}, M22 {(q(variants['M22']) - df.q_core)[f].sum():+.1f}")
    m = (df.ym != "2020-02").to_numpy()
    print("без строк 2020-02, М17:", {k: round(L0.m17(c, v, m), 5) for k, v in variants.items() if k in ("B0/core", name, pool_name, "S≡1, без a_i: core + w·ℓ")})
