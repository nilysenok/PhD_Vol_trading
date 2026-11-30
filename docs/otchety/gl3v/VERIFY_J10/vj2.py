"""VERIFY_J10, часть 2: (42), КЛ по (24), устойчивость, (43) (G5–G7). Нужен _ser.pkl из vj1.py."""
import json
import pickle

import numpy as np
import pandas as pd

from vlib import *

SER = pickle.load(open("_ser.pkl", "rb"))
AUTH = json.load(open(R / "docs/otchety/gl3v/T1/C10/decision.json"))
AST = {s["cand"]: s for s in AUTH["j1"]["steps"] + AUTH["h5"]["steps"]}
log = []


def pr(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


out = {}
CAND = [("J1a", "KL0", 22, ("B0", "KL0")), ("J1b", "KL0", 22, ("B0", "KL0")), ("K1", "KL0", 5, ("B0", "KL1")), ("E1", "KL1", 5, ("B0", "KL1"))]
pr("=== (42) на dev: потеря и верхняя граница 90 % (блок max(22,2h), B = 2000) ===")
for v, kl, h, bk in CAND:
    a, b = SER[(v, kl, "dev", h)], SER[(bk[0], bk[1], "dev", h)]
    L = common_L({"a": a, "b": b}, "dev")
    qa, qb = m17(L, "a"), m17(L, "b")
    loss = 100 * (qa / qb - 1)
    blk = max(22, 2 * h)
    lam_s = boot_stream(L, "a", "b", blk, 2000, 2811)
    lam_o = boot_own(L, "a", "b", blk, 2000, 2811)
    lam_k = [np.percentile(boot_own(L, "a", "b", blk, 2000, 5000 + i), 90) for i in range(20)]
    lam_big = boot_own(L, "a", "b", blk, 20000, 777)
    au = AST[v]
    r = {"loss": loss, "loss_auth": au["loss_pct"], "p90_stream_2811": float(np.percentile(lam_s, 90)), "p90_auth": au["upper90_pct"], "p90_own_2811": float(np.percentile(lam_o, 90)),
         "p90_20seeds_mean": float(np.mean(lam_k)), "p90_20seeds_sd": float(np.std(lam_k, ddof=1)), "p90_20seeds_min": float(np.min(lam_k)), "p90_20seeds_max": float(np.max(lam_k)),
         "p90_B20000": float(np.percentile(lam_big, 90)), "n_rows": len(L), "block": blk,
         "a_ok": bool(loss <= 0.5), "b_ok_stream": bool(np.percentile(lam_s, 90) <= 1.0), "b_ok_all": bool(max(np.percentile(lam_o, 90), np.percentile(lam_big, 90), max(lam_k)) <= 1.0)}
    out[f"{v}"] = r
    pr(f"{v} h{h}: потеря {loss:+.10f} % (автор {au['loss_pct']:+.10f}); p90 авторским потоком {r['p90_stream_2811']:.6f} (автор {au['upper90_pct']:.6f}); свой генератор seed 2811 {r['p90_own_2811']:.4f}; "
       f"20 seeds {r['p90_20seeds_mean']:.4f} ± {r['p90_20seeds_sd']:.4f} [{r['p90_20seeds_min']:.4f}; {r['p90_20seeds_max']:.4f}]; B=20000 {r['p90_B20000']:.4f}; (а) {r['a_ok']} (б) {r['b_ok_stream']}/{r['b_ok_all']}")

pr("")
pr("=== КЛ по (24), собственный код, только dev ===")
KLS = ("KL1", "KL2", "KL3", "KL6", "KL6b")
dk = pd.read_csv(R / "docs/otchety/gl3v/T1/C10/dev_kl.csv").set_index(["cand", "variant"])
sel = {}
for v, h in (("J1a", 22), ("J1b", 22), ("E1", 5)):
    base = SER[(v, "KL0", "dev", h)]
    rows = {k: rule24(base, calibrated(base, k), h) for k in KLS}
    pick = choose_kl(rows)
    sel[v] = pick
    maxd = 0.0
    for k, r in rows.items():
        a = dk.loc[(v, k)]
        d = max(abs(r["M17"] - a["M17"]), abs(r["rel_pct"] - a["rel_pct"]), abs(r["dm_p1"] - a["dm_p1"]), abs(r["years_better"] - a["years_better"]), abs(r["accepted"] - bool(a["accepted"])))
        maxd = max(maxd, d)
        pr(f"  {v} {k}: М17 {r['M17']:.6f}, снижение {r['rel_pct']:+.4f} %, лет лучше {r['years_better']}, p DM {r['dm_p1']:.5f}, принята {r['accepted']}   (автор: {a['M17']:.6f}, {a['rel_pct']:+.4f}, {int(a['years_better'])}, {a['dm_p1']:.5f}, {bool(a['accepted'])})")
    pr(f"  => {v}: мой выбор {pick}; выбор автора {AST[v]['selected_kl']}; max расхождение показателей {maxd:.2e}")
    out[f"kl_{v}"] = {"pick": pick, "author": AST[v]["selected_kl"], "max_diff": maxd, "rows": {k: r for k, r in rows.items()}}
note = (SER[("E1", "KL0", "dev", 5)]["f"].to_numpy() > 0).all()

pr("")
pr("=== устойчивость dev: годы (М17 кандидата ≤ базы) и бумаги ===")
for v, kl, h, bk in CAND:
    a, b = SER[(v, kl, "dev", h)], SER[(bk[0], bk[1], "dev", h)]
    L = common_L({"a": a, "b": b}, "dev")
    ya, yb = m17_year(L, "a"), m17_year(L, "b")
    ta, tb = L.groupby("ticker")["a"].mean(), L.groupby("ticker")["b"].mean()
    au = AST[v]
    pr(f"{v}: лет не хуже {sum(ya[y] <= yb[y] for y in ya)}/5 (автор {au['years_ok']}), лет лучше {sum(ya[y] < yb[y] for y in ya)}; бумаг не хуже {int((ta <= tb).sum())}/17 (автор {au['tickers_ok']}); "
       + "; ".join(f"{y}: {ya[y]:.4f}/{yb[y]:.4f}" for y in sorted(ya)))
    out[f"stab_{v}"] = {"years_ok": int(sum(ya[y] <= yb[y] for y in ya)), "tickers_ok": int((ta <= tb).sum()), "by_year": {int(y): [ya[y], yb[y]] for y in ya}}

pr("")
pr("=== full: М17, снижение, DM, лет/бумаг (просмотр, потолок) ===")
fa = pd.read_csv(R / "docs/otchety/gl3v/T1/C10/full_simp_rows.csv").set_index("cand")
for v, kl, h, bk in [("J1a", "KL0", 22, ("B0", "KL0")), ("J1b", "KL0", 22, ("B0", "KL0")), ("E1", "KL1", 5, ("B0", "KL1"))]:
    a, b = SER[(v, kl, "full", h)], SER[(bk[0], bk[1], "full", h)]
    L = common_L({"a": a, "b": b}, "full")
    ya, yb = m17_year(L, "a"), m17_year(L, "b")
    ta, tb = L.groupby("ticker")["a"].mean(), L.groupby("ticker")["b"].mean()
    n = L.groupby("ticker")["a"].transform("size").to_numpy(float)
    z = pd.Series((L["b"] - L["a"]).to_numpy() / (17 * n), index=L["date"].to_numpy()).groupby(level=0).sum().sort_index()
    t, p = nw_p1(z.to_numpy(), max(h - 1, 1))
    qa, qb = m17(L, "a"), m17(L, "b")
    r = fa.loc[v]
    pr(f"{v} full h{h}: М17 {qa:.10f} (автор {r['m17_full']:.10f}), база {qb:.10f} ({r['m17_base_full']:.10f}), снижение {100 * (1 - qa / qb):.4f} % ({r['rel_pct']:.4f}), p DM {p:.5f} ({r['dm_p1']:.5f}), "
       f"лет не хуже {sum(ya[y] <= yb[y] for y in ya)}/9 ({int(r['years_ok'])}), бумаг {int((ta <= tb).sum())}/17 ({int(r['tickers_ok'])}); n {len(L)} ({int(r['n_rows'])})")
    out[f"full_{v}"] = {"m17": qa, "m17_base": qb, "rel": 100 * (1 - qa / qb), "p": p, "years_ok": int(sum(ya[y] <= yb[y] for y in ya)), "tickers_ok": int((ta <= tb).sum()),
                       "by_year": {int(y): [ya[y], yb[y]] for y in ya}}

pr("")
pr("=== (43): J1a против J1b (одинаковые параметры 21, признак 1) ===")
a, b = SER[("J1b", "KL0", "dev", 22)], SER[("J1a", "KL0", "dev", 22)]
L = common_L({"a": a, "b": b}, "dev")
qa, qb = m17(L, "a"), m17(L, "b")
lam = boot_own(L, "a", "b", 44, 2000, 2811)
n = L.groupby("ticker")["a"].transform("size").to_numpy(float)
z = pd.Series((L["b"] - L["a"]).to_numpy() / (17 * n), index=L["date"].to_numpy()).groupby(level=0).sum().sort_index()
t, p = nw_p1(z.to_numpy(), 21)
pr(f"dev: J1b {qa:.6f} против J1a {qb:.6f}: разность {100 * (qa / qb - 1):+.4f} %; p90 границы (J1b против J1a) {np.percentile(lam, 90):+.4f} %, p10 {np.percentile(lam, 10):+.4f} %; DM (J1b лучше) p1 {p:.4f}")
ya, yb = m17_year(L, "a"), m17_year(L, "b")
pr("по годам dev (J1b / J1a): " + "; ".join(f"{y}: {ya[y]:.4f}/{yb[y]:.4f}" for y in sorted(ya)))
out["j1b_vs_j1a"] = {"diff_pct": 100 * (qa / qb - 1), "p90": float(np.percentile(lam, 90)), "p10": float(np.percentile(lam, 10)), "dm_p1": p}
Lf = common_L({"a": SER[("J1b", "KL0", "full", 22)], "b": SER[("J1a", "KL0", "full", 22)]}, "full")
pr(f"full (просмотр): J1b {m17(Lf, 'a'):.6f} против J1a {m17(Lf, 'b'):.6f}: {100 * (m17(Lf, 'a') / m17(Lf, 'b') - 1):+.4f} %")

# рекомендация h5: E1 против Cjfe+KL1 (S4) — справочно, число параметров
json.dump(out, open("vj2_res.json", "w"), indent=1, default=lambda x: float(x) if isinstance(x, (np.floating,)) else (bool(x) if isinstance(x, np.bool_) else str(x)))
open("vj2_log.txt", "w").write("\n".join(log))
