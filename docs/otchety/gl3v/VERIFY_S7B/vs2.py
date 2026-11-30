"""VERIFY_S7B, часть 2 (G3, G10, G11 для HAR-J): КЛ по (24), решения (42) против точной (FINAL + КЛ1) и против прежней рекомендованной, устойчивость, (43), full.
Нужен _ser_s7.pkl из vs1.py. Запуск: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore vs2.py"""
import json
import math
import pickle

import numpy as np
import pandas as pd
from scipy import stats as sps

from slib import *  # noqa: F401,F403

SER = pickle.load(open("_ser_s7.pkl", "rb"))
DEC = json.load(open(R / "docs/otchety/gl3v/T1/S7/decision.json"))
AUTH = {(h, s["cand"]): s for h in (1, 5) for s in DEC[f"h{h}"]["steps"]}
AUTH |= {(5, "HARRV"): DEC["h5"]["controls"][0]}
if DEC["h1"].get("controls"):
    AUTH[(1, "HARRV")] = DEC["h1"]["controls"][0]
VAR = pd.read_csv(R / "docs/otchety/gl3v/T1/S7/s7_dev_variants.csv")
FUL = pd.read_csv(R / "docs/otchety/gl3v/T1/S7/s7_full_rows.csv")
log, out = [], {}


def pr(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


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
    return float(sps.t.sf(dm * hln, T - 1))


def boundary(L, blk, h_seed_extra=True):
    lam_s = boot_stream(L, "a", "b", blk, 2000, 2811)
    r = {"p90_stream": float(np.percentile(lam_s, 90))}
    if h_seed_extra:
        r["p90_20seeds"] = [float(np.percentile(boot_own(L, "a", "b", blk, 2000, 5000 + i), 90)) for i in range(20)]
        r["p90_B20000"] = float(np.percentile(boot_own(L, "a", "b", blk, 20000, 777), 90))
    return r


KLS = ("KL1", "KL2", "KL3", "KL6", "KL6b")
pr("=== КЛ по (24), свой код, только dev: сверка со строками s7_dev_variants.csv ===")
SEL = {}
maxd_all = 0.0
for h, cands in ((5, ("E2", "G94", "G80", "P6", "P3", "Z.E2P6", "HARRV")),):
    for c in cands:
        base = SER[(c, "KL0", "dev", h)]
        assert pd.to_datetime(base["tp"]).max() <= CUT["dev"]
        rows = {k: rule24(base, calibrated(base, k), h) for k in KLS}
        pick = choose_kl(rows)
        SEL[(h, c)] = pick
        a = VAR[(VAR["h"] == h) & (VAR["cand"] == c)].set_index("variant") if c != "HARRV" else None
        maxd = np.nan
        if a is not None and len(a):
            maxd = 0.0
            for k, r in rows.items():
                x = a.loc[k]
                maxd = max(maxd, abs(r["M17"] - x["M17"]), abs(r["rel_pct"] - x["rel_pct"]), abs(r["dm_p1"] - x["dm_p1"]), abs(r["years_better"] - x["years_better"]), abs(r["accepted"] - bool(x["accepted"])))
            maxd_all = max(maxd_all, maxd)
        au = AUTH[(h, c)]["selected_kl"]
        pr(f"  h{h} {c}: мой выбор {pick}; автор {au}; max расхождение показателей (24) с таблицей {maxd:.2e}; " + "; ".join(f"{k}: {r['rel_pct']:+.2f} %/{r['years_better']}/p {r['dm_p1']:.3f}/{'да' if r['accepted'] else 'нет'}" for k, r in rows.items()))
        out[f"kl_h{h}_{c}"] = {"mine": pick, "author": au, "max_diff": maxd}
pr(f"  max расхождение показателей (24) по всем строкам: {maxd_all:.2e}")

# ---- (42) ----
pr("")
pr("=== (42): потеря и верхняя граница 90 % против (А) точной (FINAL + КЛ1) и (Б) действующей рекомендованной; блок 22, B = 2000, seed 2811 ===")
DECR = []
for h, cands in ((5, ("E2", "G94", "G80", "P6", "P3", "Z.E2P6", "HARRV")), (1, ("E2", "G94", "G80", "HARRV"))):
    exact = SER[("B0", "KL1", "dev", h)]
    rec = SER[("E1", "KL1", "dev", h)] if h == 5 else SER[("BASE", "KL0", "dev", h)]
    for c in cands:
        kl = SEL[(h, c)] if h == 5 else "KL0"
        a = calibrated(SER[(c, "KL0", "dev", h)], kl)
        au = AUTH[(h, c)]
        r = {"h": h, "cand": c, "kl": kl}
        for tag, bs, ak in (("exact", exact, ("loss_pct", "upper90_pct", "years_ok", "tickers_ok")), ("rec", rec, ("r_loss_pct", "r_upper90_pct", "r_years_ok", "r_tickers_ok"))):
            L = common_L({"a": a, "b": bs}, "dev")
            qa, qb = m17(L, "a"), m17(L, "b")
            loss = 100 * (qa / qb - 1)
            bd = boundary(L, 22)
            ya, yb = m17_year(L, "a"), m17_year(L, "b")
            ta, tb = L.groupby("ticker")["a"].mean(), L.groupby("ticker")["b"].mean()
            r[tag] = {"M17": qa, "M17_base": qb, "loss": loss, "loss_auth": au[ak[0]], "p90_stream": bd["p90_stream"], "p90_auth": au[ak[1]], "p90_20seeds_mean": float(np.mean(bd["p90_20seeds"])),
                      "p90_20seeds_sd": float(np.std(bd["p90_20seeds"], ddof=1)), "p90_20seeds_max": float(np.max(bd["p90_20seeds"])), "p90_B20000": bd["p90_B20000"], "a_ok": loss <= 0.5, "b_ok": bd["p90_stream"] <= 1.0,
                      "b_ok_all": max(bd["p90_stream"], bd["p90_B20000"], max(bd["p90_20seeds"])) <= 1.0, "years_ok": int(sum(ya[y] <= yb[y] for y in ya)), "years_auth": int(au[ak[2]]),
                      "tickers_ok": int((ta <= tb).sum()), "tickers_auth": int(au[ak[3]]), "n": len(L)}
        r["passed"] = bool(r["exact"]["a_ok"] and r["exact"]["b_ok"] and r["rec"]["a_ok"] and r["rec"]["b_ok"])
        r["passed_auth"] = bool(au["both"]) if "both" in au else None
        DECR.append(r)
        e, q = r["exact"], r["rec"]
        pr(f"h{h} {c} ({kl}): против точной потеря {e['loss']:+.4f} % (автор {e['loss_auth']:+.4f}), p90 {e['p90_stream']:.4f} (автор {e['p90_auth']:.4f}; 20 seeds {e['p90_20seeds_mean']:.3f}±{e['p90_20seeds_sd']:.3f}, макс {e['p90_20seeds_max']:.3f}; B=20000 {e['p90_B20000']:.3f}); "
           f"против рек. {q['loss']:+.4f} % ({q['loss_auth']:+.4f}), p90 {q['p90_stream']:.4f} ({q['p90_auth']:.4f}; 20 seeds {q['p90_20seeds_mean']:.3f}±{q['p90_20seeds_sd']:.3f}, макс {q['p90_20seeds_max']:.3f}; B=20000 {q['p90_B20000']:.3f}); "
           f"(а)(б) точная {e['a_ok']}/{e['b_ok']}, рек. {q['a_ok']}/{q['b_ok']}; принята мной {r['passed']}, автором {au.get('accepted')}; лет/бумаг точная {e['years_ok']}/{e['tickers_ok']} (автор {e['years_auth']}/{e['tickers_auth']}), рек. {q['years_ok']}/{q['tickers_ok']} ({q['years_auth']}/{q['tickers_auth']})")
out["decisions"] = DECR

# ---- (43) ----
pr("")
pr("=== (43): простейшая среди принятых и прежней рекомендованной (параметры → компоненты → гиперпараметры → М17 dev) ===")


def npar(h, c):
    kl0 = (h == 1)
    sl = {"E1": 3, "E2": 2, "P6": 3, "P3": 3, "Z.E2P6": 2, "G94": 2, "G80": 2, "HARRV": 2}[c] if h == 5 else {"BASE": 3, "E2": 2, "G94": 2, "G80": 2, "HARRV": 2}[c]
    ic = {"E1": 17, "E2": 17, "P6": 6, "P3": 3, "Z.E2P6": 6, "G94": 17, "G80": 17, "HARRV": 17}[c] if h == 5 else 1
    kl = 0 if (h == 1) else (0 if SEL.get((h, c), "KL1") == "KL0" else 1)
    return sl + ic + (1 if h == 1 else 0) + kl


acc5 = [r["cand"] for r in DECR if r["h"] == 5 and r["passed"] and r["cand"] != "HARRV"]
pr(f"  принятые мной h5: {acc5}; принятые автором: {[c for (h, c), s in AUTH.items() if h == 5 and s.get('accepted')]}")
cand_rows = []
for c in acc5 + ["E1"]:
    kl = SEL.get((5, c), "KL1")
    L = common_L({"a": calibrated(SER[(c, "KL0", "dev", 5)], kl), "b": SER[("B0", "KL1", "dev", 5)]}, "dev")
    cand_rows.append((npar(5, c), 2 if kl != "KL0" else 1, 1 if c in ("P6", "P3", "Z.E2P6") else 0, m17(L, "a"), c))
cand_rows.sort()
pr("  (параметры, компоненты, гиперпараметры, М17 dev, версия): " + "; ".join(str(x) for x in cand_rows))
pr(f"  рекомендованная h5 по (43): {cand_rows[0][-1]} (автор: Z.E2P6)")
out["rec43_h5"] = cand_rows[0][-1]

# ---- full ----
pr("")
pr("=== full (просмотр, потолок): М17, разность против точной и рек., p DM по (45), годы, бумаги ===")
FR = []
for c in ("E2", "P6", "Z.E2P6"):
    a, ex, rc = SER[(c, "KL1", "full", 5)], SER[("B0", "KL1", "full", 5)], SER[("E1", "KL1", "full", 5)]
    a_ = FUL[(FUL["h"] == 5) & (FUL["cand"] == c)].iloc[0]
    r = {"cand": c}
    for tag, bs in (("exact", ex), ("rec", rc)):
        L = common_L({"a": a, "b": bs}, "full")
        ya, yb = m17_year(L, "a"), m17_year(L, "b")
        ta, tb = L.groupby("ticker")["a"].mean(), L.groupby("ticker")["b"].mean()
        r[tag] = {"M17": m17(L, "a"), "M17_base": m17(L, "b"), "rel": 100 * (1 - m17(L, "a") / m17(L, "b")), "p45": dm45(L, 5), "years_ok": int(sum(ya[y] <= yb[y] for y in ya)), "tickers_ok": int((ta <= tb).sum()), "n": len(L),
                  "by_year": {int(y): [ya[y], yb[y]] for y in ya}}
    r["auth"] = {"m17": float(a_["m17_full"]), "rel": float(a_["rel_pct"]), "p": float(a_["dm_p1"]), "years": int(a_["years_ok"]), "tickers": int(a_["tickers_ok"]), "rel_rec": float(a_["rel_rec_pct"]), "p_rec": float(a_["dm_p1_rec"])}
    FR.append(r)
    e, q, au = r["exact"], r["rec"], r["auth"]
    pr(f"{c} full: М17 {e['M17']:.10f} (автор {au['m17']:.10f}); против точной {e['rel']:+.4f} % ({au['rel']:+.4f}), p(45) {e['p45']:.4f} ({au['p']:.4f}), лет не хуже {e['years_ok']}/9 ({au['years']}), бумаг {e['tickers_ok']}/17 ({au['tickers']}); "
       f"против рек. {q['rel']:+.4f} % ({au['rel_rec']:+.4f}), p {q['p45']:.4f} ({au['p_rec']:.4f})")
    pr("   по годам (кандидат/точная): " + "; ".join(f"{y}: {v[0]:.4f}/{v[1]:.4f}" for y, v in e["by_year"].items()))
out["full"] = FR
json.dump(out, open("vs2_res.json", "w"), indent=1, default=lambda x: float(x) if isinstance(x, (np.floating,)) else (bool(x) if isinstance(x, np.bool_) else str(x)))
open("vs2_log.txt", "w").write("\n".join(log))
