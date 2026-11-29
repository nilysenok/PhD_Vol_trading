"""Р5-VER7 (в): DM (HLN, Ньюи–Уэст–Бартлетт, D_t по (45)), стационарный блочный бутстрап, Холм m = 9 — своя реализация (по STAT_CARD разд. 1–4).
Гибрид h5 — МОЙ ряд C7 ANC. Сверка: TAB_ITOG_3.7.csv/.md, STAT/FINAL_ZH1.csv (full, основное), FINAL_ZH2.csv (расширенное), FINAL_ZH7.csv (резерв HAR-C, справочно).
Статус по карточке: «подтверждена» — p Холма < 0,05 И p бутстрапа (сырое) < 0,05; «частично» — одно из двух; иначе «не подтверждена».
Результат -> y5_dm.csv, y5_result.pkl. Запуск: python3 -W ignore y5_dm.py [--mutant N]
Мутанты: 1 — Холм с m = числу строк семейства (8); 2 — знак D_t перевёрнут; 3 — лаг без h−1; 4 — без поправки HLN."""
import math
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "VERIFY_R6"))
import w1_core as C  # noqa: E402

out, _, frames = pickle.load(open(H / "y2_result.pkl", "rb"))
MUT = int(sys.argv[sys.argv.index("--mutant") + 1]) if "--mutant" in sys.argv else 0
B, SEED = 9999, 20261129
MAP = {"GJR-GARCH (M7-GJRZ)": "GJR-GARCH", "GRU (M7)": "GRU", "LSTM (M7)": "LSTM"}


def dt_series(fa, fb):
    k = C.common_keys([fa, fb])
    a = C.restrict(fa, k).sort_values(["date", "ticker"]).reset_index(drop=True)
    b = C.restrict(fb, k).sort_values(["date", "ticker"]).reset_index(drop=True)
    assert (a.date.to_numpy() == b.date.to_numpy()).all() and (a.ticker.to_numpy() == b.ticker.to_numpy()).all()
    d = pd.DataFrame({"date": a.date, "ticker": a.ticker, "d": (b.q - a.q).to_numpy() * (-1 if MUT == 2 else 1)})
    ni = d.groupby("ticker").size()
    d["w"] = d.d / (len(ni) * d.ticker.map(ni))
    return d.groupby("date").w.sum().sort_index(), len(a), C.m17(a), C.m17(b)


def dm_hln(D, h):
    x = D.to_numpy()
    T = len(x)
    L = (0 if MUT == 3 else h - 1) + math.ceil(4 * (T / 100) ** (2 / 9))
    e = x - x.mean()
    v = (e @ e) / T
    for k in range(1, L + 1):
        v += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / T
    dm = x.mean() / math.sqrt(v / T)
    hln = dm if MUT == 4 else dm * math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return hln, 1 - stats.t.cdf(hln, T - 1), T, L


def boot_p(D, h, rng):
    x = D.to_numpy()
    T = len(x)
    bl = max(22, 2 * h)
    idx = np.empty((B, T), dtype=np.int32)
    idx[:, 0] = rng.integers(0, T, B)
    new = rng.random((B, T)) < 1.0 / bl
    starts = rng.integers(0, T, (B, T))
    for t in range(1, T):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % T)
    mb = x[idx].mean(axis=1)
    xm = x.mean()
    return (1 + int(np.sum(mb - xm >= xm))) / (B + 1)


def holm(p, m=9):
    if MUT == 1:
        m = len(p) - 1
    o = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, p[i] * (m - r)))
        adj[i] = run
    return adj


def status(ph, pb):
    n = (ph < 0.05) + (pb < 0.05)
    return "подтверждена по принятому критерию" if n == 2 else ("подтверждена частично" if n == 1 else "не подтверждена")


def fl(x):
    return np.nan if str(x).strip() in ("не определён", "", "nan") else float(str(x).replace(",", "."))


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    rows = []
    for fam, models in (("main", ["HAR-J", "XGBoost", "LightGBM"]), ("ext", ["GJR-GARCH", "LSTM", "GRU"])):
        for h in (1, 5, 22):
            for m in models:
                base = frames[h][m] if fam == "ext" else C.loss_frame(*C.load_ver(C.exact(h, m)))
                D, n, ma, mb = dt_series(frames[h]["Гибрид"], base)
                if np.allclose(D.to_numpy(), 0):
                    rows.append((fam, h, m, n, np.nan, 1.0, 1.0, len(D), ma, mb, 0))
                    continue
                hln, p1, T, L = dm_hln(D, h)
                rows.append((fam, h, m, n, hln, p1, boot_p(D, h, rng), T, ma, mb, L))
    t = pd.DataFrame(rows, columns=["fam", "h", "base", "n", "dm", "p1", "p_boot", "T", "m17_hyb", "m17_base", "lag"])
    for fam in ("main", "ext"):
        i = t.fam == fam
        t.loc[i, "p_holm"] = holm(t.loc[i, "p1"].to_numpy())
        t.loc[i, "p_boot_holm"] = holm(t.loc[i, "p_boot"].to_numpy())
    t["status"] = [("не подтверждена" if np.isnan(r.dm) else status(r.p_holm, r.p_boot)) for r in t.itertuples()]
    t["delta"] = 100 * (t.m17_base - t.m17_hyb) / t.m17_base
    pd.set_option("display.width", 250)
    print(t.round(5).to_string())
    if not MUT:
        t.to_csv(H / "y5_dm.csv", index=False)
    CNT, BAD = {}, []

    def ck(tab, key, ok):
        c = CNT.setdefault(tab, [0, 0])
        c[0] += 1
        if not ok:
            c[1] += 1
            BAD.append((tab, key))
            print("РАСХ", tab, key)

    def sdb(p):
        return math.sqrt(max(p * (1 - p), 1e-4) / B) * math.sqrt(2) * 3 + 2e-4

    # --- TAB_ITOG_3.7.csv
    tab = pd.read_csv(C.TAB / "TAB_ITOG_3.7.csv")
    for _, r in tab.iterrows():
        if "DM (HLN" not in r["столбец"]:
            continue
        h = int(r["строка"].split("=")[1].split(":")[0])
        m = MAP.get(r["строка"].split(": ", 1)[1], r["strока"] if False else r["строка"].split(": ", 1)[1])
        a = [fl(x) for x in str(r["итоговый"]).split(" / ")]
        me = t[(t.h == h) & (t.base == m)].iloc[0]
        note = r["объяснение"]
        mm = re.search(r"М17 гибрида ([\d,]+), базы ([\d,]+), Δ (-?[\d,]+) %", note)
        ta, tb, td = (fl(x) for x in mm.groups())
        tag = f"3.7 h{h} {m}"
        ck("3.7 DM", tag, (np.isnan(a[0]) and np.isnan(me.dm)) or abs(a[0] - me.dm) < 6e-4 * max(1, abs(a[0])))
        ck("3.7 p1", tag, abs(a[1] - me.p1) <= max(2e-3 * me.p1, 2e-5))
        ck("3.7 p Холма", tag, abs(a[2] - me.p_holm) <= max(2e-3 * me.p_holm, 2e-5))
        ck("3.7 p бутстрапа (шум МК)", tag, abs(a[3] - me.p_boot) <= sdb(me.p_boot))
        ck("3.7 М17 гибрида/базы/Δ", tag, abs(ta - me.m17_hyb) < 6e-4 * max(1, ta) and abs(tb - me.m17_base) < 6e-4 * max(1, tb) and abs(td - me.delta) < 6e-3 * max(1, abs(td)))
        ck("3.7 n и T", tag, int(r["n"]) == me.n and f"T = {me['T']} дат" in note)
        if m in ("HAR-J", "XGBoost", "LightGBM"):
            v = C.exact(h, m)
            ck("3.7 id базы", tag, f"{m}: {v['series_id']} ({v['kl']})" in note)
        txt = r["статус"] if h in (1, 5) else note.split("статус до решения о резерве: ")[1].split(";")[0]
        ck("3.7 статус по карточке", tag, txt == me.status)
        if h == 5:
            ck("3.7 h5 подпись гибрида", tag, "гибрид: C7 ANC (ядро HAR-C + якорь ML), принят на dev" in note)
    # --- 3.7.md
    L = [ln for ln in (C.TAB / "TAB_ITOG_3.7.md").read_text(encoding="utf-8").splitlines() if ln.startswith("|") and "DM (HLN" in ln]
    for ln in L:
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        h = int(c[0].split("=")[1].split(":")[0])
        m = MAP.get(c[0].split(": ", 1)[1], c[0].split(": ", 1)[1])
        me = t[(t.h == h) & (t.base == m)].iloc[0]
        a = [fl(x) for x in c[5].split(" / ")]
        ck("3.7 md DM/p1/Холм", (h, m), (np.isnan(a[0]) or abs(a[0] - me.dm) < 6e-4 * max(1, abs(a[0]))) and abs(a[1] - me.p1) <= max(2e-3 * me.p1, 2e-5) and abs(a[2] - me.p_holm) <= max(2e-3 * me.p_holm, 2e-5))
    # --- FINAL_ZH1 / ZH2 (full)
    for fn, fam in (("FINAL_ZH1.csv", "main"), ("FINAL_ZH2.csv", "ext")):
        z = pd.read_csv(C.OT / "STAT" / fn)
        z = z[(z.window == "full") & (z.family == ("main" if fam == "main" else "extended"))]
        for _, r in z.iterrows():
            base = r["base"].split(":")[0].strip()
            base = MAP.get(base, base)
            cand = t[(t.h == int(r["h"])) & (t.fam == fam)]
            me = cand[cand.base == base]
            if len(me) != 1:
                print("  нет соответствия", fn, r["hyp"], r["h"], r["base"])
                continue
            me = me.iloc[0]
            tag = f"{fn} h{r['h']} {me.base}"
            ck(fn + " m17_new/base", tag, abs(r["m17_new"] - me.m17_hyb) < 6e-7 * 10 and abs(r["m17_base"] - me.m17_base) < 6e-7 * 10)
            ck(fn + " Δ", tag, abs(r["delta_pct"] - me.delta) < 1e-6 * 100)
            ck(fn + " DM", tag, (np.isnan(r["dm_hln"]) and np.isnan(me.dm)) or abs(r["dm_hln"] - me.dm) < 6e-4 * max(1, abs(me.dm)))
            ck(fn + " p1", tag, abs(r["p1"] - me.p1) <= max(2e-3 * me.p1, 2e-5))
            ck(fn + " p_holm", tag, abs(r["p_holm"] - me.p_holm) <= max(2e-3 * me.p_holm, 2e-5))
            ck(fn + " p_boot (шум МК)", tag, abs(r["p_boot"] - me.p_boot) <= sdb(me.p_boot))
            ck(fn + " p_boot_holm (шум МК)", tag, abs(r["p_boot_holm"] - me.p_boot_holm) <= 9 * sdb(me.p_boot) + 1e-3)
            ck(fn + " статус по карточке", tag, r["status_raw"] == me.status or (np.isnan(me.dm) and r["status_raw"] == "не подтверждена"))
    # --- FINAL_ZH7: гибрид h5 против резерва HAR-C (справочно), dev и full
    hy = frames[5]["Гибрид"]
    rs = C.loss_frame(*C.load_ver(C.rec(5, "HAR-C")))
    z7 = pd.read_csv(C.OT / "STAT/FINAL_ZH7.csv")
    r2 = np.random.default_rng(SEED + 1)
    tpk = pd.read_pickle(C.G / "T4/T4C7H5.full_h5_O.pkl")["key"][["date", "ticker", "tp"]]
    for win in ("dev", "full"):
        a, b = hy, rs
        if win == "dev":
            a = hy.merge(tpk, on=["date", "ticker"], validate="1:1")
            a = a[a.tp <= "2021-12-31"].drop(columns="tp")
            b = rs.merge(tpk, on=["date", "ticker"], validate="1:1")
            b = b[b.tp <= "2021-12-31"].drop(columns="tp")
        D, n, ma, mb = dt_series(a, b)
        hln, p1, T, L = dm_hln(D, 5)
        pb = boot_p(D, 5, r2)
        z = z7[(z7.window == win) & (z7.h == 5)].iloc[0]
        print(f"ZH7 {win}: мои M17 {ma:.6f}/{mb:.6f} Δ {100 * (mb - ma) / mb:.4f} DM {hln:.4f} p1 {p1:.4f} boot {pb:.4f} T {T} L {L} n {n} | файл {z.m17_new:.6f}/{z.m17_base:.6f} Δ {z.delta_pct:.4f} DM {z.dm_hln:.4f} p {z.p1:.4f} boot {z.p_boot:.4f} T {z['T']} L {z.lag} n {z.n_rows}")
        ck("ZH7 M17/Δ/DM/p/T/lag/n", win, abs(z.m17_new - ma) < 1e-6 and abs(z.m17_base - mb) < 1e-6 and abs(z.delta_pct - 100 * (mb - ma) / mb) < 1e-5 and abs(z.dm_hln - hln) < 6e-4 * max(1, abs(hln))
           and abs(z.p1 - p1) <= max(2e-3 * p1, 2e-5) and abs(z.p_boot - pb) <= sdb(pb) and z["T"] == T and z.lag == L and z.n_rows == n)
    print()
    for k, (a_, b_) in CNT.items():
        print(f"{k:42s} проверено {a_:4d} расхождений {b_}")
    print("ВСЕГО", sum(a_ for a_, b_ in CNT.values()), "расхождений", sum(b_ for a_, b_ in CNT.values()))
