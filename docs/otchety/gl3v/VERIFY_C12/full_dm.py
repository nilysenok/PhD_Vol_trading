import sys, pickle, math
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12")
import numpy as np, pandas as pd
import c12v_core as V
C9 = V.C9
C8 = C9.C8
SC = "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12/"
T4 = V.T4
R = V.ROOT


def qlike_ln(y, lnf):
    r = np.asarray(y, float) * np.exp(-np.asarray(lnf, float))
    return r - np.log(r) - 1


def hyb(name):
    d = pd.read_parquet(T4 / name)
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    d = d[(d.date <= C8.END) & (d.y > 0)].sort_values(["date", "ticker"]).reset_index(drop=True)
    d["q"] = qlike_ln(d["y"].to_numpy(float), d["lnf"].to_numpy(float))
    return d


def m17q(d):
    return float(d.groupby("ticker").q.mean().mean())


HY = {
    (1, "B0"): "T4C10H1.F.full_h1.parquet", (1, "F"): "T4C12H1.F.full_h1.parquet", (1, "C1k"): "T4C12H1.C1k.full_h1.parquet",
    (5, "B0"): "T4C9H5.F.full_h5.parquet", (5, "F5s"): "T4C12H5.F5s.full_h5.parquet",
    (22, "B0"): "T4C9H22.F.full_h22.parquet", (22, "HS22s"): "T4C12H22.HS22s.full_h22.parquet", (22, "HS22ss"): "T4C12H22.HS22ss.full_h22.parquet",
}
H = {k: hyb(v) for k, v in HY.items()}
for k, d in H.items():
    print("гибрид", k, "строк", len(d), "М17 full", round(m17q(d), 6), "D1", round(float(d.assign(yr=d.date.dt.year).groupby("yr").q.mean().mean()), 6), "date max", d.date.max().date(), "tp max", d.tp.max().date())

fix = C8.FIX


def version(h, sid, kl=None):
    r = [v for v in fix[h]["versions"] if v["series_id"] == sid and (kl is None or v["kl"] == kl)]
    return r[0]


def base_loss(h, sid, kl=None):
    v = version(h, sid, kl)
    b, _ = C8.exact_loss(v)
    return b, v


def d1_of(b):
    return float(b.assign(yr=b.date.dt.year).groupby("yr").q.mean().mean())


def custom_d1_h5():
    """T2S2.D1 h5: 3 зерна сырых, КЛ1 своим кодом по зерну, потери по зёрнам усредняются (как FIX)."""
    files = [[f"U/T2S2/D1_h5_s{s}.parquet"] for s in (42, 43, 44)]
    P = C8.panel_h(5)[["date", "ticker", "tp"]]
    qs, base = [], None
    for grp in files:
        d = pd.concat([C8._rawfile(p, 5) if False else None for p in grp]) if False else None
        raw = C8.rd(C8.G / grp[0]).rename(columns={"y": "rv", "F": "f"})[["date", "ticker", "rv", "f"]]
        raw = raw.sort_values(["date", "ticker"]).reset_index(drop=True).merge(P, on=["date", "ticker"], how="left", validate="1:1")
        f = raw.f.to_numpy() * C8.kl1(raw)
        y = raw.rv.to_numpy()
        qs.append(y / f - np.log(y / f) - 1)
        base = raw[["date", "ticker", "rv"]]
    b = base.assign(y=base.rv.to_numpy(), q=np.mean(qs, axis=0))
    b = b[(b.date >= C8.BEG) & (b.date <= C8.END) & (b.y > 0)]
    return b[["date", "ticker", "y", "q"]].reset_index(drop=True)


def custom_e1_h5():
    d = C8.rd(C8.G / "T1/T1c10.E1.KL1.full.h5.parquet")
    d = d.rename(columns={"rv": "y"})
    d["q"] = d.y / d.f - np.log(d.y / d.f) - 1
    d = d[(d.date >= C8.BEG) & (d.date <= C8.END) & (d.y > 0)]
    return d[["date", "ticker", "y", "q"]].reset_index(drop=True)


def dm(a, b, h):
    m = a[["date", "ticker", "q"]].merge(b[["date", "ticker", "q"]], on=["date", "ticker"], suffixes=("_a", "_b"))
    ni = m.groupby("ticker").size()
    m["w"] = (m.q_b - m.q_a) / (17 * m.ticker.map(ni))
    D = m.groupby("date").w.sum().sort_index()
    hln, p1, T, L = C8.dm_hln(D, h)
    ma = float(m.groupby("ticker").q_a.mean().mean()); mb = float(m.groupby("ticker").q_b.mean().mean())
    return dict(m17_hyb=ma, m17_base=mb, adv=100 * (1 - ma / mb), T=T, dm=hln, p1=p1, n=len(m))


rows = []
# ---- R10 h5: точные E1 и D1 (+ T3S2.R2 без изменений) ----
b5 = {}
b5["T1c10.E1 (KL1) R10-точная"] = custom_e1_h5()
b5["T2S2.D1 (KL1) R10-точная"] = custom_d1_h5()
b5["T3S2.R2 (KL1) точная"] = base_loss(5, "T3S2.R2")[0]
b5["T1-FULL-FINAL (KL1) R9-точная"] = base_loss(5, "T1-FULL-FINAL")[0]
b5["T2U.Kv.r2 (KL1) R9-точная"] = base_loss(5, "T2U.Kv.r2")[0]
for k, b in b5.items():
    sid = k.split()[0]
    v = [x for x in fix[5]["versions"] if x["series_id"] == sid and x["kl"] == "KL1"][0]
    print(f"h5 база {k}: М17 full мой {m17q(b):.9f} манифест m17_full_cal {v['m17_full_cal']}; D1 мой {d1_of(b):.9f} манифест {v['d1_full']}")
for ours in ("B0", "F5s"):
    for k, b in b5.items():
        r = dm(H[(5, ours)], b, 5)
        rows.append(dict(h=5, ours=ours, base=k, **r))
# часть 2022–2025
def part(d):
    return d[d.date >= "2022-01-01"]
for ours in ("B0", "F5s"):
    for k in ("T1c10.E1 (KL1) R10-точная", "T2S2.D1 (KL1) R10-точная", "T2U.Kv.r2 (KL1) R9-точная"):
        r = dm(part(H[(5, ours)]), part(b5[k]), 5)
        rows.append(dict(h="5(2022-25)", ours=ours, base=k, **r))
# ---- h1 ----
b1 = {}
for sid, kl in (("T1-FULL-FINAL", "KL1"), ("T2S5.S1", "KL1"), ("T3c5.F2f", "KL0"), ("T1S5.h1.Z.K1E1", "KL0")):
    try:
        b1[f"{sid} ({kl})"] = base_loss(1, sid, kl)[0]
    except Exception as e:
        print("h1 не загрузилось", sid, repr(e)[:200])
for k, b in b1.items():
    print(f"h1 база {k}: М17 {m17q(b):.6f}")
    rows.append(dict(h=1, ours="F", base=k, **dm(H[(1, "F")], b, 1)))
# ---- h22 ----
b22 = {}
for sid, kl in (("T1c10.J1b", "KL0"), ("T2S4.Kc", "KL0"), ("T3c3.F3", "KL0")):
    try:
        b22[f"{sid} ({kl})"] = base_loss(22, sid, kl)[0]
    except Exception as e:
        print("h22 не загрузилось", sid, repr(e)[:200])
for k, b in b22.items():
    print(f"h22 база {k}: М17 {m17q(b):.6f}")
    for ours in ("HS22s", "HS22ss"):
        rows.append(dict(h=22, ours=ours, base=k, **dm(H[(22, ours)], b, 22)))
res = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(res.round(6).to_string())
res.to_pickle(SC + "full_dm.pkl")
