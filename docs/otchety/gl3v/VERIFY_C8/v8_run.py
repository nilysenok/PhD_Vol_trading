"""VERIFY_C8: сборка рядов dev/full своим кодом, сверка с автором, М17, DM, PIT, мутанты. Запуск из этого каталога: python3 -W ignore v8_run.py
Результаты печатаются в run_log.txt (и stdout); пакеты автора не импортируются."""
import io
import pickle
import re
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import v8_core as C

LOG = io.StringIO()


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.write(s + "\n")


R, G, T4 = C.R, C.G, C.T4
MOD = R / "models_v2/gl3v"

# ---------- 1. PIN-гейты ----------
def pins(path):
    t = (MOD / path).read_text(encoding="utf-8")
    return dict(re.findall(r'"([^"\n]+\.(?:parquet|pkl))":\s*"([0-9a-f]{64})"', t))


PIN7 = pins("t4c7/inputs.py")
PIN8U = pins("t4c8/inputs.py")
PIN8F = pins("t4c8/run_full.py")
P("== G1 PIN sha ==")
bad = 0
for nm, d, base in (("C7 ряды", PIN7, G), ("C8 единицы", PIN8U, T4), ("C8 full", PIN8F, T4)):
    for k, v in d.items():
        got = C.sha_file(base / k)
        ok = got == v
        bad += not ok
        if not ok:
            P("РАСХ", nm, k, got, v)
    P(nm, "файлов", len(d), "расхождений sha", bad)
P("всего расхождений PIN:", bad)

# ---------- архивные компоненты ----------
def unit(n):
    return pickle.loads((T4 / n).read_bytes())


def author_dev(h):
    u = unit(f"T4C8H{h}.unit_h{h}_O.pkl")["u"]
    k = u["key"][["date", "ticker", "tp", "y"]].copy()
    k["date"], k["tp"] = pd.to_datetime(k["date"]), pd.to_datetime(k["tp"])
    return k.assign(lnf=np.asarray(u["series"]["F"], float)), u


def author_full(h):
    return C.rd(T4 / f"T4C8H{h}.F.full_h{h}.parquet")


def build(h, scope):
    """Свой ряд ln F и компоненты. -> DataFrame date, ticker, y, tp, компоненты, lnf."""
    if h == 1:
        u5, u7 = unit("T4C5H1.unit_h1_O.pkl"), unit("T4C7H1.unit_h1_O.pkl")
        if scope == "dev":
            k = u7["key"][["date", "ticker", "tp", "y"]].copy()
            k5 = u5["key"][["date", "ticker", "tp", "y"]]
            assert (k.values == k5.values).all(), "ключи C5/C7 различаются"
            k["date"], k["tp"] = pd.to_datetime(k["date"]), pd.to_datetime(k["tp"])
            o = k.assign(lb0=np.asarray(u5["series"]["B0"], float), llin=np.asarray(u7["series"]["LIN"], float))
        else:
            key, s = pickle.loads((T4 / "T4C5H1.full_in_h1.pkl").read_bytes())
            k = key[["date", "ticker", "tp", "y"]].copy()
            k["date"], k["tp"] = pd.to_datetime(k["date"]), pd.to_datetime(k["tp"])
            lin = C.rd(T4 / "T4C8H1.LIN.full_h1.parquet")[["date", "ticker", "lnf"]].rename(columns={"lnf": "llin"})
            o = k.assign(lb0=np.asarray(s["B0"], float)).merge(lin, on=["date", "ticker"], how="inner")
            assert len(o) == len(k), "LIN full не покрывает ключ"
        o["lnf"] = 0.5 * o.lb0 + 0.5 * o.llin
        return o
    if h == 5:
        f0 = C.kal_lnf("KAL/KAL.HARC.KL1." + ("dev" if scope == "dev" else "full") + ".h5.parquet")
        seeds = (42, 43, 44)
        if scope == "dev":
            grp = [[f"T3/T3S2.R2.h5.s{s}.parquet"] for s in seeds]
        else:
            grp = [[f"T3/T3S2.R2.h5.s{s}.parquet", f"T3/T3S2.R2.full.h5.s{s}.parquet"] for s in seeds]
        L = C.raw_lnf(grp, 5, kl=True)
        o = C.inner([f0, L], ["lf0", "ll"])
        o["lnf"] = 0.5 * o.lf0 + 0.5 * o.ll
        return C.window(o, scope)
    X = C.raw_lnf([[f"U/T2S2/K3_h22_s{s}.parquet"] for s in (42, 43, 44)], 22)
    L = C.raw_lnf([["T3/T3c3.F3.full.h22.s0.parquet"]], 22)
    o = C.inner([X, L], ["lx", "ll"])
    o["lnf"] = 0.5 * o.lx + 0.5 * o.ll
    return C.window(o, scope)


def compare(mine, auth, comps, name):
    m = mine.merge(auth, on=["date", "ticker"], how="outer", suffixes=("", "_a"), indicator=True)
    both = m[m._merge == "both"]
    res = dict(n_mine=len(mine), n_auth=len(auth), only_mine=int((m._merge == "left_only").sum()), only_auth=int((m._merge == "right_only").sum()))
    res["max_dlnF"] = float(np.abs(both.lnf - both.lnf_a).max())
    res["n_bitwise"] = int((both.lnf.to_numpy() == both.lnf_a.to_numpy()).sum())
    res["dy_rel"] = float((np.abs(both.y - both.y_a) / both.y).max())
    res["tp_equal"] = bool((both.tp == both.tp_a).all())
    for c in comps:
        if c + "_a" in both:
            res["max_d_" + c] = float(np.abs(both[c] - both[c + "_a"]).max())
    P(f"  {name}: " + "; ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in res.items()))
    return res


MY = {}
AU = {}
CMP = {}
for scope in ("dev", "full"):
    for h in (1, 5, 22):
        P(f"== сборка h{h} {scope} ==")
        mine = build(h, scope)
        MY[h, scope] = mine
        if scope == "dev":
            auth, u = author_dev(h)
        else:
            auth = author_full(h)
        AU[h, scope] = auth
        comps = {1: ["lb0", "llin"], 5: ["lf0", "ll"], 22: ["lx", "ll"]}[h]
        CMP[h, scope] = compare(mine, auth.rename(columns={"y": "y", "lb0": "lb0"}), comps, f"h{h} {scope}")
        P(f"  sha ряда (мой / автора): {C.arr_sha(mine)[:16]} / {C.arr_sha(auth)[:16]}")

# компоненты dev, сверка с архивом C7: F0 h5 и ANC
u75 = unit("T4C7H5.unit_h5_O.pkl")
k = u75["key"].copy()
k["date"] = pd.to_datetime(k["date"])
d5 = k.assign(F0=np.asarray(u75["series"]["F0"], float), ANC=np.asarray(u75["series"]["ANC"], float)).merge(MY[5, "dev"], on=["date", "ticker"])
P("h5 dev: max|ln F0 архива - мой lf0| =", float(np.abs(d5.F0 - d5.lf0).max()), "; ANC==F0:", bool((d5.ANC == d5.F0).all()), "; строк", len(d5), "из", len(k))
# B0 full h22 == L
key22, s22 = pickle.loads((T4 / "T4C5H22.full_in_h22.pkl").read_bytes())
b22 = key22[["date", "ticker"]].assign(b0=np.asarray(s22["B0"], float))
b22["date"] = pd.to_datetime(b22["date"])
b22 = b22.merge(MY[22, "full"], on=["date", "ticker"])
P("h22 full: max|B0 снимка - мой ln L| =", float(np.abs(b22.b0 - b22.ll).max()), "строк", len(b22))

# ---------- 5. dev-часть full = dev-единица (побитно) ----------
P("== dev-часть full против dev-единицы ==")
DEVPART = {}
for h in (1, 5, 22):
    for who, full, dev in (("автор", AU[h, "full"], AU[h, "dev"]), ("мой", MY[h, "full"], MY[h, "dev"])):
        m = dev.merge(full, on=["date", "ticker"], how="left", suffixes=("_d", "_f"))
        miss = int(m.lnf_f.isna().sum())
        neq = int((m.lnf_d.to_numpy() != m.lnf_f.to_numpy()).sum())
        P(f"  h{h} {who}: строк dev {len(m)}, нет в full {miss}, не побитно равны {neq}, max|Δ| {np.nanmax(np.abs(m.lnf_d - m.lnf_f)):.3g}")
        DEVPART[h, who] = (len(m), miss, neq)
    # LIN full dev-часть против архива C7 (h1)
u7 = unit("T4C7H1.unit_h1_O.pkl")
k = u7["key"].copy()
k["date"] = pd.to_datetime(k["date"])
lk = k.assign(lin7=np.asarray(u7["series"]["LIN"], float)).merge(MY[1, "full"], on=["date", "ticker"], how="left")
P("  h1 LIN full, dev-часть против архива C7: нет", int(lk.llin.isna().sum()), "не побитно", int((lk.lin7.to_numpy() != lk.llin.to_numpy()).sum()))

# ---------- 3. М17 ----------
P("== М17 ==")
M = {}
for scope in ("dev", "full"):
    for h in (1, 5, 22):
        for who, D in (("мой", MY), ("автор", AU)):
            d = D[h, scope]
            m17, d1 = C.m17_of(d)
            part = C.m17_of(d, mask=(d.date >= "2022-01-01"))[0] if scope == "full" else float("nan")
            M[h, scope, who] = (m17, d1, part)
            P(f"  h{h} {scope} {who}: М17 {m17:.6f} D1 {d1:.6f} 2022-2025 {part:.6f}")

# компоненты full: B0, LIN, F0, L, X
P("== М17 компонент (full) ==")
comp_m = {}
for h, cs in ((1, ["lb0", "llin"]), (5, ["lf0", "ll"]), (22, ["lx", "ll"])):
    for c in cs:
        d = MY[h, "full"]
        comp_m[h, c] = (C.m17_of(d, c), C.m17_of(d, c, mask=(d.date >= "2022-01-01"))[0])
        P(f"  h{h} {c}: М17 {comp_m[h, c][0][0]:.6f}, 2022-2025 {comp_m[h, c][1]:.6f}")

# сверка с C8_FULL.csv
cf = pd.read_csv(R / "docs/otchety/gl3v/T4/C8/C8_FULL.csv")
P("== сверка М17 с C8_FULL.csv ==")
mx = 0
for _, r in cf.iterrows():
    h = int(r.h)
    if r.series == "F":
        mm = M[h, "full", "мой"]
    else:
        col = {("B0", 1): "lb0", ("LIN", 1): "llin", ("B0", 5): "lanc", ("F0", 5): "lf0", ("L", 5): "ll", ("B0", 22): "ll", ("X", 22): "lx"}[(r.series, h)]
        d = MY[h, "full"].copy()
        if col == "lanc":  # ANC full — компонент автора (T4C7H5.ANC.full), читается как данные из его ряда F.full
            d = d.merge(AU[5, "full"][["date", "ticker", "lanc"]], on=["date", "ticker"])
        mm = (C.m17_of(d, col)[0], C.m17_of(d, col)[1], C.m17_of(d, col, mask=(d.date >= "2022-01-01"))[0])
    dd = (abs(mm[0] - r.m17), abs(mm[1] - r.d1), abs(mm[2] - r.m17_2022_25))
    mx = max(mx, *dd)
    P(f"  h{h} {r.series}: мой {mm[0]:.6f}/{mm[1]:.6f}/{mm[2]:.6f} автор {r.m17:.6f}/{r.d1:.6f}/{r.m17_2022_25:.6f} max|Δ| {max(dd):.2e}")
P("  max |Δ| по всем строкам C8_FULL.csv:", mx)

# ---------- DM dev против B0 ----------
P("== DM dev против B0 ==")
DEVDM = {}


def dm_rule(x, h):
    """DM правила R1 (г) dev (лаг max(h-1,1), ddof=1, N(0,1), одностор.) — для сверки с C8_DEV.md; свой код."""
    x = np.asarray(x, float)
    lag = max(h - 1, 1)
    v = float(np.var(x, ddof=1))
    for k in range(1, lag + 1):
        a, b = x[k:], x[:-k]
        v += 2 * (1 - k / (lag + 1)) * float(np.sum((a - a.mean()) * (b - b.mean())) / (len(a) - 1))
    t = x.mean() / np.sqrt(v / len(x))
    from scipy import stats as ss
    return float(t), float(ss.norm.sf(t))


k75 = u75["key"].copy()
k75["date"] = pd.to_datetime(k75["date"])
anc = k75.assign(lanc=np.asarray(u75["series"]["ANC"], float))[["date", "ticker", "lanc"]]
MY[5, "dev"] = MY[5, "dev"].merge(anc, on=["date", "ticker"], how="left")
P("  h5 dev: ANC найден у всех строк:", bool(MY[5, "dev"].lanc.notna().all()))
for h, b in ((1, "lb0"), (5, "lanc"), (22, "ll")):
    d = MY[h, "dev"]
    a = d.assign(q=C.qlike_ln(d.y.to_numpy(), d.lnf.to_numpy()))[["date", "ticker", "q"]]
    bq = d.assign(q=C.qlike_ln(d.y.to_numpy(), d[b].to_numpy()))[["date", "ticker", "q"]]
    D, mm = C.dt_series(a, bq)
    hln, p1, T, L = C.dm_hln(D, h)
    xr = (mm.q_b - mm.q_a).groupby(mm.date).mean().sort_index().to_numpy()
    tr, pr = dm_rule(xr, h)
    ma, mb = C.m17_of(d)[0], C.m17_of(d, b)[0]
    DEVDM[h] = (ma, mb, 100 * (mb - ma) / mb, hln, p1, T, L, tr, pr)
    P(f"  h{h}: М17 F {ma:.4f} B0 {mb:.4f} adv {100 * (mb - ma) / mb:+.2f} %; STAT_CARD (D_t, HLN, t): DM* {hln:.3f} p1 {p1:.4f} T {T} L {L}; правило R1 dev (дневное среднее, N(0,1)): t {tr:.3f} p1 {pr:.4f}")

# ---------- DM full против точных ----------
P("== DM full против точных (FIX) ==")
rng = np.random.default_rng(20261129)
rows = []
for h in (1, 5, 22):
    d = MY[h, "full"]
    a = d.assign(q=C.qlike_ln(d.y.to_numpy(), d.lnf.to_numpy()))[["date", "ticker", "q"]]
    for model in ("HAR-J", "XGBoost", "LightGBM"):
        v = C.exact(h, model)
        bl, _ = C.exact_loss(v)
        D, m = C.dt_series(a, bl[["date", "ticker", "q"]])
        hln, p1, T, L = C.dm_hln(D, h)
        pb = C.boot_p(D, h, rng)
        # М17 на общих ключах
        ka = m.groupby("ticker").q_a.mean().mean()
        kb = m.groupby("ticker").q_b.mean().mean()
        part = m[m.date >= "2022-01-01"]
        adv_part = 100 * (1 - part.groupby("ticker").q_a.mean().mean() / part.groupby("ticker").q_b.mean().mean())
        rows.append(dict(h=h, model=model, base=f"{v['series_id']} ({v['kl']})", m17_hyb=ka, m17_base=kb, adv_pct=100 * (1 - ka / kb), T=T, L=L, dm_hln=hln, p1=p1, p_boot=pb, adv_part=adv_part))
t = pd.DataFrame(rows)
t["p_holm"] = C.holm(t.p1.to_numpy())
t["p_boot_holm"] = C.holm(t.p_boot.to_numpy())
t["status"] = np.where((t.p_holm < .05) & (t.p_boot < .05), "подтверждена", np.where((t.p_holm < .05) | (t.p_boot < .05), "частично", "не подтверждена"))
pd.set_option("display.width", 250)
P(t.to_string())
t.to_csv("v8_dm_full.csv", index=False)
cs = pd.read_csv(R / "docs/otchety/gl3v/T4/C8/C8_FULL_STATS.csv")
P("== сверка DM full с C8_FULL_STATS.csv ==")
for _, r in cs.iterrows():
    me = t[(t.h == r.h) & (t.model == r.model)].iloc[0]
    sd = (max(me.p_boot * (1 - me.p_boot), 1e-4) / 9999) ** .5 * 2 ** .5 * 3 + 2e-4
    P(f"  h{r.h} {r.model}: m17_hyb Δ{abs(me.m17_hyb - r.m17_hyb):.1e} m17_base Δ{abs(me.m17_base - r.m17_base):.1e} adv Δ{abs(me.adv_pct - r.adv_pct):.1e} T {me['T']}/{r['T']} "
      f"dm Δ{abs(me.dm_hln - r.dm_hln):.1e} p1 {me.p1:.5g}/{r.p1:.5g} holm {me.p_holm:.5g}/{r.p_holm:.5g} boot {me.p_boot:.4f}/{r.p_boot:.4f} (допуск {sd:.4f}, "
      f"{'в шуме' if abs(me.p_boot - r.p_boot) <= sd else 'ВНЕ шума'}) adv_part Δ{abs(me.adv_part - r.adv_part_pct):.1e} статус мой «{me.status}» / автор «{r.status}»")

# ---------- PIT и мутанты ----------
P("== PIT и мутанты ==")
# (а) строго tp > date на всех строках, ключ единый
for h in (1, 5, 22):
    for sc in ("dev", "full"):
        d = MY[h, sc]
        P(f"  h{h} {sc}: tp>date у всех строк: {bool((d.tp > d.date).all())}; дублей ключа: {int(d.duplicated(['date', 'ticker']).sum())}")
# (б) усечение: ln F строки d не зависит от компонент после d (точечное объединение) — пересборка из компонент, усечённых датой D
for h in (1, 5, 22):
    d = MY[h, "full"]
    comps = {1: ["lb0", "llin"], 5: ["lf0", "ll"], 22: ["lx", "ll"]}[h]
    ok = True
    for D in ("2019-06-28", "2022-03-31"):
        tr = d[d.date <= D]
        ok &= bool((0.5 * tr[comps[0]].to_numpy() + 0.5 * tr[comps[1]].to_numpy() == tr.lnf.to_numpy()).all())
    P(f"  h{h}: пул строки d использует только компоненты строки d (усечение по датам): {ok}")
# (в) КЛ1 (PIT): множитель на дату D по усечённому ряду = по полному; мутант: пары tp <= d+5 дней
P("  КЛ1 R2 h5: PIT-усечение и мутант")
Pn = C.panel_h(5)[["date", "ticker", "tp"]]
fl = C._rawfile(G / "T3/T3S2.R2.h5.s42.parquet", 5)
fl2 = C._rawfile(G / "T3/T3S2.R2.full.h5.s42.parquet", 5)
full = pd.concat([fl, fl2]).sort_values(["date", "ticker"]).merge(Pn, on=["date", "ticker"]).reset_index(drop=True)
kf = C.kl1(full)
mism = 0
for D in ("2018-06-29", "2020-03-31", "2023-06-30"):
    cut = full[full.date <= D].copy()
    kc = C.kl1(cut)
    mism += int((kc != kf[: len(cut)]).sum())
P("   строк с различием при усечении по дате D (должно быть 0):", mism)
kmut = C.kl1(full, lag=7)
P("   мутант КЛ1 с парами tp <= d+7: строк с отличием:", int((kmut != kf).sum()), "из", len(kf))
# (г) мутант LIN со строки d+1 (h1) и аналоги h5, h22
for h, comp in ((1, "llin"), (5, "ll"), (22, "ll")):
    for sc in ("dev", "full"):
        d = MY[h, sc].sort_values(["ticker", "date"]).copy()
        d["mut"] = d.groupby("ticker")[comp].shift(-1)
        other = {1: "lb0", 5: "lf0", 22: "lx"}[h]
        d = d.dropna(subset=["mut"])
        lm = 0.5 * d[other] + 0.5 * d["mut"]
        dmax = float(np.abs(lm - d.lnf).max())
        mu = d.assign(lnf=lm)
        m_m, m_t = C.m17_of(mu)[0], C.m17_of(d)[0]
        P(f"  мутант «{comp} со строки d+1», h{h} {sc}: max|Δ ln F| {dmax:.3f}; строк с отличием {int((lm != d.lnf).sum())} из {len(d)}; М17 {m_m:.4f} против {m_t:.4f}")
        MY["mut", h, sc] = (dmax, m_m, m_t)

open("run_log.txt", "w", encoding="utf-8").write(LOG.getvalue())
pickle.dump(dict(M=M, CMP=CMP, DEVDM=DEVDM, DEVPART=DEVPART, shas={(h, sc): (C.arr_sha(MY[h, sc]), C.arr_sha(AU[h, sc])) for h in (1, 5, 22) for sc in ("dev", "full")}),
            open("v8_result.pkl", "wb"))
P("done", time.strftime("%d.%m %H:%M"))
