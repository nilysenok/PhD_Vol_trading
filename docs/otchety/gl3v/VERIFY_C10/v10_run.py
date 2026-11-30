"""VERIFY_C10: сверка рядов, метрик, R1, DM, Холма с автором. Запуск из этого каталога после v10_gen.py (и v10_k2.py для g9):
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore v10_run.py [g1 g3 g5 g6 g7 g8 g9 g13]. Вывод — stdout и run_log.txt. Пакеты автора не импортируются."""
import io
import json
import math
import pickle
import re
import sys

import numpy as np
import pandas as pd

import v10_core as C

LOG = io.StringIO()
HERE = C.HERE
T4C10 = C.OT / "T4/C10"
WANT = set(sys.argv[1:]) or {"g1", "g3", "g5", "g6", "g7", "g8", "g9", "g13"}


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")


def load_gen(t):
    return pickle.loads((HERE / f"v10_gen_t{t}.pkl").read_bytes())


from v10_run_lib import dm_full, r1, decide_h1  # noqa: E402

A = {}
if WANT & {"g1", "g3", "g5", "g6", "g7", "g8", "g9"}:
    A["u"] = pickle.loads((C.T4 / "T4C10H1.unit_h1_O.pkl").read_bytes())["u"]
    A["full"] = pd.read_parquet(C.T4 / "T4C10H1.F.full_h1.parquet")
    A["c2"] = json.loads((C.T4 / "T4C10H1.C2k.full_h1.json").read_text(encoding="utf-8"))
KEY, B0U, UNIT1 = C.c8_unit(1)
SCOPE_NOTE = "dev: t+ <= 2021-12-31 (21454 строк); full: 2017–2025 (39488 строк)"

# ---------------- G1 ----------------
if "g1" in WANT:
    P("== G1: sha входов, выравнивание ==")
    bad = 0
    txt = (C.R / "models_v2/gl3v/t4c10/kadr10.py").read_text(encoding="utf-8")
    pin = dict(re.findall(r'"([^"\n]+\.parquet)":\s*"([0-9a-f]{64})"', txt))
    for rel, sha in pin.items():
        got = C.sha_file(C.G / rel)
        ok = got == sha
        bad += not ok
        P(f"  PIN kadr10 {rel}: {'совпал' if ok else 'РАСХОЖДЕНИЕ'}")
    txt7 = (C.R / "models_v2/gl3v/t4c7/inputs.py").read_text(encoding="utf-8")
    pin7 = dict(re.findall(r'"([^"\n]+\.parquet)":\s*"([0-9a-f]{64})"', txt7))
    for rel in ("KAL/KAL.XGB.KL2.dev.h1.parquet", "KAL/KAL.XGB.KL2.full.h1.parquet", "T3/T3c5.F2f.full.h1.s0.parquet"):
        ok = C.sha_file(C.G / rel) == pin7[rel]
        bad += not ok
        P(f"  PIN t4c7 {rel}: {'совпал' if ok else 'РАСХОЖДЕНИЕ'}")
    hs = C.FIX[1]["hybrid"]["series"]
    for path, sha in (hs.items() if isinstance(hs, dict) else []):
        ok = C.sha_file(C.R / path) == sha
        bad += not ok
        P(f"  FIX R8 h1 hybrid.series {path.split('/')[-1]}: {'= манифест' if ok else 'РАСХОЖДЕНИЕ'}")
    P(f"  расхождений всего: {bad}; FIX_h1.json release = {C.FIX[1].get('release')}")
    fr = C.frame("dev")
    ff = C.frame("full")
    P(f"  кадр dev {len(fr['key'])} строк, full {len(ff['key'])}; даты dev {fr['key']['date'].min().date()}…{fr['key']['date'].max().date()}, tp <= {fr['key']['tp'].max().date()}; full tp <= {ff['key']['tp'].max().date()}")
    chk = (fr["key"]["tp"] > fr["key"]["date"]).all() and fr["key"]["tp"].max() <= C.DEV_END
    P(f"  выравнивание: tp > d на всех строках и tp <= 2021-12-31 на dev: {bool(chk)}")
    dev_in_full = ff["key"].merge(fr["key"][["date", "ticker"]], on=["date", "ticker"])
    P(f"  dev-ключ целиком в full-ключе: {len(dev_in_full) == len(fr['key'])}; строк full с t+ > 2021-12-31: {int((ff['key']['tp'] > C.DEV_END).sum())}")
    P("  nan доля признаков dev:", {c: round(float(np.isnan(fr['X'][:, j]).mean()), 3) for j, c in enumerate(C.INT_COLS) if np.isnan(fr['X'][:, j]).any()})

# ---------------- G3 ----------------
G1_, G2_ = None, None
if WANT & {"g3", "g5", "g6", "g7", "g8"}:
    G1_, G2_ = load_gen(1), load_gen(2)
if "g3" in WANT:
    P("== G3: ряды dev своим кодом против автора (2 потока и 1 поток) ==")
    for nm in ("HG", "HGp", "INT", "INTn", "INTl", "INTg", "INTp", "INT+", "F1", "F1p", "F1l", "K", "B0"):
        a = np.asarray(A["u"]["series"][nm], float)
        d2 = int((C.bits(G2_["dev"][nm]) != C.bits(a)).sum())
        d1 = int((C.bits(G1_["dev"][nm]) != C.bits(a)).sum())
        d12 = int((C.bits(G1_["dev"][nm]) != C.bits(G2_["dev"][nm])).sum())
        P(f"  {nm:5s} 2 потока: различается строк {d2}; 1 поток: {d1}; 1 против 2 потоков: {d12}; max|Δ| 2п {np.abs(G2_['dev'][nm] - a).max():.1e}, 1п {np.abs(G1_['dev'][nm] - a).max():.1e}")
    P("  снимки R (точка, выигрыш блоков) HG по годам, мой код / автор:")
    for s, (_, ar) in zip(G2_["dev_snaps"]["HG"], A["u"]["snaps"]["HG"].iterrows()):
        P(f"    {s['year']}: active {s['active']} точка {s['point']:g} won {s['won']} n_dates {s['n_dates']} n_pairs {s['n_pairs']} | автор: point {ar['point']} blocks_won {ar['blocks_won'] if 'blocks_won' in ar else ar.get('won')} n_dates {ar['n_dates']}")
    for nm in ("INT", "INTn", "INTl", "INTg", "INTp", "HGp", "INT+"):
        mine = [(s["year"], s["point"], s["won"]) for s in G2_["dev_snaps"][nm]]
        P(f"    {nm}: " + ", ".join(f"{y}:{p:g}({w})" for y, p, w in mine))

# ---------------- G5 ----------------
if "g5" in WANT:
    P("== G5: full HG (2 потока и 1 поток) против `T4C10H1.F.full_h1.parquet` ==")
    fa = A["full"]
    ffr = C.frame("full")
    P(f"  ключ автора == мой ключ: {bool((fa['date'].to_numpy() == ffr['key']['date'].to_numpy()).all() and (fa['ticker'].to_numpy() == ffr['key']['ticker'].to_numpy()).all())}; строк {len(fa)}")
    for t, Gx in ((2, G2_), (1, G1_)):
        for col, mine in (("lnf", Gx["full"]["HG"]), ("lb0", Gx["full"]["B0"]), ("lk", Gx["full"]["K"])):
            dd = int((C.bits(mine) != C.bits(fa[col].to_numpy(float))).sum())
            P(f"  потоков {t}: {col}: различается строк {dd}, max|Δ| {np.abs(mine - fa[col].to_numpy(float)).max():.1e}")
    hg_f = G2_["full"]["HG"]
    dk = ffr["key"]
    sel = dk.merge(KEY[["date", "ticker"]].assign(i=np.arange(len(KEY))), on=["date", "ticker"], how="left")["i"].to_numpy()
    m = ~np.isnan(sel)
    dev_part = hg_f[m]
    unit_hg = np.asarray(A["u"]["series"]["HG"], float)[sel[m].astype(int)]
    P(f"  dev-часть full HG == ряд HG единицы dev: строк {int(m.sum())}, различий {int((C.bits(dev_part) != C.bits(unit_hg)).sum())}; ln F вне dev-ключа меняется (годы 2022+) {int((np.abs(hg_f[~m] - ffr['b0'][~m]) > 0).sum())} из {int((~m).sum())}")
    P("  снимки R full HG: " + ", ".join(f"{s['year']}:{s['point']:g}({s['won']})" for s in G2_["full_snaps"]["HG"]))
    # full-часть 2022–2025: dev-пул растёт; сверка d1 ≤ 2025
    cf = pd.read_csv(T4C10 / "C10_FULL.csv")
    P(f"  M17 full HG {C.m17_frame(dk, hg_f):.9f}; автор (C10_FULL.csv F) {cf[cf.series == 'F'].m17.iloc[0]:.9f}")

# ---------------- G6 ----------------
if "g6" in WANT:
    P("== G6: М17, D1, по годам и бумагам ==")
    sc = A["u"]["scores"]
    mx = 0.0
    for nm in ("B0", "K", "INT", "INTn", "INTl", "INTg", "INTp", "HG", "HGp", "INT+", "F1", "F1p", "F1l"):
        v = G2_["dev"][nm]
        m_, d_ = C.m17_frame(KEY, v), C.d1_frame(KEY, v)
        mx = max(mx, abs(m_ - sc[nm]["m17"]), abs(d_ - sc[nm]["d1"]))
        P(f"  dev {nm:5s} М17 {m_:.9f} (автор {sc[nm]['m17']:.9f}); D1 {d_:.9f} ({sc[nm]['d1']:.9f})")
    P(f"  max|Δ| М17/D1 dev: {mx:.1e}")
    c1 = np.asarray(A["u"]["series"]["C1k"], float)
    P(f"  C1k dev М17 {C.m17_frame(KEY, c1):.6f} (автор {sc['C1k']['m17']:.6f})")
    yrs = pd.read_csv(T4C10 / "C10_YEARS.csv").query("h==1").set_index("year")
    tick = pd.read_csv(T4C10 / "C10_TICK.csv").query("h==1").set_index("ticker")
    hg = G2_["dev"]["HG"]
    yb, yf = C.m17_years(KEY, G2_["dev"]["B0"]), C.m17_years(KEY, hg)
    tb, tf = C.per_ticker(KEY, G2_["dev"]["B0"]), C.per_ticker(KEY, hg)
    P(f"  C10_YEARS.csv max|Δ| {max(np.abs(yrs.B0 - yb).max(), np.abs(yrs.F - yf).max()):.1e}; C10_TICK.csv max|Δ| {max(np.abs(tick.B0 - tb).max(), np.abs(tick.F - tf).max(), np.abs(tick.delta_pct - 100 * (tf / tb - 1)).max()):.1e}")
    P("  по годам dev (B0 / HG / прирост %): " + "; ".join(f"{y}: {yb[y]:.4f}/{yf[y]:.4f}/{100 * (1 - yf[y] / yb[y]):+.2f}" for y in yb.index))
    ffr = C.frame("full")
    dk, hgf = ffr["key"], G2_["full"]["HG"]
    csv = pd.read_csv(T4C10 / "C10_FULL.csv").query("h==1").set_index("series")
    yr = dk["date"].dt.year.to_numpy()
    for sname, vv in (("B0", ffr["b0"]), ("K", ffr["lk"]), ("F", hgf)):
        m_, mn, mp, d1 = C.m17_frame(dk, vv), C.m17_frame(dk, vv, yr != 2022), C.m17_frame(dk, vv, yr >= 2022), C.d1_frame(dk, vv)
        r = csv.loc[sname]
        P(f"  full {sname}: М17 {m_:.9f} (Δ {abs(m_ - r.m17):.1e}); без 2022 {mn:.9f} (Δ {abs(mn - r.m17_no2022):.1e}); 2022–25 {mp:.9f} (Δ {abs(mp - r.m17_2022_25):.1e}); D1 {d1:.9f} (Δ {abs(d1 - r.d1):.1e})")
    P(f"  full F против B0: {100 * (C.m17_frame(dk, hgf) / C.m17_frame(dk, ffr['b0']) - 1):+.4f} % (автор {csv.loc['F'].vs_B0_pct:+.4f}); 2022–25: {100 * (C.m17_frame(dk, hgf, yr >= 2022) / C.m17_frame(dk, ffr['b0'], yr >= 2022) - 1):+.4f} % (автор {csv.loc['F'].vs_B0_part_pct:+.4f}); цель 0.300: {100 * (C.m17_frame(dk, hgf) / 0.3 - 1):+.2f} % (автор {csv.loc['F'].vs_goal_pct:+.2f})")
    yf_full = pd.read_csv(T4C10 / "C10_FULL_YEARS.csv").query("h==1").set_index("year")
    yb2, yh2 = C.m17_years(dk, ffr["b0"]), C.m17_years(dk, hgf)
    P(f"  C10_FULL_YEARS.csv max|Δ| {max(np.abs(yf_full.B0 - yb2).max(), np.abs(yf_full.F - yh2).max()):.1e}")
    P("  по годам full (B0 / HG / прирост %): " + "; ".join(f"{y}: {yb2[y]:.4f}/{yh2[y]:.4f}/{100 * (1 - yh2[y] / yb2[y]):+.2f}" for y in yb2.index))

# ---------------- G7 ----------------
if "g7" in WANT:
    P("== G7: R1 (а)–(е), порядок F1 -> HG -> INT, DM STAT_CARD; строки механизма ==")
    ser = G2_["dev"]
    rows, acc = decide_h1(KEY, ser)
    r1csv = pd.read_csv(T4C10 / "C10_R1.csv").query("h==1").set_index("name")
    ps = [rows[n]["p_dm"] for n in ("F1", "HG", "INT")]
    ph = C.holm(np.array(ps), 22)
    for i, nm in enumerate(("F1", "HG", "INT")):
        r, a = rows[nm], r1csv.loc[nm]
        P(f"  {nm}: adv {r['adv']:.4f}% (автор {a.adv_pct:.4f}); лет лучше {r['years_better']}/{int(a.years_better)}; худший {r['year_worst']:.4f}% ({a.year_worst_pct:.4f}); бумаг {r['tickers_better']}/{int(a.tickers_better)}; "
          f"p DM {r['p_dm']:.6f} ({a.p_dm:.6f}, Δ {abs(r['p_dm'] - a.p_dm):.1e}); Холм m=22 {ph[i]:.4f} ({a.p_holm_N:.4f}); SE {r['se_pct']:.4f} ({a.se_pct:.4f}); MDE {r['mde_pct']:.4f} ({a.mde_pct:.4f}); T {r['T']}")
        P(f"      (а){r['a']} (б){r['b']} (в){r['c']} (г){r['d']} (д){r['e42']} (е){r['f_ctl']} -> принята {r['passed']}; автор: a={a.a} b={a.b} c={a.c} d={a.d} e={a.e42} f={a.f_ctl} pass={a['pass']}")
        for cn, (mc, pc, ok) in r["ctl"].items():
            P(f"      контроль {cn}: М17 {mc:.6f}; p DM (контроль против ступени) {pc:.4f}; ступень не хуже по точке {ok}")
    P(f"  принята: {acc} (автор: HG)")
    mech = pd.read_csv(T4C10 / "C10_MECH.csv").query("h==1")
    for _, mr in mech.iterrows():
        base, alt = ser[mr.base], ser[mr.alt]
        r = dm_full(KEY, base, alt, 1)
        P(f"  механизм {mr.alt} к {mr.base}: adv {100 * (1 - C.m17_frame(KEY, alt) / C.m17_frame(KEY, base)):.4f}% (автор {mr.adv_pct:.4f}); p {r['p']:.6f} ({mr.p_dm:.6f}); SE {r['se_pct']:.4f} ({mr.se_pct:.4f}); MDE {r['mde_pct']:.4f} ({mr.mde_pct:.4f}); T {r['T']} ({mr['T']})")
    P("  p по годам-активным для HG против B0: " + str({y: round(100 * (1 - C.m17_years(KEY, ser['HG'])[y] / C.m17_years(KEY, ser['B0'])[y]), 3) for y in range(2017, 2022)}))

# ---------------- G8 ----------------
if "g8" in WANT:
    P("== G8: DM full против точных (FIX R8), Холм m = 9, бутстрап; HG против B0 по частям ==")
    auth = pd.read_csv(T4C10 / "C10_FULL_STATS.csv")
    ffr = C.frame("full")
    dk, hgf = ffr["key"], G2_["full"]["HG"]
    keyq = dk.assign(q=C.qlike(dk["y"].to_numpy(float), hgf))[["date", "ticker", "q"]]
    rows = []
    for model in ("HAR-J", "XGBoost", "LightGBM"):
        vv = C.C8.exact(1, model)
        if model == "XGBoost":                      # files_by_window full = dev + add, КЛ1 по закрытым парам — свой код (v10_xgb.py); C8.exact_loss берёт только add
            import v10_xgb as XG
            bl, _ = XG.xgb_s1_kl1(dk)
        else:
            bl, _ = C.C8.exact_loss(vv)
        D, mrg = C.C8.dt_series(keyq, bl[["date", "ticker", "q"]])
        hln, p1, T, L = C.C8.dm_hln(D, 1)
        pb = C.C8.boot_p(D, 1, np.random.default_rng(20261130))
        ka, kb = float(mrg.groupby("ticker").q_a.mean().mean()), float(mrg.groupby("ticker").q_b.mean().mean())
        part = mrg[mrg["date"].dt.year >= 2022]
        Dp, _ = C.C8.dt_series(keyq[keyq.date.dt.year >= 2022], bl[bl.date.dt.year >= 2022][["date", "ticker", "q"]])
        hlnp, p1p, Tp, Lp = C.C8.dm_hln(Dp, 1)
        rows.append(dict(model=model, base=f"{vv['series_id']} ({vv['kl']})", m17_hyb=ka, m17_base=kb, adv_pct=100 * (1 - ka / kb), T=T, dm_hln=hln, p1=p1, p_boot=pb,
                         adv_part=100 * (1 - part.groupby("ticker").q_a.mean().mean() / part.groupby("ticker").q_b.mean().mean()), p1_part=p1p))
    t = pd.DataFrame(rows)
    t["p_holm"] = C.holm(t.p1.to_numpy(), 9)
    t["p_boot_holm"] = C.holm(t.p_boot.to_numpy(), 9)
    t["status"] = np.where((t.p_holm < .05) & (t.p_boot < .05), "подтверждена по принятому критерию", np.where((t.p_holm < .05) | (t.p_boot < .05), "подтверждена частично", "не подтверждена"))
    t.to_csv(HERE / "v10_dm_full.csv", index=False)
    for _, me in t.iterrows():
        a = auth[auth.model == me.model].iloc[0]
        sd = (max(me.p_boot * (1 - me.p_boot), 1e-4) / 9999) ** .5 * 2 ** .5 * 3 + 2e-4
        P(f"  {me.model:8s} {me.base}: М17 F {me.m17_hyb:.6f} ({a.m17_hyb:.6f}) база {me.m17_base:.6f} ({a.m17_base:.6f}); adv {me.adv_pct:.3f} ({a.adv_pct:.3f}); T {me['T']} ({a['T']}); "
          f"DM* {me.dm_hln:.6f} ({a.dm_hln:.6f}, Δ {abs(me.dm_hln - a.dm_hln):.1e}); p1 {me.p1:.6f} ({a.p1:.6f}); Холм {me.p_holm:.6f} ({a.p_holm:.6f}); бут {me.p_boot:.4f} ({a.p_boot:.4f}, допуск {sd:.4f}, "
          f"{'в шуме' if abs(me.p_boot - a.p_boot) <= sd else 'ВНЕ шума'}); бут-Холм {me.p_boot_holm:.4f} ({a.p_boot_holm:.4f}); adv 2022–25 {me.adv_part:.3f} ({a.adv_part_pct:.3f}), p {me.p1_part:.5f} ({a.p1_part:.5f}); «{me.status}» / «{a.status}»")
    # HG против B0 и против ядра K на full, по частям
    for nm, base in (("B0", ffr["b0"]), ("K", ffr["lk"])):
        for lab, mk in (("full", np.ones(len(dk), bool)), ("2017–2021", dk["date"].dt.year.to_numpy() <= 2021), ("2022–2025", dk["date"].dt.year.to_numpy() >= 2022), ("без 2022", dk["date"].dt.year.to_numpy() != 2022)):
            kk = dk[mk].reset_index(drop=True)
            r = dm_full(kk, base[mk], hgf[mk], 1)
            P(f"  HG против {nm}, {lab}: adv {100 * (1 - C.m17_frame(kk, hgf[mk]) / C.m17_frame(kk, base[mk])):+.3f} %; p DM {r['p']:.5f}; T {r['T']}")
    yr = dk["date"].dt.year.to_numpy()
    yb2, yh2 = C.m17_years(dk, ffr["b0"]), C.m17_years(dk, hgf)
    P("  годов HG лучше B0 на full: " + str(int((yh2 < yb2).sum())) + " из " + str(len(yb2)) + "; бумаг лучше: " + str(int((C.per_ticker(dk, hgf) < C.per_ticker(dk, ffr['b0'])).sum())) + " из 17")
    P("  пометка автора «подтверждена» — по Холму m = 9 (3 строки) и бутстрапу: p_holm", [round(x, 5) for x in t.p_holm], "бут-Холм", [round(x, 4) for x in t.p_boot_holm])

# ---------------- G9: к2 ----------------
if "g9" in WANT:
    P("== G9: к2 (блочные перестановки признаков), свой расчёт ==")
    for scope in ("dev", "full"):
        fn = HERE / f"v10_k2_{scope}.pkl"
        if not fn.exists():
            P(f"  {scope}: нет {fn.name} (запустить v10_k2.py)")
            continue
        r = pickle.loads(fn.read_bytes())
        m = np.asarray(r["m17"])
        mf = r["m17_f"]
        n_le = int((m <= mf).sum())
        P(f"  {scope}: М17 F {mf:.6f}; перестановок {len(m)}; не хуже F — {n_le}; p = {(1 + n_le) / (len(m) + 1):.4f}; перест. min/med/max {m.min():.5f}/{np.median(m):.5f}/{m.max():.5f}; (F − min перест.) / sd перест. = {(mf - m.min()) / m.std():.2f}")
        if scope == "full":
            au = A["c2"]
            P(f"  автор full: n={au['n']} p {au['p']:.3f}; max|Δ М17_перест (seeds 1..{au['n']})| {np.abs(m[:au['n']] - np.array(au['m17_perm'])).max():.2e}")
        else:
            au = A["u"]["c2"]
            P(f"  автор dev: n={au['n']} p {au['p']:.3f}; max|Δ М17_перест (seeds 1..{au['n']})| {np.abs(m[:au['n']] - np.array(au['m17_perm'])).max():.2e}")
        z = (m - m.mean()) / m.std()
        P(f"  нормальное приближение: z(F) = {(mf - m.mean()) / m.std():.1f} sd ниже перестановочного среднего; ожидаемая ошибка р по 19 против 99 — разрешающая способность {1 / 20:.3f} против {1 / 100:.3f}")

# ---------------- G13: h22 ----------------
if "g13" in WANT:
    import v10_h22 as H
    P("== G13: h22 (HD22 против HS22; HD22L, HD22p) ==")
    gen = load_gen(2)
    s22 = gen["h22"]
    f22 = H.frame22("dev")
    B = pickle.loads((C.T4 / "T4C10H22.unit_h22_O.pkl").read_bytes())["u"]
    for k in ("B0", "M22", "DIR22", "HD22", "HD22L", "HD22p", "C1k"):
        P(f"  {k}: ряд побитно с автором {bool((C.bits(np.nan_to_num(s22[k])) == C.bits(np.nan_to_num(np.asarray(B['series'][k], float)))).all())}")
    key22 = f22["key"]
    r = r1(key22, 22, s22["B0"], s22["HD22"], {"HD22L": s22["HD22L"], "HD22p": s22["HD22p"]})
    r1csv = pd.read_csv(T4C10 / "C10_R1.csv").query("h==22").iloc[0]
    P(f"  HD22 к HS22: adv {r['adv']:.4f}% (автор {r1csv.adv_pct:.4f}); лет лучше {r['years_better']} ({int(r1csv.years_better)}); худший {r['year_worst']:.4f}% ({r1csv.year_worst_pct:.4f}); бумаг {r['tickers_better']} ({int(r1csv.tickers_better)}); p DM {r['p_dm']:.6f} ({r1csv.p_dm:.6f}); SE {r['se_pct']:.4f} ({r1csv.se_pct:.4f}); MDE {r['mde_pct']:.4f} ({r1csv.mde_pct:.4f})")
    P(f"      (а){r['a']} (б){r['b']} (в){r['c']} (г){r['d']} (д){r['e42']} (е){r['f_ctl']} -> принята {r['passed']}; автор: pass={r1csv['pass']} причина «{r1csv.reason}»")
    for cn, (mc, pc, ok) in r["ctl"].items():
        P(f"      контроль {cn}: М17 {mc:.6f}; p DM (контроль против ступени) {pc:.4f}; ступень не хуже по точке {ok}")
    mech = pd.read_csv(T4C10 / "C10_MECH.csv").query("h==22")
    for _, mr in mech.iterrows():
        if mr.base == "K" or mr.alt == "K":
            continue
        base, alt = s22[mr.base], s22[mr.alt]
        rr = dm_full(key22, base, alt, 22)
        P(f"  механизм {mr.alt} к {mr.base}: adv {100 * (1 - C.m17_frame(key22, alt) / C.m17_frame(key22, base)):.4f}% (автор {mr.adv_pct:.4f}); p {rr['p']:.6f} ({mr.p_dm:.6f}); SE {rr['se_pct']:.4f} ({mr.se_pct:.4f}); T {rr['T']} ({mr['T']})")
    yb, yf = C.m17_years(key22, s22["B0"]), C.m17_years(key22, s22["HD22"])
    ylc = C.m17_years(key22, s22["HD22L"])
    P("  по годам dev: " + "; ".join(f"{y}: B0 {yb[y]:.4f} HD22 {yf[y]:.4f} HD22L {ylc[y]:.4f}" for y in yb.index))
    P(f"  М17 dev: B0 {C.m17_frame(key22, s22['B0']):.6f} HD22 {C.m17_frame(key22, s22['HD22']):.6f} HD22L {C.m17_frame(key22, s22['HD22L']):.6f} HD22p {C.m17_frame(key22, s22['HD22p']):.6f} C1k {C.m17_frame(key22, s22['C1k']):.6f}")
    P(f"  κ_D по месяцам: ненулевых {int((s22['_kappa'] > 0).sum())} строк; max κ {s22['_kappa'].max():.2f}")
    # full h22: F ≡ B0 (HD22 не принята) — full не считался автором
    P("  F ≡ B0: HD22 не принята -> full не считался (авторский C10_FULL.md, разд. h = 22).")

with open(HERE / "run_log.txt", "a", encoding="utf-8") as fh:
    fh.write(LOG.getvalue())
