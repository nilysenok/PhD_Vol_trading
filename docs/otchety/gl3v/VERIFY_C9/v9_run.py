"""VERIFY_C9: сборка рядов dev/full своим кодом, сверка с автором, М17, R1, DM, Холм, бутстрап, к2, PIT-мутанты, диагностики.
Запуск из этого каталога: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore v9_run.py [блоки: g1 g3 g4 g5 g6 g7 g8 g9 g10 g11]. Вывод — stdout и run_log.txt.
Пакеты автора не импортируются."""
import io
import json
import pickle
import re
import sys
import time

import numpy as np
import pandas as pd

import v9_core as C

LOG = io.StringIO()
OUT = C.HERE


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")


T4C9 = C.OT / "T4/C9"
MOD = C.R / "models_v2/gl3v"
WANT = set(sys.argv[1:]) or {"g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8", "g9", "g10", "g11"}
RES = {}
t0 = time.time()
R5 = lambda x: float(x)  # noqa: E731

# ---------------- входы ----------------
K1, B1, U1 = C.c8_unit(1)
K5, B5, U5 = C.c8_unit(5)
K22, B22, U22 = C.c8_unit(22)
KEY = {1: K1, 5: K5, 22: K22}
TK = {h: C.codes(KEY[h]["ticker"]) for h in KEY}
DN = {h: KEY[h]["date"].to_numpy("datetime64[ns]") for h in KEY}
TPN = {h: KEY[h]["tp"].to_numpy("datetime64[ns]") for h in KEY}
P1c = 0.5 * (np.asarray(U1["col"]["lf0"], float) + np.asarray(U1["col"]["ll"], float))      # пул ядер h1 (для абляций A1, A2)
HH5, ok_hh = C.join_by_date(K5, K1, B1, B5)
P1_5, ok_p1 = C.join_by_date(K5, K1, P1c, B5)
P5_22, ok_p5 = C.join_by_date(K22, K5, B5, B22)
A9 = {h: C.load_unit(C.T4 / f"T4C9H{h}.unit_h{h}_O.pkl") for h in (1, 5, 22)}


def mine_dev(h):
    if h == 1:
        return C.ladder(1, K1, TK[1], DN[1], B1)
    if h == 5:
        return C.ladder(5, K5, TK[5], DN[5], B5, hh=HH5, p1=P1_5)
    return C.ladder(22, K22, TK[22], DN[22], B22, p5=P5_22)


# ---------------- G1 ----------------
if "g1" in WANT:
    P("== G1: PIN sha входов C8 и чтение рядов C9 ==")
    txt = (MOD / "t4c9/kadr9.py").read_text(encoding="utf-8")
    pin = dict(re.findall(r'"([^"\n]+\.(?:parquet|pkl))":\s*"([0-9a-f]{64})"', txt))
    bad = 0
    for h in (1, 5, 22):
        hs = C.FIX[h]["hybrid"]["series"]
        for path, sha in (hs.items() if isinstance(hs, dict) else []):
            got = C.sha_file(C.R / path)
            nm = path.split("/")[-1]
            ok = got == sha
            bad += not ok
            P(f"  FIX h{h} hybrid.series {nm}: sha {'= манифест' if ok else 'РАСХОЖДЕНИЕ'}; в PIN автора: " + (str(pin.get(nm) == got) if nm in pin else "нет в PIN"))
    for name, sha in pin.items():
        got = C.sha_file(C.T4 / name)
        if got != sha:
            bad += 1
            P("  РАСХОЖДЕНИЕ PIN", name)
    P(f"  PIN автора: {len(pin)} файлов; расхождений всего: {bad}")
    RES["g1_bad"] = bad
    P("  ряды C9:", {f.name: C.sha_file(f)[:12] for f in sorted(C.T4.glob("T4C9H*"))})

# ---------------- G2 ----------------
if "g2" in WANT:
    P("== G2: выравнивание цели и ключей ==")
    pan = pd.read_parquet(C.R / "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"], filters=[("date", "<", pd.Timestamp("2026-03-01"))])
    pan["date"] = pd.to_datetime(pan["date"])
    pan = pan[pan.ticker.isin(C.C8.TK)].sort_values(["ticker", "date"]).reset_index(drop=True)
    bad2 = 0
    for h, K in KEY.items():
        pp = pan.copy()
        pp["tp"] = pp.groupby("ticker").date.shift(-h)
        m = K.merge(pp[["date", "ticker", "tp", "rv"]], on=["date", "ticker"], how="left", suffixes=("", "_p"))
        rvtp = K.merge(pan.rename(columns={"date": "tp", "rv": "rv_tp"})[["tp", "ticker", "rv_tp"]], on=["tp", "ticker"], how="left")
        n_tp = int((m["tp"] != m["tp_p"]).sum())
        n_y = int((~np.isclose(K["y"].to_numpy(), rvtp["rv_tp"].to_numpy(), rtol=1e-9)).sum())
        n_late = int((K["tp"] <= K["date"]).sum() + (K["tp"] > C.DEV_END).sum() + (K["date"] > C.DEV_END).sum())
        bad2 += n_tp + n_y + n_late
        P(f"  h{h} dev: строк {len(K)}; tp != date+{h} сессий панели: {n_tp}; y != RV(tp): {n_y}; tp<=d или >2021-12-31: {n_late}")
    P(f"  вход другого горизонта на dev: HH½ в h5 {int(ok_hh.sum())}/{len(ok_hh)}; P1 {int(ok_p1.sum())}/{len(ok_p1)}; P5½ в h22 {int(ok_p5.sum())}/{len(ok_p5)}")
    # y входа и y кадра различны (разные цели): доказательство того, что смешиваются прогнозы, а не цели
    m = K5.merge(K1, on=["date", "ticker"], suffixes=("_5", "_1"))
    P(f"  h5 vs h1 по (date,ticker): строк {len(m)}; y5 == y1 в {int(np.isclose(m.y_5, m.y_1, rtol=1e-9).sum())} (разные цели: RV(d+5) vs RV(d+1)); tp5 > tp1 везде: {bool((m.tp_5 > m.tp_1).all())}")
    m = K22.merge(K5, on=["date", "ticker"], suffixes=("_22", "_5"))
    P(f"  h22 vs h5 по (date,ticker): строк {len(m)}; y22 == y5 в {int(np.isclose(m.y_22, m.y_5, rtol=1e-9).sum())}; tp22 > tp5 везде: {bool((m.tp_22 > m.tp_5).all())}")
    RES["g2_bad"] = bad2
    P(f"  нарушений выравнивания: {bad2}")

# ---------------- G3 ----------------
MINE = {h: mine_dev(h) for h in (1, 5, 22)} if (WANT & {"g3", "g4", "g6", "g7", "g9", "g10", "g11"}) else {}
if "g3" in WANT:
    P("== G3: ряды dev (без R) побитно ==")
    for h in (1, 5, 22):
        ser = A9[h]["series"]
        for nm, v in MINE[h].items():
            a = np.asarray(ser[nm], float)
            nb = int((C.bits(v) != C.bits(a)).sum())
            P(f"  h{h} {nm}: строк {len(v)}; побитно различается {nb}; max|d| {np.abs(v - a).max():.1e}; sha ряда {C.arr_sha(v)[:12]}")
            RES[f"g3_{h}_{nm}"] = (nb, C.arr_sha(v))
        # ключи единицы C9 = ключи C8
        k9 = C.key_of(A9[h])
        P(f"  h{h}: ключ единицы C9 == ключ C8 (date, ticker, tp, y): {bool((k9.values == KEY[h].values).all())}")
        base9 = np.asarray(A9[h]["series"]["B0"], float)
        P(f"  h{h}: B0 единицы C9 == F единицы C8 побитно: {bool((C.bits(base9) == C.bits({1: B1, 5: B5, 22: B22}[h])).all())}")

# ---------------- G4 ----------------
if "g4" in WANT:
    P("== G4: процедура R (F5cs, F5csp), свой код ==")
    t1 = time.time()
    st = C.pit_state(K5, TK[5], DN[5])
    stp = C.shifted(st, TK[5], DN[5], fill=1.0).astype(int)
    P(f"  состояние σ: доли {np.bincount(st, minlength=3) / len(st)}; время {time.time() - t1:.0f} с")
    a_state = A9[5]["col"] if "state" in A9[5]["col"] else None
    out, snaps = C.f5cs_walk(K5, TK[5], DN[5], TPN[5], B5, HH5, st)
    outp, snapsp = C.f5cs_walk(K5, TK[5], DN[5], TPN[5], B5, HH5, stp)
    RES["f5cs"], RES["f5csp"] = out, outp
    for nm, v, sn in (("F5cs", out, snaps), ("F5csp", outp, snapsp)):
        a = np.asarray(A9[5]["series"][nm], float)
        P(f"  {nm}: max|мой − автора| ln F {np.abs(v - a).max():.2e}; побитно {int((C.bits(v) == C.bits(a)).sum())}/{len(v)}; М17 мой {C.m17_frame(K5, v):.6f} автора {C.m17_frame(K5, a):.6f}")
        at = A9[5]["snaps"][nm].reset_index(drop=True)
        mine = pd.DataFrame([dict(D=str(np.datetime_as_string(s["D"], unit="D")), active=bool(s["active"]), lam=float(s["lam"]), won=int(s["won"]), d0=float(s["theta"][0]), d1=float(s["theta"][1]),
                                  d2=float(s["theta"][2]), n_dates=int(s["n_dates"]), n_pairs=int(s["n_pairs"])) for s in sn])
        same = (mine[["D", "active", "won", "n_dates", "n_pairs"]].values == at[["D", "active", "won", "n_dates", "n_pairs"]].values).all() and np.allclose(mine.lam, at.lam) \
            and np.abs(mine[["d0", "d1", "d2"]].values - at[["d0", "d1", "d2"]].values).max() < 1e-9
        P(f"  {nm}: месяцев {len(mine)}; снимки (D, active, won, n_dates, n_pairs, lam, θ до 1e-9) совпали: {bool(same)}; активных {int(mine.active.sum())}, с точкой {int((mine.lam > 0).sum())}")
        RES[f"g4_{nm}"] = float(np.abs(v - a).max())

# ---------------- G5: full ----------------
FULL = {}
if WANT & {"g5", "g6", "g8", "g9", "g10", "g11"}:
    f1, f5, f22 = C.c8_full(1), C.c8_full(5), C.c8_full(22)
    FK5 = f5[["date", "ticker", "y", "tp"]].reset_index(drop=True)
    FK22 = f22[["date", "ticker", "y", "tp"]].reset_index(drop=True)
    HHf, okf5 = C.join_by_date(FK5, f1, f1["lnf"], f5["lnf"].to_numpy())
    P5f, okf22 = C.join_by_date(FK22, f5, f5["lnf"], f22["lnf"].to_numpy())
    FULL = dict(f1=f1, f5=f5, f22=f22, FK5=FK5, FK22=FK22, HHf=HHf, P5f=P5f, okf5=okf5, okf22=okf22,
                F5c=C.f5c(f5["lnf"].to_numpy(), HHf), HS22=C.hs22(f22["lnf"].to_numpy(), P5f))
if "g5" in WANT:
    P("== G5: full F5c (h5), HS22 (h22) ==")
    for h, nm, key in ((5, "F5c", "F5c"), (22, "HS22", "HS22")):
        a = pd.read_parquet(C.T4 / f"T4C9H{h}.F.full_h{h}.parquet")
        a["date"], a["tp"] = pd.to_datetime(a["date"]), pd.to_datetime(a["tp"])
        K = FULL["FK5"] if h == 5 else FULL["FK22"]
        ok_in = FULL["okf5"] if h == 5 else FULL["okf22"]
        same_key = bool((a[["date", "ticker"]].values == K[["date", "ticker"]].values).all())
        v = FULL[key]
        nb = int((C.bits(v) != C.bits(a["lnf"].to_numpy())).sum())
        P(f"  h{h} {nm}: строк {len(v)}; ключи (date,ticker) совпали: {same_key}; побитно различается {nb}; вход другого горизонта у {int(ok_in.sum())}/{len(ok_in)}; sha {C.arr_sha(v)[:16]}")
        miss = K[~ok_in]
        P(f"    строки без входа: {len(miss)}", miss[["date", "ticker", "tp"]].astype(str).values.tolist())
        # dev-часть full = dev-единица
        u = A9[h]["series"]["F"]
        kd = C.key_of(A9[h])
        mm = kd[["date", "ticker"]].merge(pd.DataFrame({"date": K["date"], "ticker": K["ticker"], "v": v}), on=["date", "ticker"], how="left")
        P(f"    dev-часть full == F единицы dev побитно: {bool((C.bits(mm.v.to_numpy()) == C.bits(np.asarray(u, float))).all())} (строк dev {len(kd)})")
        RES[f"g5_{h}"] = (nb, C.arr_sha(v), int(ok_in.sum()))
    # B0/вход в файле автора = C8
    for h, comp, col in ((5, "lhh", None), (22, "lp5", None)):
        a = pd.read_parquet(C.T4 / f"T4C9H{h}.F.full_h{h}.parquet")
        bb = FULL["f5"]["lnf"].to_numpy() if h == 5 else FULL["f22"]["lnf"].to_numpy()
        P(f"  h{h}: lb0 файла автора == C8 lnf побитно: {bool((C.bits(a['lb0']) == C.bits(bb)).all())}; {comp} файла автора == мой вход: {bool((C.bits(a[comp]) == C.bits(FULL['HHf'] if h == 5 else FULL['P5f'])).all())}")

# ---------------- G6: М17 ----------------
if "g6" in WANT:
    P("== G6: М17, D1 ==")
    # dev: unit scores автора
    for h in (1, 5, 22):
        sc = A9[h]["scores"]
        ser = {**{"B0": {1: B1, 5: B5, 22: B22}[h]}, **MINE[h]}
        if h == 5:
            ser |= {"F5cs": RES.get("f5cs"), "F5csp": RES.get("f5csp")}
        ser["C1k"] = np.asarray(A9[h]["series"]["C1k"], float)
        for nm, v in ser.items():
            if v is None or nm not in sc:
                continue
            m, d1 = C.m17_frame(KEY[h], v), C.d1_frame(KEY[h], v)
            P(f"  dev h{h} {nm}: М17 {m:.9f} (автор {sc[nm]['m17']:.9f}, Δ {abs(m - sc[nm]['m17']):.1e}); D1 {d1:.9f} (Δ {abs(d1 - sc[nm]['d1']):.1e})")
            RES[f"g6_dev_{h}_{nm}"] = (m, d1)
    # full
    for h, nm, K, v in ((5, "F5c", FULL["FK5"], FULL["F5c"]), (22, "HS22", FULL["FK22"], FULL["HS22"])):
        b0 = FULL["f5"]["lnf"].to_numpy() if h == 5 else FULL["f22"]["lnf"].to_numpy()
        comp = FULL["HHf"] if h == 5 else FULL["P5f"]
        csv = pd.read_csv(T4C9 / "C9_FULL.csv")
        csv = csv[csv.h == h].set_index("series")
        yr = K["date"].dt.year.to_numpy()
        for sname, vv in (("B0", b0), ("HH½" if h == 5 else "P5½", comp), ("F", v)):
            m = C.m17_frame(K, vv)
            m_no = C.m17_frame(K, vv, yr != 2022)
            m_p = C.m17_frame(K, vv, yr >= 2022)
            d1 = C.d1_frame(K, vv)
            r = csv.loc[sname]
            P(f"  full h{h} {sname}: М17 {m:.9f} (Δ {abs(m - r.m17):.1e}); без 2022 {m_no:.9f} (Δ {abs(m_no - r.m17_no2022):.1e}); 2022–25 {m_p:.9f} (Δ {abs(m_p - r.m17_2022_25):.1e}); D1 {d1:.9f} (Δ {abs(d1 - r.d1):.1e})")
            RES[f"g6_full_{h}_{sname}"] = (m, m_no, m_p, d1)

if "g6" in WANT:
    P("== G6b: таблицы по годам/бумагам dev и реестр (регистрация до счёта, N) ==")
    yrs, tick = pd.read_csv(T4C9 / "C9_YEARS.csv"), pd.read_csv(T4C9 / "C9_TICK.csv")
    mx_y = mx_t = 0.0
    for h in (1, 5, 22):
        f_nm = A9[h]["f_name"]
        base = {1: B1, 5: B5, 22: B22}[h]
        fv = base if f_nm == "B0" else MINE[h][f_nm] if f_nm in MINE[h] else base
        yb, yf = C.m17_years(KEY[h], base), C.m17_years(KEY[h], fv)
        a = yrs[yrs.h == h].set_index("year")
        mx_y = max(mx_y, float(np.abs(a.B0 - yb).max()), float(np.abs(a.F - yf).max()))
        tb, tf = C.per_ticker(KEY[h], base), C.per_ticker(KEY[h], fv)
        a = tick[tick.h == h].set_index("ticker")
        mx_t = max(mx_t, float(np.abs(a.B0 - tb).max()), float(np.abs(a.F - tf).max()), float(np.abs(a.delta_pct - 100 * (tf / tb - 1)).max()))
    P(f"  C9_YEARS.csv max|Δ| {mx_y:.1e}; C9_TICK.csv max|Δ| {mx_t:.1e}")
    reg = pd.read_csv(C.OT / "REESTR.csv", dtype=str, keep_default_na=False)
    mine = reg[reg["id"].str.startswith("T4C9H")]
    rr, rs = mine[mine.kind == "reg"], mine[mine.kind == "res"]
    n_dev = int((rr.scope == "dev").sum())
    n_full = int((rr.scope == "full").sum())
    t_reg_dev_last = rr[rr.scope == "dev"].time.max()
    t_res_dev_first = rs[rs.scope == "dev"].time.min()
    P(f"  реестр: reg dev {n_dev} (ожидалось 27), reg full {n_full} (ожидалось 4); последняя регистрация dev {t_reg_dev_last}, первый результат dev {t_res_dev_first}: регистрация раньше счёта {t_reg_dev_last <= t_res_dev_first}")
    full_reg_first = rr[rr.scope == "full"].time.min()
    full_res_first = rs[rs.scope == "full"].time.min()
    P(f"  full: регистрация {full_reg_first}, первый результат {full_res_first}: до счёта {full_reg_first <= full_res_first}")
    order_ok = all(rr[rr["id"] == i].time.iloc[0] <= rs[rs["id"] == i].time.iloc[0] for i in rs["id"].unique() if (rr["id"] == i).any())
    P(f"  для каждого результата регистрация не позже результата: {order_ok}; результатов dev {int((rs.scope == 'dev').sum())}, full {int((rs.scope == 'full').sum())}; code_sha уникальных в T4C9: {rr.code_sha.nunique()} (dev) ")
    d1h22 = float(rs[rs["id"] == "T4C9H22.HS22"].qlike_dev.iloc[0])
    d1h5 = float(rs[rs["id"] == "T4C9H5.F5c"].qlike_dev.iloc[0])
    P(f"  результат реестра HS22 {d1h22:.12f} vs мой D1 {RES['g6_dev_22_HS22'][1]:.12f}; F5c {d1h5:.12f} vs {RES['g6_dev_5_F5c'][1]:.12f}")
    P(f"  Холм m = 27 на dev: min p_dm HS22 {0.004973:.6f} × 27 = {0.004973 * 27:.4f} (автор 0.1343)")

# ---------------- G7: R1 ----------------
STAT = {}
if "g7" in WANT:
    P("== G7: правило R1 (а)–(е) и DM STAT_CARD на dev ==")
    r1csv = pd.read_csv(T4C9 / "C9_R1.csv")

    def r1(h, name, base, alt, ctls):
        K = KEY[h]
        mb, ma = C.m17_frame(K, base), C.m17_frame(K, alt)
        yb, ya = C.m17_years(K, base), C.m17_years(K, alt)
        tb, ta = C.per_ticker(K, base), C.per_ticker(K, alt)
        dmr = C.dm(K, base, alt, h)
        out = dict(h=h, name=name, m17_base=mb, m17_alt=ma, adv=100 * (1 - ma / mb), years_better=int((ya < yb).sum()), year_worst=100 * float((ya / yb - 1).max()),
                   tickers_better=int((ta < tb).sum()), p_dm=dmr["p1"], dm_hln=dmr["dm_hln"], T=dmr["T"], L=dmr["L"])
        diff = np.abs(alt - base) > 1e-12
        act = sorted(int(y) for y in np.unique(K["date"].dt.year.to_numpy()[diff]))
        out["active_years"] = act
        out["years_better_active"] = int(sum(ya.loc[y] < yb.loc[y] for y in act if y in ya.index))
        a, b = out["adv"] >= 0.5, (out["years_better"] >= 3 and out["year_worst"] <= 5.0)
        c, d, e = out["tickers_better"] >= 10, out["p_dm"] < 0.10, ma <= mb
        det, okc = {}, True
        for cn, cv in ctls.items():
            mc = C.m17_frame(K, cv)
            pc = C.dm(K, cv, alt, h)["p1"]
            det[cn] = (mc, pc, ma <= mc)
            okc &= ma <= mc
        out.update(a=a, b=b, c=c, d=d, e42=e, f_ctl=okc, ctl=det, passed=bool(a and b and c and d and e and okc))
        return out

    rows = []
    rows.append(r1(1, "HG1", B1, MINE[1]["HG1"], {"HG1p": MINE[1]["HG1p"]}))
    rows.append(r1(5, "F5c", B5, MINE[5]["F5c"], {"F5cp": MINE[5]["F5cp"], "F5cL": MINE[5]["F5cL"]}))
    if "f5cs" in RES or True:
        if "f5cs" not in RES:
            st = C.pit_state(K5, TK[5], DN[5])
            stp = C.shifted(st, TK[5], DN[5], fill=1.0).astype(int)
            RES["f5cs"] = C.f5cs_walk(K5, TK[5], DN[5], TPN[5], B5, HH5, st)[0]
            RES["f5csp"] = C.f5cs_walk(K5, TK[5], DN[5], TPN[5], B5, HH5, stp)[0]
        rows.append(r1(5, "F5cs", MINE[5]["F5c"], RES["f5cs"], {"F5csp": RES["f5csp"]}))
    rows.append(r1(22, "HS22", B22, MINE[22]["HS22"], {"HS22p": MINE[22]["HS22p"], "HS22L": MINE[22]["HS22L"]}))
    for r in rows:
        a = r1csv[(r1csv.h == r["h"]) & (r1csv.name == r["name"])].iloc[0]
        P(f"  h{r['h']} {r['name']}: adv {r['adv']:.4f}% (автор {a.adv_pct:.4f}); лет лучше {r['years_better']}/{int(a.years_better)}; худший год {r['year_worst']:.4f}% ({a.year_worst_pct:.4f}); бумаг {r['tickers_better']}/{int(a.tickers_better)}; "
          f"p DM {r['p_dm']:.6f} ({a.p_dm:.6f}; Δ {abs(r['p_dm'] - a.p_dm):.1e}); T {r['T']} L {r['L']}")
        P(f"      (а){r['a']} (б){r['b']} (в){r['c']} (г){r['d']} (д){r['e42']} (е){r['f_ctl']} -> принята {r['passed']}; автор: a={a.a} b={a.b} c={a.c} d={a.d} e={a.e42} f={a.f_ctl} pass={a['pass']}; "
          f"активные годы {r['active_years']} (лучше {r['years_better_active']}/{int(a.years_better_active)})")
        for cn, (mc, pc, ok) in r["ctl"].items():
            P(f"      контроль {cn}: М17 {mc:.6f}; p DM (контроль vs ступень) {pc:.4f}; ступень не хуже по точке {ok}")
        RES[f"g7_{r['h']}_{r['name']}"] = dict(passed=r["passed"], p=r["p_dm"], adv=r["adv"])
    STAT["r1"] = rows

# ---------------- G8: DM full ----------------
if "g8" in WANT:
    P("== G8: DM full против точных (FIX R8), Холм m = 9, бутстрап ==")
    auth = pd.read_csv(T4C9 / "C9_FULL_STATS.csv")
    rows = []
    for h, nm, K, v in ((5, "F5c", FULL["FK5"], FULL["F5c"]), (22, "HS22", FULL["FK22"], FULL["HS22"])):
        keyq = K.assign(q=C.qlike(K["y"].to_numpy(float), v))[["date", "ticker", "q"]]
        for model in ("HAR-J", "XGBoost", "LightGBM"):
            vv = C.C8.exact(h, model)
            bl, _ = C.C8.exact_loss(vv)
            D, mrg = C.C8.dt_series(keyq.rename(columns={"q": "q"}), bl[["date", "ticker", "q"]])      # D_t > 0 — F (a) лучше базы (b)
            hln, p1, T, L = C.C8.dm_hln(D, h)
            rng = np.random.default_rng(20261129 + h)
            pb = C.C8.boot_p(D, h, rng)
            ka = float(mrg.groupby("ticker").q_a.mean().mean())
            kb = float(mrg.groupby("ticker").q_b.mean().mean())
            yr = mrg.merge(K[["date", "ticker"]], on=["date", "ticker"]).assign(year=lambda x: x["date"].dt.year)
            part = mrg[mrg["date"].dt.year >= 2022]
            Dp, _ = C.C8.dt_series(keyq[keyq.date.dt.year >= 2022], bl[bl.date.dt.year >= 2022][["date", "ticker", "q"]])
            hlnp, p1p, Tp, Lp = C.C8.dm_hln(Dp, h)
            rows.append(dict(h=h, model=model, base=f"{vv['series_id']} ({vv['kl']})", m17_hyb=ka, m17_base=kb, adv_pct=100 * (1 - ka / kb), T=T, dm_hln=hln, p1=p1, p_boot=pb,
                             adv_part=100 * (1 - part.groupby("ticker").q_a.mean().mean() / part.groupby("ticker").q_b.mean().mean()), p1_part=p1p))
    t = pd.DataFrame(rows)
    t["p_holm"] = C.holm(t.p1.to_numpy(), 9)
    t["p_boot_holm"] = C.holm(t.p_boot.to_numpy(), 9)
    t["status"] = np.where((t.p_holm < .05) & (t.p_boot < .05), "подтверждена по принятому критерию", np.where((t.p_holm < .05) | (t.p_boot < .05), "подтверждена частично", "не подтверждена"))
    t.to_csv(OUT / "v9_dm_full.csv", index=False)
    for _, me in t.iterrows():
        a = auth[(auth.h == me.h) & (auth.model == me.model)].iloc[0]
        sd = (max(me.p_boot * (1 - me.p_boot), 1e-4) / 9999) ** .5 * 2 ** .5 * 3 + 2e-4
        P(f"  h{me.h} {me.model:8s} {me.base}: М17 F {me.m17_hyb:.6f} (автор {a.m17_hyb:.6f}) база {me.m17_base:.6f} ({a.m17_base:.6f}); adv {me.adv_pct:.3f} ({a.adv_pct:.3f}); T {me['T']} ({a['T']}); "
          f"DM* {me.dm_hln:.6f} ({a.dm_hln:.6f}, Δ {abs(me.dm_hln - a.dm_hln):.1e}); p1 {me.p1:.6f} ({a.p1:.6f}); Холм {me.p_holm:.6f} ({a.p_holm:.6f}); бут {me.p_boot:.4f} ({a.p_boot:.4f}, допуск {sd:.4f}, "
          f"{'в шуме' if abs(me.p_boot - a.p_boot) <= sd else 'ВНЕ шума'}); adv 2022–25 {me.adv_part:.3f} ({a.adv_part_pct:.3f}), p {me.p1_part:.5f} ({a.p1_part:.5f}); статус «{me.status}» / «{a.status}»")
    STAT["dm_full"] = t

# ---------------- G9: к2 ----------------
if "g9" in WANT:
    P("== G9: к2 (блочные перестановки источника), свой расчёт ==")
    cfg = [(5, "dev", K5, TK[5], B5, HH5, "F5c"), (22, "dev", K22, TK[22], B22, P5_22, "HS22")]
    for h, scope, K, tk, b0, comp, nm in cfg:
        f = C.f5c(b0, comp) if h == 5 else C.hs22(b0, comp)
        mF = C.m17_frame(K, f)
        a = A9[h]["c2"]
        res = {}
        for scheme in ("spec", "alt"):
            m = []
            for sd in range(1, 100):
                pc = C.perm_block(comp, tk, sd, 22, scheme)
                ff = C.f5c(b0, pc) if h == 5 else C.hs22(b0, pc)
                m.append(C.m17_frame(K, ff))
            n_le = int(sum(x <= mF for x in m))
            res[scheme] = (n_le, (1 + n_le) / 100, m)
        P(f"  dev h{h} {nm}: М17 F {mF:.6f}; схема seed [s, c] (как perm9): не хуже F — {res['spec'][0]} из 99, p {res['spec'][1]:.3f}; автор: {a['n_le']} из 99, p {a['p']:.3f}; "
          f"max|М17_перест мой − автора| {np.abs(np.array(res['spec'][2]) - np.array(a['m17_perm'])).max():.2e}; альт. схема seed: {res['alt'][0]} из 99, p {res['alt'][1]:.3f}; "
          f"перест. М17 min/medi/max {min(res['spec'][2]):.4f}/{np.median(res['spec'][2]):.4f}/{max(res['spec'][2]):.4f}")
        RES[f"g9_dev_{h}"] = (res["spec"][1], res["alt"][1])
    for h, K, tkc, b0, comp, nm, ca in ((5, FULL["FK5"], None, FULL["f5"]["lnf"].to_numpy(), FULL["HHf"], "F5c", "T4C9H5.C2k.full_h5.json"),
                                        (22, FULL["FK22"], None, FULL["f22"]["lnf"].to_numpy(), FULL["P5f"], "HS22", "T4C9H22.C2k.full_h22.json")):
        tk = C.codes(K["ticker"])
        f = C.f5c(b0, comp) if h == 5 else C.hs22(b0, comp)
        mF = C.m17_frame(K, f)
        a = json.loads((C.T4 / ca).read_text(encoding="utf-8"))
        m = []
        for sd in range(1, 100):
            pc = C.perm_block(comp, tk, sd, 22)
            ff = C.f5c(b0, pc) if h == 5 else C.hs22(b0, pc)
            m.append(C.m17_frame(K, ff))
        n_le = int(sum(x <= mF for x in m))
        P(f"  full h{h} {nm}: М17 F {mF:.6f}; не хуже F — {n_le} из 99, p {(1 + n_le) / 100:.3f}; автор {a['n_le']} из 99, p {a['p']:.3f}; max|Δ М17_перест| {np.abs(np.array(m) - np.array(a['m17_perm'])).max():.2e}; "
          f"перест. min/med/max {min(m):.4f}/{np.median(m):.4f}/{max(m):.4f}")
        RES[f"g9_full_{h}"] = (n_le, (1 + n_le) / 100)

# ---------------- G10: PIT / мутанты проверяющего ----------------
if "g10" in WANT:
    P("== G10: PIT и выравнивание, мутанты проверяющего (свой код) ==")
    mF22 = C.m17_frame(K22, MINE[22]["HS22"])
    mF5 = C.m17_frame(K5, MINE[5]["F5c"])
    # (1) вход по t+ вместо d (запрещённый join): прогноз h5, выпущенный за 5 сессий до d (устаревший)
    p5_tp, ok_tp = C.join_by_date(K22, K5, B5, B22, by="tp")
    hs_tp = C.hs22(B22, p5_tp)
    P(f"  h22: HS22 с P5½ по t+ (строка-прогноз, чей t+5 = d): строк с входом {int(ok_tp.sum())}/{len(ok_tp)}; М17 {C.m17_frame(K22, hs_tp):.6f} (честный {mF22:.6f})")
    # (2) вход со строки d+1 (завтрашний прогноз h5): использует будущее
    k5n = K5.copy()
    k5n["date"] = k5n["date"] - pd.Timedelta(0)   # заглушка для явности
    nxt = K5.sort_values(["ticker", "date"]).copy()
    nxt["lnf_next"] = nxt.groupby("ticker")["date"].shift(0)  # placeholder
    srt = pd.DataFrame({"date": K5["date"], "ticker": K5["ticker"], "v": B5}).sort_values(["ticker", "date"])
    srt["v_next"] = srt.groupby("ticker")["v"].shift(-1)
    srt["date_next"] = srt.groupby("ticker")["date"].shift(-1)
    tmp = K22[["date", "ticker"]].merge(srt[["date", "ticker", "v_next"]], on=["date", "ticker"], how="left")
    p5_n = np.where(tmp["v_next"].isna(), B22, tmp["v_next"].to_numpy())
    hs_n = C.hs22(B22, p5_n)
    P(f"  h22: HS22 с P5½ со строки d+1 (мутант «прогноз d+1»): М17 {C.m17_frame(K22, hs_n):.6f} (честный {mF22:.6f}); мутант {'лучше' if C.m17_frame(K22, hs_n) < mF22 else 'не лучше'} честного (подглядывание обычно «улучшает»)")
    srt5 = pd.DataFrame({"date": K1["date"], "ticker": K1["ticker"], "v": B1}).sort_values(["ticker", "date"])
    srt5["v_next"] = srt5.groupby("ticker")["v"].shift(-1)
    tmp5 = K5[["date", "ticker"]].merge(srt5[["date", "ticker", "v_next"]], on=["date", "ticker"], how="left")
    hh_n = np.where(tmp5["v_next"].isna(), B5, tmp5["v_next"].to_numpy())
    P(f"  h5: F5c с HH½ со строки d+1: М17 {C.m17_frame(K5, C.f5c(B5, hh_n)):.6f} (честный {mF5:.6f})")
    # (3) контроль-плацебо без сохранения уровня: сдвиг входа np.roll (перенос хвоста в начало) vs честный без переноса
    roll = np.roll(P5_22, 252)
    P(f"  h22: плацебо через np.roll (хвост в начало) М17 {C.m17_frame(K22, C.hs22(B22, roll)):.6f} vs без переноса {C.m17_frame(K22, MINE[22]['HS22p']):.6f}")
    # (4) строки-вход и t+: P5½(d) при t5 = d+5 лежит в окне цели h22 (d, d+22]: проверка, что прогноз h5 не использует y(tp22)
    P("  info: прогноз h5 на строке d оценивает RV(d+5); цель h22 — RV(d+22): y22 не входит ни в B5(d), ни в HH½(d) (их PIT подтверждён VERIFY_C8 и закрытыми парами t+ < D в рядах автора).")
    # (5) PIT усечением: ряды ступеней на датах <= cut при усечении входа по дате не меняются (HG1, F5cs, состояние σ, к.-уровень)
    cut = np.datetime64("2019-06-28", "ns")
    sel = DN[5] <= cut
    Kc = K5[sel].reset_index(drop=True)
    st_full = C.pit_state(K5, TK[5], DN[5])
    st_cut = C.pit_state(Kc, TK[5][sel], DN[5][sel])
    same_state = bool((st_full[sel] == st_cut).all())
    f_cut = C.f5cs_walk(Kc, TK[5][sel], DN[5][sel], TPN[5][sel], B5[sel], HH5[sel], st_cut)[0]
    f_full = C.f5cs_walk(K5, TK[5], DN[5], TPN[5], B5, HH5, st_full)[0]
    P(f"  PIT усечением d <= 2019-06-28: σ-состояние совпало {same_state}; F5cs на усечённом входе == на полном: max|Δ| {np.abs(f_full[sel] - f_cut).max():.1e}")
    Kc1 = K1[DN[1] <= cut].reset_index(drop=True)
    sel1 = DN[1] <= cut
    h_cut = C.hg1(Kc1, B1[sel1], C.gap_class(Kc1))
    h_full = MINE[1]["HG1"]
    P(f"  PIT усечением: HG1 на усечённом входе == на полном: max|Δ| {np.abs(h_full[sel1] - h_cut).max():.1e}")
    lv_cut = C.lev_mean((HH5 - B5)[sel], TK[5][sel], DN[5][sel])
    lv_full = C.lev_mean(HH5 - B5, TK[5], DN[5])
    P(f"  PIT усечением: m̄ контроля (F5cL) == : max|Δ| {np.abs(lv_full[sel] - lv_cut).max():.1e}")
    # (6) эмбарго F5cs: 1 вместо 5 (мутант проверяющего)
    f_e1 = C.f5cs_walk(K5, TK[5], DN[5], TPN[5], B5, HH5, st_full, h=1)[0]
    P(f"  F5cs с эмбарго 1 (мутант): строк ln F отличается от эмбарго 5: {int((C.bits(f_e1) != C.bits(f_full)).sum())}; М17 {C.m17_frame(K5, f_e1):.6f} vs {C.m17_frame(K5, f_full):.6f}")
    RES["g10"] = True

# ---------------- G11: природа смеси, диагностики ----------------
if "g11" in WANT:
    P("== G11: природа смеси горизонтов, контроль того же уровня на full, κ-кривая (диагностика/просмотр) ==")
    # (а) h22 dev и full: κ-кривая M22 -> P5½
    for scope, K, b0, comp, tag in (("dev", K22, B22, P5_22, "h22"), ("full", FULL["FK22"], FULL["f22"]["lnf"].to_numpy(), FULL["P5f"], "h22")):
        tk = C.codes(K["ticker"])
        d = K["date"].to_numpy("datetime64[ns]")
        vals = {}
        for kap in (0.0, 1 / 3, 0.5, 2 / 3, 1.0):
            f = (1 - kap) * b0 + kap * comp
            vals[round(kap, 3)] = C.m17_frame(K, f)
        L = b0 + C.KAPPA * C.lev_mean(comp - b0, tk, d)
        P(f"  {scope} {tag}: М17 по κ (0, ⅓, ½, ⅔, 1): " + ", ".join(f"{k}: {v:.4f}" for k, v in vals.items()) + f"; HS22L (тот же уровень) {C.m17_frame(K, L):.4f}")
        hs = C.hs22(b0, comp)
        for nm, alt, base in (("HS22 vs M22", hs, b0), ("HS22 vs HS22L (время)", hs, L), ("HS22L vs M22 (уровень)", L, b0), ("P5½ vs HS22", comp, hs)):
            dmr = C.dm(K, base, alt, 22)
            P(f"      {nm}: adv {100 * (1 - C.m17_frame(K, alt) / C.m17_frame(K, base)):+.3f} %, p DM {dmr['p1']:.4f} (T {dmr['T']})")
        if scope == "full":
            yr = K["date"].dt.year.to_numpy()
            for nm, v in (("M22", b0), ("P5½", comp), ("HS22", hs), ("HS22L", L)):
                P(f"      {nm}: М17 по годам " + ", ".join(f"{y}: {C.m17_frame(K, v, yr == y):.3f}" for y in range(2017, 2026)) + f"; 2022 доля вклада потерь в сумму {np.mean(C.qlike(K['y'].to_numpy(float), v)[yr == 2022]) * (yr == 2022).sum() / C.qlike(K['y'].to_numpy(float), v).sum():.2f}")
    # (б) h5: F5cL на full
    K, b0, hh = FULL["FK5"], FULL["f5"]["lnf"].to_numpy(), FULL["HHf"]
    tk, d = C.codes(K["ticker"]), K["date"].to_numpy("datetime64[ns]")
    L5 = b0 + C.KAPPA * C.lev_mean(hh - b0, tk, d)
    f = C.f5c(b0, hh)
    for nm, alt, base in (("F5c vs P5½", f, b0), ("F5c vs F5cL (время)", f, L5), ("F5cL vs P5½ (уровень)", L5, b0)):
        dmr = C.dm(K, base, alt, 5)
        P(f"  full h5 {nm}: М17 alt {C.m17_frame(K, alt):.4f} base {C.m17_frame(K, base):.4f} adv {100 * (1 - C.m17_frame(K, alt) / C.m17_frame(K, base)):+.3f} %, p DM {dmr['p1']:.4f}")
    yr = K["date"].dt.year.to_numpy()
    P("  full h5 по годам F5c − P5½ (М17 года): " + ", ".join(f"{y}: {C.m17_frame(K, f, yr == y) - C.m17_frame(K, b0, yr == y):+.4f}" for y in range(2017, 2026)))
    # (б2) full без 2022 / только 2022–2025 (диагностика, не выбор): DM
    for h, K, b0, comp, f, nm in ((5, FULL["FK5"], FULL["f5"]["lnf"].to_numpy(), FULL["HHf"], FULL["F5c"], "F5c vs P5½"), (22, FULL["FK22"], FULL["f22"]["lnf"].to_numpy(), FULL["P5f"], FULL["HS22"], "HS22 vs M22")):
        yr = K["date"].dt.year.to_numpy()
        for lab, mk in (("без 2022", yr != 2022), ("2017–2021", yr <= 2021), ("2022–2025", yr >= 2022)):
            Ks = K[mk].reset_index(drop=True)
            dmr = C.dm(Ks, b0[mk], f[mk], h)
            P(f"  full h{h} {nm}, {lab}: М17 alt {C.m17_frame(Ks, f[mk]):.4f} base {C.m17_frame(Ks, b0[mk]):.4f} adv {100 * (1 - C.m17_frame(Ks, f[mk]) / C.m17_frame(Ks, b0[mk])):+.3f} %, p DM {dmr['p1']:.4f} (T {dmr['T']})")
    K, b0, comp = FULL["FK22"], FULL["f22"]["lnf"].to_numpy(), FULL["P5f"]
    yr = K["date"].dt.year.to_numpy()
    for lab, mk in (("без 2022", yr != 2022), ("2022–2025", yr >= 2022)):
        Ks = K[mk].reset_index(drop=True)
        hs = C.hs22(b0, comp)
        tk, d = C.codes(K["ticker"]), K["date"].to_numpy("datetime64[ns]")
        L = b0 + C.KAPPA * C.lev_mean(comp - b0, tk, d)
        P(f"  full h22 {lab}: HS22 vs HS22L (время) adv {100 * (1 - C.m17_frame(Ks, hs[mk]) / C.m17_frame(Ks, L[mk])):+.3f} %, p DM {C.dm(Ks, L[mk], hs[mk], 22)['p1']:.4f}; P5½ vs HS22 adv {100 * (1 - C.m17_frame(Ks, comp[mk]) / C.m17_frame(Ks, hs[mk])):+.3f} %")
    # (в) уровень смещения ln(y/F) по ступеням (dev)
    for h, K, b0, comp in ((22, K22, B22, P5_22), (5, K5, B5, HH5)):
        u = np.log(K["y"].to_numpy(float))
        P(f"  dev h{h}: среднее ln(y/F): база {np.mean(u - b0):+.3f}, вход другого горизонта {np.mean(u - comp):+.3f}, смесь {np.mean(u - (2 * b0 + comp) / 3):+.3f}; среднее ln(вход/база) {np.mean(comp - b0):+.3f}")
    # (г) full: доля строк, где вход «выше» базы и средний сдвиг по годам (уровень)
    K, b0, comp = FULL["FK22"], FULL["f22"]["lnf"].to_numpy(), FULL["P5f"]
    yr = K["date"].dt.year.to_numpy()
    P("  full h22: среднее ln(P5½/M22) по годам: " + ", ".join(f"{y}: {np.mean((comp - b0)[yr == y]):+.3f}" for y in range(2017, 2026)))

with open(OUT / "run_log.txt", "a", encoding="utf-8") as f:
    f.write(f"# запуск {time.strftime('%d.%m %H:%M')} блоки {sorted(WANT)}\n" + LOG.getvalue())
pickle.dump(dict(RES={k: v for k, v in RES.items() if not isinstance(v, np.ndarray)}), open(OUT / "v9_result.pkl", "wb"))
P(f"готово за {time.time() - t0:.0f} с")
