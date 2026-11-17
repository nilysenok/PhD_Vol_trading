"""W11, роль M: самопроверки `w11x --write | --check` (разд. 8 плана: обязательные мутации). Каждая — известный ответ и подложенная ошибка, которую она обязана поймать; провал — SystemExit.
Только чтение; временные файлы — в системном временном каталоге; синтетика — seeds 86931–86933 (мои; в N не входит, реальная RV не читается)."""
from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_tab as AT
from models_v2.s18 import w11x as X
from models_v2.s18 import w11x_dbase as DB
from models_v2.s18 import w11x_doc as DOC
from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import w6dx_out as IO
from models_v2.s18 import w10x_diag as DG

N_D, EARLY = 2198, 649
scan = DOC.scan


def fail(msg: str):
    raise SystemExit("самопроверка: " + msg + " — отказ")


def c_sign(D, m) -> str:
    """Δ = 100·(Q_h − Q_b)/Q_b, минус — лучше; обратная строка — обратный знак, «1 − p обратной» ≠ p бутстрапа (№ 125, 140, 193)."""
    q = 100.0 * (m["qlike_h"] - m["qlike_b"]) / m["qlike_b"]
    if not (np.abs(q - m["delta_pct"]).max() < 1e-10 and (np.sign(m["delta_pct"]) == np.sign(m["dq_abs"])).all() and np.abs(m["dq_abs"] - (m["qlike_h"] - m["qlike_b"])).max() < 1e-15):
        fail("знак или формула Δ")
    r0, allm = m.iloc[0], np.ones(len(D["tp"]), bool)
    fw = AT._row("main", "M", "", r0["series"], r0["base"], D["ls"], D["tp"], allm)
    rv = AT._row("main", "M", "", r0["base"], r0["series"], D["ls"], D["tp"], allm)
    if not (np.sign(rv["delta_pct"]) == -np.sign(fw["delta_pct"]) and 1.0 - rv["p_boot"] != fw["p_boot"] and fw["p_dm"] == r0["p_dm"]):
        fail("обратная строка / 1 − p обратной не отличимы")
    return "G-sign ok: Δ = формуле и dq_abs = Q_h − Q_b во всех %d строках; обратная строка — обратный знак, «1 − p обратной» ≠ p бутстрапа (%.5g против %.5g)" % (len(m), 1.0 - rv["p_boot"], fw["p_boot"])


def c_n(D, m) -> str:
    """N Холма — из своего ключа: ни число строк, ни максимум по ключам (№ 103, 178); построчный Холм = min(1, N·p)."""
    cp = C.read_cp(D["ps"].ckpt)
    own = C.registered(cp, "Z", "W11")["n"]
    big = copy.deepcopy(cp)
    big["S.W99.Z.registered"] = dict(n=own + 7)
    mx = max(v["n"] for k, v in big.items() if k.endswith(".registered") and isinstance(v, dict) and "n" in v)
    main = m[m["block"] == "main"]
    ok = (m["n_holm"] == own).all() and own == D["N"] and own != len(m) and mx != own and C.registered(big, "Z", "W11")["n"] == own
    if not (ok and np.allclose(main["p_adj"], np.minimum(1.0, own * main["p_dm"]), rtol=0, atol=1e-15)):
        fail("N Холма")
    return "G-N ok: N = %d из S.W11.Z.registered (строк %d; максимум по ключам при подложенном ключе %d отличим); p Холма основного блока = min(1, N·p)" % (own, len(m), mx)


def c_ident(D, m) -> str:
    """Строка = справочной строке оценщика (подложенное p + 1e-6 — отказ); H-Z:eff-S: QLIKE = `W8/S/EVAL_TABLE.csv` (подложенный 1e-9 — отказ); выброшенная дата → n ≠ 2198."""
    st = D["st"].set_index("hypothesis")
    allm = np.ones(len(D["tp"]), bool)
    r = AT._row("main", "M", "", X.H, "W9-U1n", D["ls"], D["tp"], allm)
    X.ident(r, st.loc["ref|W11-S1cA|W9-U1n"], "ref")
    e = AT._row("main", "M", "", "W8-S1c", "W8-S2n", D["ls"], D["tp"], allm)
    X.ident_table(e, D["w8"])
    caught = 0
    for fn in (lambda: X.ident(dict(r, p_dm=r["p_dm"] + 1e-6), st.loc["ref|W11-S1cA|W9-U1n"], "ref"), lambda: X.ident_table(dict(e, qlike_h=e["qlike_h"] * (1 + 1e-9)), D["w8"])):
        try:
            fn()
        except SystemExit:
            caught += 1
    day = np.asarray(D["tp"] == DG.DAY)
    n_wo = AT._row("main", "M", "", X.H, "W9-U1n", D["ls"], D["tp"], ~day)["n"]
    if not (caught == 2 and n_wo != N_D and r["n"] == N_D):
        fail("строка ≠ справочной / QLIKE ≠ таблице W8 / n ≠ 2198 не пойманы")
    return "G-ident ok: строки = справочным оценщика (12 цифр), H-Z:eff-S = W8/S/EVAL_TABLE.csv; подложенные p + 1e-6 и QLIKE·(1 + 1e-9) — отказ; без 24.02.2022 n = %d ≠ 2198 (поймано)" % n_wo


def c_sums(D, T) -> str:
    """n = 2198, 24.02.2022 на месте; Σ c_p = Δ (1e-10) и тождества D-base; выброшенная дата ломает суммы."""
    m, y, db, tp, ls = T["m"], T["y"], T["db"].iloc[0], D["tp"], D["ls"]
    if not (len(tp) == N_D and (m["n"] == N_D).all() and (tp == DG.DAY).sum() == 1 and y["sum_gap"].max() <= DG.TOL):
        fail("состав выборки или Σ вкладов")
    r = m.iloc[0]
    k = 1000
    keep = np.delete(np.arange(len(tp)), k)
    ym = pd.DataFrame(DG.year_rows(tp[keep], {r["series"]: ls[r["series"]][keep], r["base"]: ls[r["base"]][keep]}, "", r["series"], r["base"]))
    g_p = abs(ym[ym["kind"] == "period"]["contrib_pct"].sum() - r["delta_pct"])
    dt = DB.core(ls)["dt"]
    g_d = abs(np.delete(dt, k).sum() / N_D - db["dbar"])
    gaps = [db[c] for c in ("gap_eA_eS", "gap_dir_dist", "gap_periods", "gap_halves", "gap_day")]
    if not (g_p > DG.TOL and g_d > 1e-12 and max(abs(x) for x in gaps) <= DG.TOL):
        fail("выброшенная дата не ломает Σ вкладов / тождества D-base")
    return "G-sums ok: n = 2198; max Σ c_p − Δ = %.2e; тождества D-base ≤ %.1e; выброшенная дата: Σ c_p %.2e, d̄ %.2e (отличимы)" % (y["sum_gap"].max(), max(abs(x) for x in gaps), g_p, g_d)


def world(seed: int):
    rng = np.random.default_rng(seed)
    h = np.zeros(N_D)
    for t in range(1, N_D):
        h[t] = 0.97 * h[t - 1] + 0.15 * rng.normal()
    return rng, 1e-4 * np.exp(h + rng.normal(0, 0.6, N_D)), 1e-4 * np.exp(h + 0.18)


def c_dbase(D) -> str:
    """D-base на известном ответе: d̄ из дневных потерь (не из Δ %), двусторонний p (не односторонний), d_t = 0 на ранних датах; тождества; мутанты отличимы."""
    rng, rv, true = world(86931)
    tp = pd.bdate_range("2018-01-04", periods=N_D)
    d = pd.DatetimeIndex([tp[0] - pd.offsets.BDay(1)] + list(tp[:-1]))
    bS, bA = true * np.exp(0.15 * rng.normal(size=N_D) + 0.30), true * np.exp(0.15 * rng.normal(size=N_D) + 0.30)
    bA[:EARLY] = bS[:EARLY]
    mk = lambda b, k: np.where(np.arange(N_D) < EARLY, bS, b * np.exp(-k))  # noqa: E731
    out = []
    for name, (kU, kH, k2, k1), want in (("над A слабее", (0.10, 0.13, 0.10, 0.30), "pos"), ("над A сильнее", (0.10, 0.30, 0.10, 0.15), "neg"), ("одинаково", (0.10, 0.20, 0.10, 0.20), "zero")):
        ls = AT.losses(rv, {DB.U: mk(bA, kU), DB.H: mk(bA, kH), DB.S2: mk(bS, k2), DB.S1: mk(bS, k1)})
        r, row, _ = DB.core(ls), DB.dbase_rows(ls, tp, d, 1045)[0], None
        one, pct_, drop = DB.core(ls, mode="one"), DB.core(ls, mode="pct"), np.delete(r["dt"], 1046)
        roll = DB.core(AT.losses(rv, {DB.U: mk(bA, kU), DB.H: np.roll(mk(bA, kH), 1), DB.S2: mk(bS, k2), DB.S1: mk(bS, k1)}))
        ok = abs(r["p_two"] - 2 * min(r["p_one"], 1 - r["p_one"])) <= 1e-12 and abs(r["mean_d"] + r["dbar"]) <= 1e-15 and r["lo90"] <= r["dbar"] <= r["hi90"] and abs(pct_["dbar"] - r["dbar"]) > 1e-9
        ok = ok and abs(drop.sum() / N_D - r["dbar"]) > 1e-12 and roll["nzero"] < EARLY and row["n_zero"] >= EARLY and abs(row["gap_eA_eS"]) <= 1e-12
        ok = ok and (r["dbar"] > 0 and r["p_two"] < 0.05 and one["p_two"] > 0.95 if want == "pos" else r["dbar"] < 0 and r["p_two"] < 0.05 and r["p_boot2"] < 0.05 if want == "neg" else r["p_two"] > 0.05)
        if not ok:
            fail("D-base на известном ответе (%s)" % name)
        out.append("%s: d̄ %+.2e, p двуст. %.3g (одност. %.3g)" % (name, r["dbar"], r["p_two"], r["p_one"]))
    return "G-dbase ok: известный ответ, 3 мира — " + "; ".join(out) + "; мутанты «односторонний p», «d̄ из разности Δ %», «выброшенная дата», «сдвиг ряда» отличимы"


def coef_world(seed: int):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2018-01-04", periods=N_D)
    mon, act = d.strftime("%Y-%m"), np.asarray(d >= pd.Timestamp(DB.ACTIVE_FROM))
    um = sorted(set(mon[act]))
    B0 = {m: rng.normal(0, 0.2, 7) for m in um}
    A0 = {m: B0[m] + rng.normal(0, 0.05, 7) for m in um}
    c0 = {m: rng.normal() for m in um}

    def frame(src, p0):
        df = pd.DataFrame(np.nan, index=range(N_D), columns=["p0"] + DB.COLS + ["fit_start", "fit_spread", "fit_grad"])
        for i in np.flatnonzero(act):
            df.loc[i, DB.COLS], df.loc[i, "p0"], df.loc[i, ["fit_start", "fit_spread", "fit_grad"]] = src[mon[i]], p0(mon[i]), (0.0, 1e-13, 1e-13)
        return df
    return d, act, um, A0, B0, frame(A0, lambda m: 0.0), frame(B0, lambda m: c0[m])


def c_coef() -> str:
    """Коэффициенты: сводка по месяцам на известном ответе; мутанты «корреляция по строкам дат», «p0 в сравнении», «тождество 2020-08 не проверено», «непостоянство в месяце» отличимы."""
    d, act, um, A0, B0, fh, fb = coef_world(86932)
    f1 = fh.copy()
    co = DB.coef_table(fh, fb, f1, d)
    sm = co[co["split"] == "summary"].reset_index(drop=True)
    ka, kb = np.array([A0[m] for m in um]), np.array([B0[m] for m in um])
    known = all(abs(sm.loc[j, "corr"] - np.corrcoef(ka[:, j], kb[:, j])[0, 1]) <= 1e-12 and abs(sm.loc[j, "mean_diff"] - (ka[:, j] - kb[:, j]).mean()) <= 1e-12
                and abs(sm.loc[j, "sd_h"] - ka[:, j].std(ddof=1)) <= 1e-12 for j in range(7))
    rowc = [float(np.corrcoef(fh.loc[act, c].to_numpy(float), fb.loc[act, c].to_numpy(float))[0, 1]) for c in DB.COLS]
    mh, mb = DB.months_of(fh, d), DB.months_of(fb, d)
    caught = []
    i0, i5, f1b, fh0, fp = int(np.flatnonzero(act)[0]), int(np.flatnonzero(act)[5]), f1.copy(), fh.copy(), fh.assign(p0=0.1)
    f1b.loc[i0, "p1"] = np.nextafter(f1b.loc[i0, "p1"], np.inf)
    fh0.loc[i5, "p2"] += 1e-6
    for a, b, c in ((fh, fb, f1b), (fh0, fb, f1), (fp, fb, f1)):
        try:
            DB.coef_table(a, b, c, d)
            caught.append(False)
        except SystemExit:
            caught.append(True)
    if not (known and max(abs(a - b) for a, b in zip(rowc, sm["corr"])) > 1e-9 and list(DB.coef_summary(mh, mb, ["p0"] + DB.COLS)["coef"]) != DB.COLS and all(caught) and len(um) == len(mh)):
        fail("коэффициенты на известном ответе")
    return "G-coef ok: %d месяцев, сводка = numpy (1e-12); «по строкам дат» (max Δ корр. %.3f), «p0 в сравнении», «тождество 2020-08 не проверено» (1 ulp), «непостоянство в месяце», «p0 ≠ 0» — отказ/отличимы" % (
        len(um), max(abs(a - b) for a, b in zip(rowc, sm["corr"])))


def c_misc(D, T, rep: str) -> str:
    """Подменённое число; запрещённые формулировки отчёта (№ 187); «подтверждено» при p Холма ≥ 0,05; устаревший sha кода и подмена входа в шапке (№ 196); покрытие sha проверки."""
    ctx = dict(status="x", N=D["N"], nw=0, note="", notes=[], w5=0.21)
    mm = dict(T, m=T["m"].copy())
    mm["m"].loc[0, "delta_pct"] += 0.01
    if DOC.render(mm, ctx) == DOC.render(T, ctx):
        fail("подменённое число не меняет отчёт")
    bad = ["Это новый метод.", "Новый Метод", "строгий факторный эксперимент", "Замена S-RCK", "заменяет W1-A", "сумма Δ %", "победитель W11", "Победителем"]
    if scan(rep) or any(not scan(b) for b in bad) or "не новый метод" not in rep or "не строгий факторный эксперимент" not in rep or scan("не новый метод; S-RCK не заменяется; победитель не называется"):
        fail("сканер запретов: чистый отчёт, отрицание или мутанты")
    ok = lambda *a: X.verdict(*a).startswith("подтверждено")  # noqa: E731
    if ok(-1.0, 0.01, 0.06, 0.01) or ok(-1.0, 0.01, 0.01, 0.06) or not ok(-1.0, 0.01, 0.01, 0.01) or ok(0.1, 0.0, 0.0, 0.0):
        fail("правило «подтверждено»")
    with tempfile.TemporaryDirectory() as td:
        p, plan = Path(td) / "a.csv", Path(td) / "b.md"
        p.write_text(X.header("MAIN", D) + "x\n", encoding="utf-8")
        plan.write_text(X.header("MAIN", D).replace(X.code_sha(), "0" * 64) + "x\n", encoding="utf-8")
        stale = X.hdr_ok(plan, "MAIN", D, False)
        ins = Path(td) / "c.csv"
        ins.write_text(X.header("MAIN", D).replace("W11_STAT_PLAN.md=", "W11_STAT_PLAN.md=0", 1) + "x\n", encoding="utf-8")
        if not (X.hdr_ok(p, "MAIN", D, False) and not stale and not X.hdr_ok(ins, "MAIN", D, False)):
            fail("шапка: устаревший sha кода или подмена sha входа не пойманы")
    need = {str(q) for q in X.OUT.values() if q.exists()} | {str(X.ROOT / q) for q in X.EXTRA_IN}
    if not need <= set(X.sha_files(D)):
        fail("sha проверки не покрывает выходы и ключевые файлы")
    return "G-misc ok: подменённое число меняет отчёт; сканер запретов (чистый отчёт 0 находок, 8 мутантов пойманы, отрицание «не …» разрешено); «подтверждено» — только при p Холма и p SPA < 0,05 и Δ < 0; шапка: устаревший sha кода и подмена sha входа пойманы; sha до/после покрывает выходы и ключевые файлы"


def run(D, T) -> list:
    rep = DOC.render(T, dict(status=X.status(D), N=D["N"], nw=D["key"]["n_wide"], note=X.NOTE, notes=[], w5=float(D["w5"].at["W5-P2", "qlike"])))
    return [c_sign(D, T["m"]), c_n(D, T["m"]), c_ident(D, T["m"]), c_sums(D, T), c_dbase(D), c_coef(), c_misc(D, T, rep)]
