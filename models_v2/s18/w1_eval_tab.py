"""W1-EVAL (`W1_STAT_PLAN.md` разд. 3–8): семейство сравнений команды, таблицы и статистики — чистые функции по массивам; ничего не пишут.
Обвязка — `a_eval_stat` (DM NW, бутстрап, Холм), `a_eval_spa` (SPA p_c), `a_eval_tab._row`, `a_eval_yr.years` / `identity_gap`, `ac_eval_tab.verdict`, `rr_eval_chg.contrast` / `formulate` / `months` — импортом без правок.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. QLIKE окна = среднее дневных потерь на 2198 общих датах, без обрезки (№ 160); Δ в % QLIKE базы, минус — лучше (№ 125).
Публичное API:
- `family(x, rows) -> list[(hid, ряд, база)]`: H-X1 (main к abl), H-X2 (main к S-RCK), H-X1c*k* (main к ctrl), H-Xv*k* (var к своей базе); `reference(rows)`: main к S-RCD, X1, W5-G, K1, K2, K3; abl к S-RCK.
- `losses(rv, F)`; `table(rv, tp, F, ls, rows)`: QLIKE рядов команды и контролей, Δ к контролям и к abl (интервалы — у рядов команды).
- `spa_blocks(ls, fam)`: блок на базу, кандидаты — строки семейства с этой базой; `stats(tp, d, ls, fam, ref, N, N_wide)`: main (Холм N / N_wide / m строк семейства, Холм волны m = 12 у H-X1, H-X2), window, active, reference.
- `years(tp, ls, fam, ref)` (+ проверка Σ вкладов = Δ, допуск 1e-10); `change(rv, d, F, frames, rows)`: правило `AC_DIAG.md` для (main, abl) и (main, S-RCK)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_spa as SP
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_tab as AT
from models_v2.s18 import a_eval_yr as Y
from models_v2.s18 import ac_eval_tab as ACT
from models_v2.s18 import rr_eval_chg as CH
from models_v2.s18 import w1_eval_cfg as C

REFS = ("S-RCD", "X1", "W5-G", "K1", "K2", "K3")
TOL_ID = 1e-10
losses = AT.losses
NOTE = {"reference": "справочно, критериев не получает; p сырой", "window": "справочно (половина периода)", "active": "справочно (d ≥ %s)" % C.ACTIVE_FROM}
HIST = "на изученной истории, не независимое подтверждение"


def role(rows: list, r: str) -> list:
    return [q["id"] for q in rows if q["role"] == r]


def family(x: str, rows: list) -> list:
    """H-X1 (main к абляции), H-X2 (main к S-RCK) — одна строка H-X1, если абляция — сам S-RCK (П1 п. 1); затем ctrl, var; diag — нет."""
    m, a = role(rows, "main")[0], C.abl_of(rows)
    fam = [("H-%s1" % x, m, a)] + ([] if a == "S-RCK" else [("H-%s2" % x, m, "S-RCK")])
    fam += [("H-%s1c%d" % (x, k + 1), m, c) for k, c in enumerate(role(rows, "ctrl"))]
    base = {q["id"]: q["base"] for q in rows}
    fam += [("H-%sv%d" % (x, k + 1), v, base[v]) for k, v in enumerate(role(rows, "var"))]
    return fam


def hx(fam: list) -> tuple:
    """id строк H-X1 и H-X2 (совпадают при архивной абляции S-RCK)."""
    s = [f[0] for f in fam if f[1] == fam[0][1] and f[2] == "S-RCK"]      # строка main против S-RCK; нет её (S-RCK справочно, W4) — H-X1
    return fam[0][0], s[0] if s else fam[0][0]


def reference(rows: list) -> list:
    m, a = role(rows, "main")[0], C.abl_of(rows)
    return [("ref", m, b) for b in REFS if b != a] + ([] if a in C.CONTROLS else [("ref", a, "S-RCK")])


def table(rv, tp, F: dict, ls: dict, rows: list, controls=C.CONTROLS, runs=None) -> pd.DataFrame:
    tp, idx, out = pd.DatetimeIndex(tp), S.idx_for(len(tp)), []
    ids, abl = [q["id"] for q in rows], C.abl_of(rows)
    bases = list(controls) + [abl]
    q = {k: float(ls[k].mean()) for k in ls}
    rl = {r["id"]: r["role"] for r in rows}
    for k in ids + list(controls):
        lab = "диагностика (не прогноз)" if rl.get(k) == "diag" else rl.get(k, "control (не пересчитывается)")
        r = dict(series=k, role=lab, n=len(tp), first_tplus=str(tp.min().date()), last_tplus=str(tp.max().date()), qlike=q[k])
        for j, b in enumerate(bases):
            col = "abl" if j == len(bases) - 1 else b
            ci = S.boot_ci(ls[k], ls[b], idx) if (k in ids and k != b and rl[k] != "diag") else dict(lo90=np.nan, hi90=np.nan)
            r["d_%s_pct" % col], r["lo90_%s" % col], r["hi90_%s" % col] = 100.0 * (q[k] - q[b]) / q[b], ci["lo90"], ci["hi90"]
        if runs is not None:
            r.update(_runs_cols(rv, runs.get(k), ls["S-RCK"]) if k in ids else dict.fromkeys(RUN_COLS, np.nan))
        out.append(r)
    return pd.DataFrame(out)


RUN_COLS = ("runs_k", "qlike_runs_min", "qlike_runs_max", "qlike_runs_sd", "d_srck_runs_min", "d_srck_runs_max")


def _runs_cols(rv, R, l_rck) -> dict:
    """W2_STAT_PLAN.md разд. 4а: разброс между запусками (ddof = 1); детерминированный ряд — runs_k = 0, остальное пусто."""
    if R is None:
        return dict(runs_k=0, **dict.fromkeys(RUN_COLS[1:], np.nan))
    q = np.array([float(losses(rv, {"r": f})["r"].mean()) for f in R])
    d = 100.0 * (q - float(l_rck.mean())) / float(l_rck.mean())
    return dict(runs_k=len(q), qlike_runs_min=q.min(), qlike_runs_max=q.max(), qlike_runs_sd=float(q.std(ddof=1)), d_srck_runs_min=d.min(), d_srck_runs_max=d.max())


def spa_blocks(ls: dict, fam: list) -> dict:
    idx, blocks = S.idx_for(len(next(iter(ls.values())))), {}
    for _, h, b in fam:
        blocks.setdefault(b, []).append(h)
    return {b: (cs, SP.spa_stepm(ls[b], np.column_stack([ls[c] for c in cs]), idx)) for b, cs in blocks.items()}


def stats(tp, d, ls: dict, fam: list, ref: list, N: int, N_wide: int, m_wave: int = C.M_WAVE, c00: str | None = None) -> pd.DataFrame:
    tp, d = pd.DatetimeIndex(tp), pd.DatetimeIndex(d)
    y, allm, act = tp.year.to_numpy(), np.ones(len(tp), bool), np.asarray(d >= pd.Timestamp(C.ACTIVE_FROM))
    spa, rows = spa_blocks(ls, [f for f in fam if f[2] != INTER]), []
    for hid, h, b in fam:
        if b == INTER:            # взаимодействие (W2_STAT_PLAN.md разд. 3–4): без SPA, проценты к Q клетки 00
            r = _inter(ls, tp, allm, "main", "M", hid, h, c00)
            r.update(p_spa_c=np.nan, spa_block="нет (взаимодействие)", spa_candidates="", p_stepm=np.nan, spa_t=np.nan)
            rows.append(r)
            rows += [_inter(ls, tp, m, k, w, hid, h, c00) for k, w, m in (("window", "h1_2018-2021", y <= 2021), ("window", "h2_2022-2026", y >= 2022), ("active", "d>=" + C.ACTIVE_FROM, act))]
            continue
        r = AT._row("main", "M", hid, h, b, ls, tp, allm)
        cs, s = spa[b]
        i = cs.index(h)
        r.update(p_spa_c=s["p_c"], spa_block=b, spa_candidates="|".join(cs), p_stepm=float(s["p_step"][i]), spa_t=float(s["t"][i]))
        rows.append(r)
        rows += [AT._row(k, w, hid, h, b, ls, tp, m) for k, w, m in (("window", "h1_2018-2021", y <= 2021), ("window", "h2_2022-2026", y >= 2022), ("active", "d>=" + C.ACTIVE_FROM, act))]
    rows += [AT._row("reference", "M", "ref|%s|%s" % (h, b), h, b, ls, tp, allm) for _, h, b in ref]
    t = pd.DataFrame(rows)
    for k in ("p_spa_c", "spa_block", "spa_candidates", "p_stepm", "spa_t", "p_holm_N", "p_holm_Nwide", "p_holm_m", "p_holm_wave"):
        t[k] = t[k] if k in t else np.nan
    m = (t["kind"] == "main").to_numpy()
    p = t.loc[m, "p_dm"].to_numpy(float)
    t.loc[m, "p_holm_N"], t.loc[m, "p_holm_Nwide"], t.loc[m, "p_holm_m"] = S.holm_n(p, N), S.holm_n(p, N_wide), S.holm_n(p, len(p))
    w = m & t["hypothesis"].isin(set(hx(fam))).to_numpy()
    t.loc[w, "p_holm_wave"] = S.holm_n(t.loc[w, "p_dm"].to_numpy(float), m_wave)
    t["n_holm"], t["n_holm_wide"], t["m_family"], t["m_wave"], t["B"] = N, N_wide, int(m.sum()), m_wave, S.B
    t["verdict"] = [(ACT.verdict(dl, ph, None, INTER_TEXT) if b == INTER else ACT.verdict(dl, ph, ps, b)) + "; " + HIST if k == "main" else NOTE[k]
                    for dl, ph, ps, b, k in zip(t["delta_pct"], t["p_holm_N"], t["p_spa_c"], t["base"], t["kind"])]
    return t


INTER, INTER_BASE, INTER_TEXT = "I(10+01-00)", "I-base", "суммы отдельных эффектов"


def _inter(ls, tp, m, kind, win, hid, h, c00) -> dict:
    """Строка H-Xi: ряд 11 против составной базы ℓ10 + ℓ01 − ℓ00 (`ls[INTER_BASE]`, как `ac_eval_tab._pair`); Δ и интервал пересчитаны к Q клетки 00."""
    r = AT._row(kind, win, hid, h, INTER_BASE, ls, tp, m)
    k = float(ls[INTER_BASE][m].mean() / ls[c00][m].mean())
    r.update(base=INTER, qlike_b=float(ls[c00][m].mean()), delta_pct=r["delta_pct"] * k, lo90=r["lo90"] * k, hi90=r["hi90"] * k)
    return r


def years(tp, ls: dict, fam: list, ref: list) -> pd.DataFrame:
    comps = [(h, b) for _, h, b in fam + ref if b != INTER]
    names = sorted({k for c in comps for k in c})
    yrs = Y.years(tp, {k: ls[k] for k in names}, comps)
    gap = Y.identity_gap(yrs)
    if not gap <= TOL_ID:
        raise SystemExit("Σ вкладов периодов ≠ Δ на D_M (%.3g > %g) — оценка отказана" % (gap, TOL_ID))
    return yrs


def _months(fh: pd.DataFrame, fb: pd.DataFrame) -> dict:
    need = ("active", "refit_R", "lam")
    if all(c in fh for c in need) and all(c in fb for c in need):
        return CH.months(fh, fb, [])
    return {"n_months": float("nan"), "share_lam_changed": float("nan")}


def change(rv, d, F: dict, frames: dict, rows: list, extra=()) -> pd.DataFrame:
    m, a = role(rows, "main")[0], C.abl_of(rows)
    act, out = np.asarray(pd.DatetimeIndex(d) >= pd.Timestamp(C.ACTIVE_FROM)), []
    for h, b in dict.fromkeys(((m, a), (m, "S-RCK")) + tuple(extra)):
        c = CH.contrast(rv, F[h], F[b], act)
        mo = _months(frames.get(h, {}), frames.get(b, {}))
        out += [dict(pair="%s|%s" % (h, b), key=k, value=v, text="") for k, v in c.items()]
        out.append(dict(pair="%s|%s" % (h, b), key="formulation", value=float("nan"), text=CH.formulate(c)))
        out += [dict(pair="%s|%s" % (h, b), key=k, value=v, text="" if np.isfinite(v) else "нет данных") for k, v in mo.items()]
    return pd.DataFrame(out)


# ---------------- W2 (W2_STAT_PLAN.md, версия 2) ----------------
REFS2 = ("S-RCD", C.W1A, "X1", "W5-G", "K1")
BOOSTS, ALPHA10 = ("K2", "K3"), 0.10          # Ж-277: главная цель — против архивных бустингов, чтение на 10 % (разд. 3а)
BLOCK = 126
CHK = ("abl", "ablx", "ctrl", "fac")
SMALL_TEXT = "алгоритмы почти не меняют прогноз"
FAC_COLS = ("set", "factors", "quantity", "label", "series", "base", "scale", "value_pct", "lo90", "hi90", "p_one", "p_two", "note")
BLOCK_COLS = ("hypothesis", "series", "base", "block", "first_tplus", "last_tplus", "n", "delta_pct", "contrib_pct", "upd_in", "upd_prev", "note")


def family2(x: str, rows: list, generic: bool = False, srck_ref: bool = False) -> list:
    """Разд. 3: H-X1, H-X2, H-X1x, ctrl, var, факторные H-Xf0…f4, H-Xs, H-Xi, H-J3; повторная пара (ряд, база) — одна строка с первой меткой.
    Волны из плана (W4+): `srck_ref` — без H-X2 (S-RCK справочно); var с `base`-списком и поле `vs` — строки `H-X:<ряд>|<база>`."""
    m, a, ax = role(rows, "main")[0], C.abl_of(rows), C.ablx_of(rows)
    fam = [("H-%s1" % x, m, a)] + ([] if srck_ref else [("H-%s2" % x, m, "S-RCK")]) + ([("H-%s1x" % x, m, ax)] if ax else [])
    fam += [("H-%s%s" % (x, k), m, k) for k in BOOSTS]
    fam += [("H-%s1c%d" % (x, k + 1), m, c) for k, c in enumerate(role(rows, "ctrl"))]
    base = {q["id"]: q["base"] for q in rows}
    fam += [("H-%sv%d" % (x, k + 1), v, base[v]) for k, v in enumerate(role(rows, "var")) if not isinstance(base[v], list)]
    if generic:
        fam += [("H-%s:%s|%s" % (x, q["id"], b), q["id"], b) for q in rows for b in ((q["base"] if isinstance(q["base"], list) else []) + list(q["vs"] or []))]
    c = C.cell_ids(rows).get("")
    if c:
        fam += [("H-%sf0" % x, c["11"], c["00"]), ("H-%sf1" % x, c["10"], c["00"]), ("H-%sf2" % x, c["01"], c["00"]), ("H-%sf3" % x, c["11"], c["01"]), ("H-%sf4" % x, c["11"], c["10"])]
        fam += [("H-%ss" % x, c["add"], c["00"])] if "add" in c else []
        fam += [("H-%si" % x, c["11"], INTER)]
    fam += [("H-J3", m, C.refit_of(rows))] if x == "J" else []
    out, seen = [], set()
    for f in fam:
        if (f[1], f[2]) not in seen:
            seen.add((f[1], f[2]))
            out.append(f)
    return out


def reference2(rows: list, fam: list, extra=()) -> list:
    """Справочные строки; `extra` — дополнительные базы main (W4+: сохранённые ряды сверх W1-A, S-RCK при `srck=ref`)."""
    m, a, seen = role(rows, "main")[0], C.abl_of(rows), {(h, b) for _, h, b in fam}
    return [("ref", h, b) for h, b in [(m, b) for b in REFS2 + tuple(extra)] + [(a, "S-RCK")] if (h, b) not in seen]


def extra_pairs(rows: list) -> list:
    """Разд. 8: (main, ablx), (main, refit), (10, 00), (01, 00) и пары невырожденности (строка, main), (строка, S-RCK) для abl, ablx, ctrl, fac."""
    m, out = role(rows, "main")[0], []
    out += [(m, C.ablx_of(rows))] if C.ablx_of(rows) else []
    out += [(m, C.refit_of(rows))] if C.refit_of(rows) else []
    c = C.cell_ids(rows).get("")
    out += [(c["10"], c["00"]), (c["01"], c["00"])] if c else []
    out += [(r["id"], b) for r in rows if r["role"] in CHK for b in (m, "S-RCK")]
    return out


def blocks(tp, ls: dict, fam: list, x: str, upd) -> pd.DataFrame:
    """Разд. 7: блоки по 126 датам D_M; Σ вкладов = Δ (допуск 1e-10, иначе отказ); у J — upd_in / upd_prev по колонке `upd` main."""
    tp, n, rows = pd.DatetimeIndex(tp), len(tp), []
    keep = list(dict.fromkeys(hx(fam))) + (["H-J3"] if x == "J" else [])
    nb = -(-n // BLOCK)
    u = None if upd is None else np.asarray(upd, float)
    ub = [float(u[i * BLOCK:(i + 1) * BLOCK].sum()) for i in range(nb)] if u is not None else [np.nan] * nb
    for hid, h, b in [f for f in fam if f[0] in keep]:
        lh, lb = ls[h], ls[b]
        qb, tot = float(lb.mean()), 100.0 * float((ls[h] - ls[b]).mean()) / float(lb.mean())
        cs = []
        for i in range(nb):
            sl = slice(i * BLOCK, (i + 1) * BLOCK)
            c = 100.0 * float((lh[sl] - lb[sl]).sum()) / (n * qb)
            cs.append(c)
            rows.append(dict(hypothesis=hid, series=h, base=b, block=i, first_tplus=str(tp[sl].min().date()), last_tplus=str(tp[sl].max().date()), n=len(lh[sl]),
                             delta_pct=100.0 * float(lh[sl].mean() - lb[sl].mean()) / float(lb[sl].mean()), contrib_pct=c, upd_in=ub[i], upd_prev=ub[i - 1] if i else np.nan,
                             note="" if u is not None else "upd: нет данных"))
        if not abs(sum(cs) - tot) <= TOL_ID:
            raise SystemExit("Σ вкладов блоков %s ≠ Δ на D_M (%.3g > %g) — оценка отказана" % (hid, abs(sum(cs) - tot), TOL_ID))
    return pd.DataFrame(rows, columns=list(BLOCK_COLS))


def _q(ls, k):
    return float(ls[k].mean())


def factorial(tp, ls: dict, rows: list, factors, fam: list) -> pd.DataFrame:
    """Разд. 3: a, b, a + b, s, s − (a + b), J₁₁, I (в % Q₀₀; тождество J₁₁ = a + b + I — допуск 1e-10, иначе отказ), условные эффекты a|b, b|a (в % Q своей базы)."""
    idx, out = S.idx_for(len(tp)), []
    lab = {(h, b): hid for hid, h, b in fam}
    for s, c in C.cell_ids(rows).items():
        L = {k: ls[v] for k, v in c.items()}
        LI = L["10"] + L["01"] - L["00"]
        q00 = float(L["00"].mean())
        k_i = float(LI.mean()) / q00

        def put(qty, h, b, lh, lb, scale, k=1.0, label=None, two=False):
            ci, dm = S.boot_ci(lh, lb, idx), S.dm_nw(lb, lh, S.nw_lag(len(lh)))
            p = dm["p_one"]
            out.append(dict(set=s or "основной", factors="|".join(factors or []), quantity=qty, label=(label or lab.get((h, b), "описание")) if s == "" else "справочно", series=h, base=b, scale=scale,
                            value_pct=ci["delta_pct"] * k, lo90=ci["lo90"] * k, hi90=ci["hi90"] * k, p_one=p, p_two=2 * min(p, 1 - p) if two else np.nan,
                            note="" if s == "" else "справочно, p сырой, без Холма"))
        put("a: только фактор 1", c["10"], c["00"], L["10"], L["00"], "Q00")
        put("b: только фактор 2", c["01"], c["00"], L["01"], L["00"], "Q00")
        put("a + b: сумма отдельных", "10+01-00", c["00"], LI, L["00"], "Q00", label="описание")
        if "add" in c:
            put("s: простая сумма (модель)", c["add"], c["00"], L["add"], L["00"], "Q00")
            put("s − (a + b)", c["add"], INTER, L["add"], LI, "Q00", k=k_i, label="описание")
        put("J11: совместный", c["11"], c["00"], L["11"], L["00"], "Q00")
        put("I: взаимодействие", c["11"], INTER, L["11"], LI, "Q00", k=k_i, label=lab.get((c["11"], INTER)) if s == "" else None, two=True)
        put("a|b: фактор 1 при факторе 2", c["11"], c["01"], L["11"], L["01"], "Q01")
        put("b|a: фактор 2 при факторе 1", c["11"], c["10"], L["11"], L["10"], "Q10")
        v = {r["quantity"][:3]: r["value_pct"] for r in out if r["set"] == (s or "основной")}
        i_ind = 100.0 * (_q(ls, c["11"]) - _q(ls, c["10"]) - _q(ls, c["01"]) + q00) / q00
        gap = max(abs(v["J11"] - v["a: "] - v["b: "] - v["I: "]), abs(v["I: "] - i_ind))
        if not gap <= TOL_ID:
            raise SystemExit("тождество взаимодействия набора %r: J11 ≠ a + b + I (%.3g > %g) — оценка отказана" % (s, gap, TOL_ID))
    return pd.DataFrame(out, columns=list(FAC_COLS))


def verdict10(base: str, delta: float, p_raw: float, p_holm: float) -> tuple:
    """Разд. 3а (Ж-277): (вывод на 10 % — номинально и после поправки на поиск раздельно, чего не хватает)."""
    if not delta < 0:
        return "против %s: численно не лучше; значимости нет" % base, "среднего выигрыша"
    nom = "номинально значимо на 10 %% (p = %.4g)" % p_raw if p_raw < ALPHA10 else "номинально не значимо на 10 %% (p = %.4g)" % p_raw
    adj = "после поправки на поиск (Холм, N из ключа): %s на 10 %% (p = %.4g)" % ("значимо" if p_holm < ALPHA10 else "не значимо", p_holm)
    lack = "устойчивости ежедневных разностей" if p_raw >= ALPHA10 else "подтверждения после учёта поиска" if p_holm >= ALPHA10 else "—"
    return "против %s: %s; %s" % (base, nom, adj), lack


def boost_cols(st: pd.DataFrame, ls: dict) -> pd.DataFrame:
    """W2: у строк main семейства — mean_d = среднее (l_база − l_ряд), se_nw (Ньюи–Уэст, лаг 8); у H-XK2, H-XK3 — verdict10 и lack. Протокол — тот же `dm_nw`."""
    st = st.copy()
    md, se, v10, lk = [], [], [], []
    for _, r in st.iterrows():
        if r["kind"] != "main":
            md.append(np.nan), se.append(np.nan), v10.append(""), lk.append("")
            continue
        b = INTER_BASE if r["base"] == INTER else r["base"]
        dm = S.dm_nw(ls[b], ls[r["series"]], int(r["lag"]))
        md.append(dm["mean_d"])
        se.append(abs(dm["mean_d"] / dm["stat"]) if np.isfinite(dm["stat"]) and dm["stat"] != 0 else np.nan)
        v, k = verdict10(r["base"], r["delta_pct"], r["p_dm"], r["p_holm_N"]) if r["base"] in BOOSTS else ("", "")
        v10.append(v), lk.append(k)
    st["mean_d"], st["se_nw"], st["verdict10"], st["lack"] = md, se, v10, lk
    return st


def boost_text(st: pd.DataFrame, x: str) -> tuple:
    """Сводная: (k2_p_raw, k2_p_holm_n, k3_p_raw, k3_p_holm_n, текст). «Лучше обоих» — только если оба проходят на одном уровне."""
    r = {k: st[(st["kind"] == "main") & (st["hypothesis"] == "H-%s%s" % (x, k))].iloc[0] for k in BOOSTS}
    good = lambda k, c: bool(r[k]["delta_pct"] < 0 and r[k][c] < ALPHA10)  # noqa: E731
    both = [lvl for lvl, c in (("номинально", "p_dm"), ("после поправки на поиск", "p_holm_N")) if good("K2", c) and good("K3", c)]
    txt = " | ".join("%s; не хватает: %s" % (r[k]["verdict10"], r[k]["lack"]) for k in BOOSTS)
    txt += " | " + ("значимо лучше обоих бустингов на 10 %%: %s" % ", ".join(both) if both else "не «лучше обоих»: оба сравнения на одном уровне не проходят")
    return r["K2"]["p_dm"], r["K2"]["p_holm_N"], r["K3"]["p_dm"], r["K3"]["p_holm_N"], txt


def remarks2(rows: list, ch: pd.DataFrame, tb: pd.DataFrame, amp: bool = False) -> tuple:
    """Разд. 8: вырожденность (строка ≈ main | ≈ S-RCK), абляция переобучением хуже S-RCK, нет абляции частей HAR-J / ML. Возвращает (замечания, {id: флаги})."""
    m, rem, flags = role(rows, "main")[0], [], {}
    f = ch[ch["key"] == "formulation"].set_index("pair")["text"]
    q = tb.set_index("series")["qlike"]
    for r in rows:
        if r["role"] not in CHK:
            continue
        near = [n for n, b in (("≈ main", m), ("≈ S-RCK", "S-RCK")) if f.get("%s|%s" % (r["id"], b)) == SMALL_TEXT]
        if near:
            rem.append("%s: вырожден (%s)" % (r["id"], " | ".join(near)))
            flags.setdefault(r["id"], set()).add("degen")
        if r["role"] in ("abl", "ablx") and r["kind"] == "retrain" and q[r["id"]] > q["S-RCK"]:
            rem.append("%s: абляция переобучением хуже S-RCK (Δ %+.3f %%) — возможное недообучение контроля; вывод о механизме по ней ограничен" % (r["id"], 100 * (q[r["id"]] - q["S-RCK"]) / q["S-RCK"]))
            flags.setdefault(r["id"], set()).add("retrain_worse")
    parts = {r["part"] for r in rows}
    rem += ["вклад %s отдельной абляцией не проверен" % t for p, t in (("har", "HAR-J-части"), ("ml", "ML-части")) if p not in parts]
    if amp:               # W3, M: main против архивных амплитуд 0 и 1 (W3_STAT_PLAN.md разд. 6–10)
        for b in (C.abl_of(rows), C.ablx_of(rows)):
            if f.get("%s|%s" % (m, b)) == SMALL_TEXT:
                rem.append("%s: амплитуда неотличима от %s" % (m, b))
                flags.setdefault(b, set()).add("degen")
    return rem, flags
