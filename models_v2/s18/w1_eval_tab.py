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
    return fam[0][0], fam[1][0] if fam[0][2] != "S-RCK" else fam[0][0]


def reference(rows: list) -> list:
    m, a = role(rows, "main")[0], C.abl_of(rows)
    return [("ref", m, b) for b in REFS if b != a] + ([] if a in C.CONTROLS else [("ref", a, "S-RCK")])


def table(rv, tp, F: dict, ls: dict, rows: list) -> pd.DataFrame:
    tp, idx, out = pd.DatetimeIndex(tp), S.idx_for(len(tp)), []
    ids, abl = [q["id"] for q in rows], C.abl_of(rows)
    bases = list(C.CONTROLS) + [abl]
    q = {k: float(ls[k].mean()) for k in ls}
    rl = {r["id"]: r["role"] for r in rows}
    for k in ids + list(C.CONTROLS):
        lab = "диагностика (не прогноз)" if rl.get(k) == "diag" else rl.get(k, "control (не пересчитывается)")
        r = dict(series=k, role=lab, n=len(tp), first_tplus=str(tp.min().date()), last_tplus=str(tp.max().date()), qlike=q[k])
        for j, b in enumerate(bases):
            col = "abl" if j == len(bases) - 1 else b
            ci = S.boot_ci(ls[k], ls[b], idx) if (k in ids and k != b and rl[k] != "diag") else dict(lo90=np.nan, hi90=np.nan)
            r["d_%s_pct" % col], r["lo90_%s" % col], r["hi90_%s" % col] = 100.0 * (q[k] - q[b]) / q[b], ci["lo90"], ci["hi90"]
        out.append(r)
    return pd.DataFrame(out)


def spa_blocks(ls: dict, fam: list) -> dict:
    idx, blocks = S.idx_for(len(next(iter(ls.values())))), {}
    for _, h, b in fam:
        blocks.setdefault(b, []).append(h)
    return {b: (cs, SP.spa_stepm(ls[b], np.column_stack([ls[c] for c in cs]), idx)) for b, cs in blocks.items()}


def stats(tp, d, ls: dict, fam: list, ref: list, N: int, N_wide: int) -> pd.DataFrame:
    tp, d = pd.DatetimeIndex(tp), pd.DatetimeIndex(d)
    y, allm, act = tp.year.to_numpy(), np.ones(len(tp), bool), np.asarray(d >= pd.Timestamp(C.ACTIVE_FROM))
    spa, rows = spa_blocks(ls, fam), []
    for hid, h, b in fam:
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
    t.loc[w, "p_holm_wave"] = S.holm_n(t.loc[w, "p_dm"].to_numpy(float), C.M_WAVE)
    t["n_holm"], t["n_holm_wide"], t["m_family"], t["m_wave"], t["B"] = N, N_wide, int(m.sum()), C.M_WAVE, S.B
    t["verdict"] = [ACT.verdict(dl, ph, ps, b) + "; " + HIST if k == "main" else NOTE[k] for dl, ph, ps, b, k in zip(t["delta_pct"], t["p_holm_N"], t["p_spa_c"], t["base"], t["kind"])]
    return t


def years(tp, ls: dict, fam: list, ref: list) -> pd.DataFrame:
    comps = [(h, b) for _, h, b in fam + ref]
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


def change(rv, d, F: dict, frames: dict, rows: list) -> pd.DataFrame:
    m, a = role(rows, "main")[0], C.abl_of(rows)
    act, out = np.asarray(pd.DatetimeIndex(d) >= pd.Timestamp(C.ACTIVE_FROM)), []
    for h, b in dict.fromkeys(((m, a), (m, "S-RCK"))):
        c = CH.contrast(rv, F[h], F[b], act)
        mo = _months(frames.get(h, {}), frames.get(b, {}))
        out += [dict(pair="%s|%s" % (h, b), key=k, value=v, text="") for k, v in c.items()]
        out.append(dict(pair="%s|%s" % (h, b), key="formulation", value=float("nan"), text=CH.formulate(c)))
        out += [dict(pair="%s|%s" % (h, b), key=k, value=v, text="" if np.isfinite(v) else "нет данных") for k, v in mo.items()]
    return pd.DataFrame(out)
