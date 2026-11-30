"""T1 цикл 11: счёт dev — кандидаты D1, P3, Q1, L1, диагностики D0, JL, контроли и правило; упрощение G3 по (42); проверка вложений (карточка, разд. 2–4). Чистые функции от панели и кадров."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t1c8.c8_tables import _tabs, m17_dev
from models_v2.gl3v.t1c10 import c10_eng as E0, c10_simp as P

from . import c11_ctrl as C, c11_est as E, c11_level as LV, c11_spec as S

def gap(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """max |ln F_a − ln F_b| на общих строках; разные строки — inf."""
    if len(a) != len(b) or not (a[["date", "ticker"]].to_numpy() == b[["date", "ticker"]].to_numpy()).all():
        return float("inf")
    return float(np.abs(np.log(a["f"].to_numpy()) - np.log(b["f"].to_numpy())).max())


def nest_checks(p: pd.DataFrame, scope: str, base: pd.DataFrame) -> dict:
    """Вложения (в): выключенный механизм — ряд основы (побитно либо в объявленном допуске NEST_TOL)."""
    j1b, d0 = E.series(p, "J1b", scope), E.series(p, "D0", scope)
    return {"J1b_vs_c10": gap(j1b, E0.series22(p, "J1b", scope)), "D1_off_vs_D0": gap(E.series(p, "D1", scope, lev=False), d0),
            "Q1_it0_vs_J1b": gap(E.series(p, "Q1", scope, maxit=0), j1b), "L1_off_vs_KL6b": gap(LV.apply(base, q=1.0, rho=float("inf")), LV.ref_kl6b(base)),
            "P3_inf_vs_D0": gap(E.series(p, "P3", scope, n_i=None), d0), "G3_17_vs_J1b": gap(E.series(p, "G3", scope, n_groups=17), j1b)}


def nest_ok(nest: dict) -> bool:
    return all(nest[k] <= t for k, t in S.NEST_TOL.items())


def select(p: pd.DataFrame, base: pd.DataFrame) -> tuple:
    """(таблицы {имя: DataFrame}, ряды {имя: кадр}, строки правила). Кандидаты и диагностики против B0, контроли CL, REF.KL6b, CM, CU."""
    vs = {v: (LV.apply(base) if v == "L1" else E.series(p, v, "dev")) for v in S.SELECT}
    diag = {v: E.series(p, v, "dev") for v in S.DIAG}
    j1b = E.series(p, "J1b", "dev")
    ctr = C.controls(base, vs)
    alts = vs | diag | {"J1b": j1b} | ctr
    rows, yrs, tick = _tabs(base, alts, "dev")
    dr = C.draws(int(p["date"].nunique()), base, vs)
    rows = C.decide_rows(rows, dr)
    coef = pd.DataFrame([{"variant": v} | c for v, s in (vs | diag | {"J1b": j1b}).items() for c in s.attrs.get("coef", [])])
    T = {"dev_variants.csv": pd.DataFrame(rows), "dev_draws.csv": dr, "dev_years.csv": pd.DataFrame(yrs), "dev_tick.csv": pd.DataFrame(tick), "dev_coef.csv": coef}
    return T, alts, rows


def simplify(p: pd.DataFrame, base: pd.DataFrame, j1b: pd.DataFrame) -> tuple:
    """G3 по (42): против FINAL (основное) и справочно против J1b; КЛ — по (24)/(37) на собственном ряде, только dev. (шаг, шаг против J1b, строки КЛ, годы, бумаги, ряды, результаты пар)."""
    s = E.series(p, "G3", "dev")
    pick, rows, sel = P.pick_kl(s, S.H, S.KLS)
    n_par = S.PARAMS["G3"][0] + (pick != "KL0")
    step = P.step_row("G3", S.H, pick, sel, [base], n_par, 1 + (pick != "KL0"), vs="FINAL")
    vj = {"cand": "G3", "vs": "J1b"} | P.decide(sel, [j1b], S.H) | {"selected_kl": pick}
    krows = [{"cand": "G3"} | {k: v for k, v in r.items() if k != "window"} for r in rows]
    y, t = P.years_ticks(sel, [base], S.H)
    ser = {("G3", "KL0"): s} | ({("G3", pick): sel} if pick != "KL0" else {})
    res = {f"{S.PFX}G3.KL0": rows[0]["M17_KL0"]} | {f"{S.PFX}G3.{r['variant']}": r["M17"] for r in rows}
    return step, vj, krows, [a | {"cand": "G3"} for a in y], [a | {"cand": "G3"} for a in t], ser, res


def plateau(p: pd.DataFrame, base: pd.DataFrame, accepted: list) -> pd.DataFrame:
    """Плато соседей принятых кандидатов (разд. 7): М17 dev точки и двух соседей (гиперпараметр из `S.PLATEAU`)."""
    rows = []
    for v in accepted:
        pts = {"point": {}} | S.PLATEAU[v]
        for k, kw in pts.items():
            s = LV.apply(base, **kw) if v == "L1" else E.series(p, v, "dev", **kw)
            rows.append({"cand": v, "point": k, "param": ";".join(f"{a}={b}" for a, b in kw.items()) or "по карточке", "M17": m17_dev(base, s)})
    return pd.DataFrame(rows)


def b0_frame(scope: str) -> pd.DataFrame:
    return E0.b0_frame(scope)
