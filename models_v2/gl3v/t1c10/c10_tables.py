"""T1 цикл 10: счёт dev h = 22 — варианты RS1, Q1, RSQ с контролями и правилом; упрощение J1a/J1b; проверка вложения (карточка, разд. 3–6). Чистые функции от панели и кадров."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t1c8.c8_tables import _tabs

from . import c10_ctrl as C, c10_eng as E, c10_feat as F, c10_simp as P, c10_spec as S


def nest_checks(p: pd.DataFrame, scope: str) -> dict:
    """Вложение (в): RS⁺ = RS⁻ = RV/2 и rkurt = 0 → RS1, Q1, RSQ равны B0 (кадры сравниваются побитно, максимум |ln F − ln F_B0|), и B0 моего движка = `t1.engine` (FINAL)."""
    q = p.assign(rsv_pos=p["rv"] / 2, rsv_neg=p["rv"] / 2, rkurt=0.0)
    b0 = E.series22(p, "B0", scope)
    ref = E.b0_frame(scope)
    out = {"B0_vs_engine": _gap(b0, ref)}
    out |= {v: _gap(E.series22(q, v, scope), b0) for v in S.SELECT}
    return out


def _gap(a: pd.DataFrame, b: pd.DataFrame) -> float:
    if len(a) != len(b) or not (a[["date", "ticker"]].to_numpy() == b[["date", "ticker"]].to_numpy()).all():
        return float("inf")
    return float(np.abs(np.log(a["f"].to_numpy()) - np.log(b["f"].to_numpy())).max())


def select22(p: pd.DataFrame, base: pd.DataFrame, n_dates: int | None = None) -> tuple:
    """(строки правила {имя: DataFrame}, ряды {имя: кадр}). Варианты RS1/Q1/RSQ против B0, контроли CL, CM, CU."""
    vs = {v: E.series22(p, v, "dev") for v in S.SELECT}
    alts = dict(vs) | C.controls(base, vs)
    rows, yrs, tick = _tabs(base, alts, "dev")
    dr = C.draws(int(p["date"].nunique()) if n_dates is None else n_dates, base, vs)
    rows = C.decide_rows(rows, dr)
    coef = pd.DataFrame([{"variant": v} | c for v, s in vs.items() for c in s.attrs["coef"]])
    T = {"dev_variants.csv": pd.DataFrame(rows), "dev_draws.csv": dr, "dev_years.csv": pd.DataFrame(yrs), "dev_tick.csv": pd.DataFrame(tick), "dev_coef.csv": coef}
    return T, alts


def simplify22(p: pd.DataFrame, base: pd.DataFrame) -> tuple:
    """J1a, J1b по (42) против B0; КЛ — по (24)/(37) на собственном ряде, только dev. Возвращает (шаги, строки КЛ, годы, бумаги, ряды, результаты пар)."""
    steps, krows, years, ticks, series, res = [], [], [], [], {}, {}
    for n in S.J1:
        s = E.series22(p, n, "dev")
        pick, rows, sel = P.pick_kl(s, S.H22, S.KLS)
        steps.append(P.step_row(n, S.H22, pick, sel, [base], S.n_params22(n, pick), 1 + (pick != "KL0"), jump="1", refit_k=1))
        krows += [{"cand": n} | {k: v for k, v in r.items() if k != "window"} for r in rows]
        y, t = P.years_ticks(sel, [base], S.H22)
        years += [a | {"cand": n} for a in y]
        ticks += [a | {"cand": n} for a in t]
        series |= {(n, "KL0"): s} | ({(n, pick): sel} if pick != "KL0" else {})
        res |= {f"{S.PFX}{n}.KL0": rows[0]["M17_KL0"]} | {f"{S.PFX}{n}.{r['variant']}": r["M17"] for r in rows}
    return steps, krows, years, ticks, series, res


def recommend(steps: list) -> dict | None:
    """Простейшая из прошедших по (43): параметры, компоненты, затем М17 dev (при равенстве — меньший М17). None — никто не прошёл."""
    ok = [s for s in steps if s["passed"]]
    return min(ok, key=lambda s: (s["params"], s["components"], s["m17_simple"])) if ok else None


def full_series22(p: pd.DataFrame, name: str, kl: str) -> pd.DataFrame:
    """Ряд full принятого варианта h = 22: КЛ — из decision.json (не выбирается на full)."""
    s = E.series22(p, name, "full")
    return s if kl == "KL0" else P.calibrate(s, S.H22, kl)


def inputs_row(scope: str = "dev", panel: pd.DataFrame | None = None) -> dict:
    return F.check_inputs(F.read_raw(scope), panel)
