"""T1 цикл 10: full принятых на dev (оценка, не выбор; карточка, разд. 8). КЛ берётся из `decision.json` — на full не выбирается."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.t1 import feat
from models_v2.gl3v.t1c8.c8_tables import _tabs
from models_v2.gl3v.t1c9 import c9_vars as V
from models_v2.gl3v.t1s import s_calc
from models_v2.gl3v.t1s import s_tables as TB

from . import c10_eng as E, c10_feat as F, c10_simp as P, c10_spec as S


def todo(dec: dict) -> list:
    """Принятые на dev: [(вид, имя, h, КЛ)]; вид — select | simp22 | simp5. Имена контролей не принимаются."""
    out = [("select", v, S.H22, "KL0") for v in S.SELECT if v in dec["select"]["accepted"]]
    out += [("simp22", s["cand"], S.H22, s["selected_kl"]) for s in dec["j1"]["steps"] if s["passed"] and s["cand"] in S.J1]
    out += [("simp5", s["cand"], S.H5, s["selected_kl"]) for s in dec["h5"]["steps"] if s["passed"] and s["cand"] in ("K1", "E1", "Z.K1E1")]
    return out


def compute(items: list) -> tuple:
    """(таблицы {имя: DataFrame}, ряды {(имя, КЛ, h): кадр}) full принятых. Панель full ≤ 2026-02-27; шаги ≤ LAST_YEAR."""
    p = s_calc.panel("full")
    base = E.b0_frame("full") if any(k != "simp5" for k, *_ in items) else None
    sel, simp, ser, cl_done = {"rows": [], "years": [], "tick": []}, {"rows": [], "years": [], "tick": []}, {}, False
    for kind, name, h, kl in items:
        if kind == "select":
            alt = E.series22(p, name, "full")
            rows, yrs, tick = _tabs(base, {name: alt} | ({} if cl_done else {"CL": V.cl(base)}), "full")
            cl_done = True
            for k, x in (("rows", rows), ("years", yrs), ("tick", tick)):
                sel[k] += x
            ser[(name, "KL0", h)] = alt
            continue
        s, b = (E.series22(p, name, "full"), [base]) if kind == "simp22" else (E.series5(p, S.h5_spec(name), "full"), TB.exact_frames(S.H5, "full"))
        out = s if kl == "KL0" else P.calibrate(s, h, kl)
        r, y, t = P.full_row(name, h, kl, out, b)
        simp["rows"].append(r)
        simp["years"] += y
        simp["tick"] += t
        ser[(name, kl, h)] = out
    names = {"full_variants.csv": sel["rows"], "full_years.csv": sel["years"], "full_tick.csv": sel["tick"], "full_simp_rows.csv": simp["rows"], "full_simp_years.csv": simp["years"],
             "full_simp_tick.csv": simp["tick"]}
    T = {n: pd.DataFrame(x) for n, x in names.items() if x}
    T["full_inputs.csv"] = pd.DataFrame([F.input_counts(F.read_raw("full"), p) | {"n_rv_subst": int(feat.rv_pos(p)[1])}])
    return T, ser
