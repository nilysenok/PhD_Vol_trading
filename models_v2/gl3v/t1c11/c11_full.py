"""T1 цикл 11: full принятых на dev (оценка, не выбор; карточка, разд. 5). КЛ берётся из `decision.json` — на full не выбирается."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.t1 import feat
from models_v2.gl3v.t1c10 import c10_feat as F0, c10_simp as P
from models_v2.gl3v.t1s import s_calc

from . import c11_est as E, c11_level as LV, c11_spec as S, c11_tables as TB


def todo(dec: dict) -> list:
    """Принятые на dev: [(имя, КЛ)]. Кандидаты — только из S.SELECT (КЛ0), G3 — если прошла (42) против FINAL (КЛ из решения). Имена контролей и диагностик не принимаются."""
    out = [(v, "KL0") for v in S.SELECT if v in dec["select"]["accepted"]]
    if dec["g3"]["step"]["passed"]:
        out.append(("G3", dec["g3"]["step"]["selected_kl"]))
    return out


def compute(items: list) -> tuple:
    """(таблицы {имя: DataFrame}, ряды {(имя, КЛ): кадр}) full принятых. Панель full ≤ 2026-02-27; шаги ≤ LAST_YEAR; опорная строка J1b (C10) — справочно."""
    p = s_calc.panel("full")
    base = TB.b0_frame("full")
    ref, _, _ = P.full_row("J1b", S.H, "KL0", E.series(p, "J1b", "full"), [base])
    rows, years, tick, ser = [ref | {"vs_j1b_pct": 0.0}], [], [], {}
    for name, kl in items:
        s = LV.apply(base) if name == "L1" else E.series(p, name, "full")
        out = s if kl == "KL0" else P.calibrate(s, S.H, kl)
        r, y, t = P.full_row(name, S.H, kl, out, [base])
        rows.append(r | {"vs_j1b_pct": 100.0 * (1.0 - r["m17_full"] / ref["m17_full"])})
        years += y
        tick += t
        ser[(name, kl)] = out
    T = {"full_rows.csv": pd.DataFrame(rows), "full_years.csv": pd.DataFrame(years), "full_tick.csv": pd.DataFrame(tick),
         "full_inputs.csv": pd.DataFrame([F0.input_counts(F0.read_raw("full"), p) | {"n_rv_subst": int(feat.rv_pos(p)[1])}])}
    return T, ser
