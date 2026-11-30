"""T1 цикл 10: h = 5 — упрощение Cjfe + K1 + E1 по (42) против точной (FINAL + КЛ1); сочетание Z.K1E1 при двух принятых; рекомендация по (43) (карточка, разд. 7)."""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.t1s import s_tables as TB
from models_v2.gl3v.t1s4 import s4_spec as S4, s4_tables as T4

from . import c10_eng as E, c10_simp as P, c10_spec as S


def run_one(p: pd.DataFrame, name: str) -> tuple:
    """Один кандидат h = 5: ряд, КЛ по (24)/(37) на своём ряде (у K1 и Z — КЛ0), решение (42) против точной. Возвращает (строка, строки КЛ, годы, бумаги, ряды, результаты пар)."""
    sp, base = S.h5_spec(name), TB.exact_frames(S.H5, "dev")
    s = E.series5(p, sp, "dev")
    pick, rows, sel = ("KL0", [], s) if sp.sig else P.pick_kl(s, S.H5, sp.kls)
    step = P.step_row(name, S.H5, pick, sel, base, S.n_params5(sp, pick), S.n_comp5(sp, pick), sig=sp.sig, wm=sp.wm, refit_k=1)
    y, t = P.years_ticks(sel, base, S.H5)
    res = {f"{S.PFX}{name}.KL0": rows[0]["M17_KL0"] if rows else step["m17_simple"]} | {f"{S.PFX}{name}.{r['variant']}": r["M17"] for r in rows}
    ser = {(name, "KL0"): s} | ({(name, pick): sel} if pick != "KL0" else {})
    return step, [{"cand": name} | {k: v for k, v in r.items() if k != "window"} for r in rows], [a | {"cand": name} for a in y], [a | {"cand": name} for a in t], ser, res


def reference() -> dict:
    """Снимок закрытых чисел для отчёта (класс № 178): точная и Cjfe + КЛ1 (S4), dev и full."""
    s4 = next(s for s in json.loads((S4.DOCS / "decision.json").read_text(encoding="utf-8"))["h5"]["steps"] if s["cand"] == "Cjfe")
    keep = ("cand", "selected_kl", "params", "m17_simple", "loss_pct", "upper90_pct", "passed")
    return {"exact_h5": T4.exact_numbers(S.H5) | {"goal": S.GOAL[S.H5]}, "cjfe": {k: x for k, x in s4.items() if k in keep},
            "cjfe_full": pd.read_csv(S4.DOCS / "s4_full_rows.csv").query("cand == 'Cjfe' and h == 5").iloc[0].to_dict()}


def recommend(steps: list, cjfe: dict) -> dict:
    """Простейшая из прошедших и самой Cjfe (43): параметры → компоненты → М17 dev."""
    cands = [s for s in steps if s["passed"]] + [{"cand": "Cjfe", "params": cjfe["params"], "components": 2, "m17_simple": cjfe["m17_simple"], "passed": True}]
    return min(cands, key=lambda s: (s["params"], s["components"], s["m17_simple"]))
