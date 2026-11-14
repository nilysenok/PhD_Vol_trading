"""S-AC-EVAL (`S_AC_SPEC.md` разд. 8.2–8.4; `S_AC_SPEC_ADD.md` разд. 4): годы и вклады, срезы, защитные наборы, H-AC1…H-AC4, DX-LVL, разложение 2 × 2 и решение AC-DEC — чистые функции по таблицам и массивам; ничего не пишут.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Пороги — константы `ac_eval_cfg` (из спецификации), не из результата; выбор по минимуму QLIKE и победы по годам не используются; S-RCK не заменяется без решения владельца (класс A).
Публичное API:
- `COMPS`, `years(tp, ls, act, tr34)` (периоды 2018…2025, 2026 до 27.02 / F, половины, вклады Σ = Δ; срезы: без 2022-02-24, без самого влиятельного дня, Δ_trim K = 22, активные дни, 34 даты 2022), `identity_gap`.
- `guard(tp, ls, yrs)`: наборы А (к W5-G) и Б (к S-RCK): У1-S…У3-S, У5-S, У6-R; в код AC-DEC не входят (печатаются при любом коде).
- `better(st, h, b)`: Δ < 0 и «подтверждено» по правилу строки (Холм N; SPA — только где `need_spa`). `PHRASE`, `phrase(st)`: better(i) ∧ better(ii) ∧ ¬better(iii-н).
- `dec_rows(tbl, g, st, diag)`, `decide(dec, tbl, st) -> (код 1…5, текст, ответ)`: выведено из строк по разд. 8.4; ответ «да» — только при AC-DEC-1."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w1_stat as SS
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_yr as AY
from models_v2.s18 import ac_eval_cfg as C
from models_v2.s18 import r_eval_tab as RT
from models_v2.s18.ac_eval_cfg import num
from models_v2.s18.ac_eval_tab import AC, HYP, I, need_spa

SETS = (("к W5-G", "W5-G", "X1"), ("к S-RCK", "S-RCK", "X1_R(S-RCK)"))
COMPS = [(AC, b) for b in C.FAM] + [(AC, C.LVL), ("X1_R(S-AC)", "X1_R(S-RCK)")] + [(h, "S-RCK") for h in ("S-ACT", "S-ACO", "S-ACP")]
GAP_KINDS = ("period", "half")
PHRASE = "улучшение обучения и польза часов — разные выводы"
TWO = (("(i)", "S-ACT", "S-RCK", "эффект нового обучения при календарной памяти"), ("(ii)", AC, "S-ACO", "эффект нового обучения при активной памяти"),
       ("(iii-о)", "S-ACO", "S-RCK", "добавочная польза часов при старой процедуре"), ("(iii-н)", AC, "S-ACT", "добавочная польза часов при новой процедуре"))
OWN = "S-RCK не заменяется без решения владельца (класс A)."
assert C.KTRIM == RT.KTRIM


def years(tp, ls: dict, act, tr34) -> pd.DataFrame:
    y, tp = AY.years(tp, ls, COMPS), pd.DatetimeIndex(tp)
    n, rows = len(tp), []
    for h, b in COMPS:
        d, lb = ls[h] - ls[b], ls[b]
        top = int(np.argmax(np.abs(d)))
        kd = np.ones(n, bool)
        kd[top] = False
        cuts = (("no_day 2022-02-24", tp != pd.Timestamp("2022-02-24")), ("no_top_day %s" % tp[top].date(), kd), ("active d>=" + C.ACTIVE_FROM, np.asarray(act, bool)), ("trunc22_34dates", np.asarray(tr34, bool)))
        for nm, keep in cuts:
            rows.append(dict(series=h, base=b, kind="slice", period=nm, n=int(keep.sum()), delta_pct=100.0 * float(d[keep].sum()) / float(lb[keep].sum())))
        rows.append(dict(series=h, base=b, kind="slice", period="trim K=%d" % C.KTRIM, n=n - 2 * C.KTRIM, delta_pct=RT.trim_delta(ls[h], lb, C.KTRIM)))
    return pd.concat([y, pd.DataFrame(rows)], ignore_index=True)


def identity_gap(yrs: pd.DataFrame) -> float:
    p = yrs[(yrs["base"] != "-") & yrs["kind"].isin(GAP_KINDS)]
    return float(max(abs(g["contrib_pct"].sum() - g["delta_total_pct"].iloc[0]) for _, g in p.groupby(["series", "base", "kind"])))


def _row(rows, st, i, cond, v, thr, f, ok) -> None:
    AY._g(rows, AC, st, i, cond, v, thr, f, ok)


def _set(rows, name, b, lay, tp, ls, yrs) -> None:
    w = yrs[(yrs["series"] == AC) & (yrs["base"] == b) & yrs["kind"].isin(GAP_KINDS)].set_index("period")
    for i, p in (("У1-S", AY.H1), ("У2-S", AY.H2), ("У3-S", "2018")):
        v = float(w.at[p, "delta_pct"])
        _row(rows, name, i, "Δ(S-AC к %s) в %s ≤ порога, %%" % (b, p), v, C.THR[i], "константа S_RCD_SPEC.md разд. 7.3 (S_AM_SPEC.md разд. 6.2)", v <= C.THR[i])
    best = w[w["kind"] == "period"]["contrib_pct"].idxmin()
    keep = ~SS.period_masks(pd.DatetimeIndex(tp))[best]
    loyo = 100.0 * float((ls[AC] - ls[b])[keep].sum()) / float(ls[b][keep].sum())
    _row(rows, name, "У5-S", "Δ(S-AC к %s) без лучшего для кандидата периода (%s) ≤ 0, %%" % (b, best), loyo, 0.0, "Δ без периода с наименьшим вкладом", loyo <= 0)
    t1, t2 = RT.trim_delta(ls[AC], ls[b], C.KTRIM), RT.trim_delta(ls["X1_R(S-AC)"], ls[lay], C.KTRIM)
    _row(rows, name, "У6-R", "Δ_trim (K = %d с каждой стороны) < 0 у F к %s и у слоя X1_R(S-AC) к %s, %%" % (C.KTRIM, b, lay), "F %+.4f; слой %+.4f" % (t1, t2), 0.0, "симметричная обрезка, база — оставшиеся даты", t1 < 0 and t2 < 0)


def guard(tp, ls: dict, yrs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, b, lay in SETS:
        n0 = len(rows)
        _set(rows, name, b, lay, tp, ls, yrs)
        sub = rows[n0:]
        _row(rows, name, "набор", "все условия У1-S…У3-S, У5-S, У6-R набора %s выполнены" % name, "%d из %d" % (sum(r["passed"] for r in sub), len(sub)), "—", "выведено из строк выше", all(r["passed"] for r in sub))
    return pd.DataFrame(rows).rename(columns={"pair": "set", "candidate": "series"})


def _r(st: pd.DataFrame, h: str, b: str):
    return st[(st["kind"] == "main") & (st["hypothesis"] == "%s|%s" % (h, b))].iloc[0]


def better(st: pd.DataFrame, h: str, b: str) -> bool:
    r = _r(st, h, b)
    return bool(r["delta_pct"] < 0 and r["p_holm_N"] < S.ALPHA and (not need_spa(h, b) or r["p_spa_c"] < S.ALPHA))


def phrase(st: pd.DataFrame) -> bool:
    return better(st, "S-ACT", "S-RCK") and better(st, AC, "S-ACO") and not better(st, AC, "S-ACT")


def _dq(q, b, h=AC) -> float:
    return 100.0 * (q[h] - q[b]) / q[b]


def _two_rows(st: pd.DataFrame) -> list:
    rows = []
    for i, h, b, what in TWO:
        r = _r(st, h, b)
        sp = "; p SPA %.4g" % r["p_spa_c"] if need_spa(h, b) else ""
        rows.append(dict(id=i, condition="Q(%s) − Q(%s): %s; Δ в %% Q(%s), минус — лучше" % (h, b, what, b), value="Δ %+.4f [%+.4f; %+.4f]; p Холма %.4g%s" % (r["delta_pct"], r["lo90"], r["hi90"], r["p_holm_N"], sp),
                         threshold=S.ALPHA, passed=better(st, h, b)))
    return rows


def dec_rows(tbl: pd.DataFrame, g: pd.DataFrame, st: pd.DataFrame, diag: dict) -> pd.DataFrame:
    q = tbl.set_index("series")["qlike"]
    rows = [dict(id=h, condition="QLIKE(S-AC) < QLIKE(%s) на D_M, все даты; Δ в %% QLIKE(%s)" % (b, b), value=_dq(q, b), threshold=0.0, passed=bool(q[AC] < q[b])) for h, b in HYP.items()]
    ri = _r(st, AC, I)
    rows.insert(2, dict(id="H-AC3", condition="I = [Q(S-AC) − Q(S-ACT)] − [Q(S-ACO) − Q(S-RCK)] < 0; Δ в % Q(S-ACT)", value=float(ri["delta_pct"]), threshold=0.0, passed=bool(ri["delta_pct"] < 0)))
    rows.append(dict(id="LVL", condition="DX-LVL: QLIKE(S-AC) < QLIKE(DX-LVL) — выигрыш не объясняется помесячным уровнем; Δ в % QLIKE(DX-LVL)", value=_dq(q, C.LVL), threshold=0.0, passed=bool(q[AC] < q[C.LVL])))
    for name, *_ in SETS:
        s = g[(g["set"] == name) & (g["id"] == "набор")].iloc[0]
        rows.append(dict(id="У " + name, condition="все условия разд. 6.2 " + name + " (печатается, в код не входит)", value=s["value"], threshold="—", passed=bool(s["passed"])))
    for h, b in (("H-AC1", "S-ACT"), ("H-AC2", "S-ACP"), ("H-AC3", I), ("H-AC4", "S-RCK")):
        r = _r(st, AC, b)
        rows.append(dict(id="подтверждение " + h, condition="Δ < 0, p Холма (N = %d) < 0,05%s" % (int(r["n_holm"]), "" if not need_spa(AC, b) else " и p SPA (%s) < 0,05" % r["p_spa_block"]),
                         value="Δ %+.4f; p Холма %.4g; p SPA %.4g" % (r["delta_pct"], r["p_holm_N"], r["p_spa_c"]), threshold=S.ALPHA, passed=better(st, AC, b)))
    rows += _two_rows(st)
    code, text, ans = decide(pd.DataFrame(rows), tbl, st)
    ph = phrase(st)
    rows += [dict(id="AC-DEC", condition="решение пилота AC (разд. 8.4), выведено кодом", value="AC-DEC-" + code, threshold="—", passed=code == "1", text=text),
             dict(id="ответ Ж-271", condition="сохраняется ли польза памяти по активности после рабочих слоёв: «да» только при AC-DEC-1", value=ans, threshold="—", passed=ans == "да", text="%s — AC-DEC-%s: %s" % (ans, code, text)),
             dict(id="фраза Ж-272", condition="better(i) ∧ better(ii) ∧ ¬better(iii-н)", value="есть" if ph else "нет", threshold="—", passed=ph, text=PHRASE if ph else "")]
    shown = [("Δ(S-AC к %s), %%" % b, _dq(q, b)) for b in ("S-ACT", "S-ACP", "S-ACO", "S-RCK", "S-RCD", "X1", "W5-G")] + [("Δ(S-ACT к S-RCK), %", _dq(q, "S-RCK", "S-ACT")), ("Δ(S-ACO к S-RCK), %", _dq(q, "S-RCK", "S-ACO"))] + list(diag.items())
    return pd.concat([pd.DataFrame(rows), pd.DataFrame([dict(id="показ", condition=c, value=v, threshold="—", passed="—") for c, v in shown])], ignore_index=True)


NEXT = {"5": "на реальных данных преимущества нет при пройденном согласованном допуске — следующий шаг: другой источник состояния (не часы оборота) в той же схеме",
        "4": "проверить, что даёт неравномерность часов как таковая (S-AMX при новой процедуре)",
        "3": "калибровка уровня — отдельно от памяти",
        "2": "мощность: n для 0,8 печатается в S_AC_POWER.csv; продолжение — на новом периоде, не на изученной истории",
        "1": "предложение владельцу (класс A); до решения S-RCK — основная база"}


def decide(dec: pd.DataFrame, tbl: pd.DataFrame, st: pd.DataFrame) -> tuple:
    p = dec.set_index("id")["passed"].map(bool)
    q = tbl.set_index("series")["qlike"]
    d1, d2, d3 = _dq(q, "S-ACT"), _dq(q, "S-ACP"), _dq(q, C.LVL)
    if not p["H-AC1"]:
        code, res = "5", "память по активности не лучше календарной при одинаковом обучении после рабочих слоёв (Δ = %s %%)" % num(d1)
    elif not p["H-AC2"]:
        code, res = "4", "не лучше сдвинутой активности: эффект не связан с датами оборота (Δ к S-ACP = %s %%)" % num(d2)
    elif not p["LVL"]:
        code, res = "3", "выигрыш над календарной памятью объясняется помесячным уровнем (Δ к DX-LVL = %s %%)" % num(d3)
    elif not p["подтверждение H-AC1"]:
        code, res = "2", "численно лучше календарной памяти, сдвинутой активности и помесячного уровня; не подтверждено (Δ к S-ACT = %s %%, p Холма %s)" % (num(d1), num(float(_r(st, AC, "S-ACT")["p_holm_N"]), "%.4g"))
    else:
        code, res = "1", "память по активности лучше календарной при одинаковом обучении после рабочих слоёв; подтверждено (Δ = %s %%)" % num(d1)
    ans = {"1": "да", "2": "численно да, не подтверждено"}.get(code, "нет")
    return code, "%s. Следующий шаг: %s. %s" % (res, NEXT[code], OWN), ans
