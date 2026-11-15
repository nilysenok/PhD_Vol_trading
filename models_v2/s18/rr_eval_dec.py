"""S-RR-EVAL (`S_RR_SPEC.md` разд. 5.3, 5.4, 6): годы и вклады, срезы, защитные наборы А (к W5-G) и Б (к S-RCK), решение RR-DEC — чистые функции по таблицам и массивам; ничего не пишут.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Пороги — константы `rr_eval_cfg` (из спецификации). Выбор по минимуму QLIKE и победы по годам не используются; S-RCK не заменяется без решения владельца (класс A).
API: `COMPS`; `years(tp, ls, act, tr34)` (периоды 2018…2025, 2026а / 2026F, половины, вклады Σ = Δ; срезы: без 2022-02-24, без самого влиятельного дня, Δ_trim K = 22, активные даты, 34 даты 2022); `identity_gap`;
`guard(tp, ls, yrs)` — У1-S…У3-S, У5-S, У6-R наборов А и Б; `dec_rows(tbl, g, st, chg_text, p1, diag)`; `decide(dec, tbl, st, chg_text) -> (код, текст, ответ)`. Порядок кодов: 0 → 5 → 4 → 3 → 3з → 2 → 1; числа в тексте — из таблиц."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w1_stat as SS
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_yr as AY
from models_v2.s18 import r_eval_tab as RT
from models_v2.s18 import rr_eval_cfg as C
from models_v2.s18.rr_eval_tab import HYP, RRK, _r, better

SETS = (("к W5-G", "W5-G", "X1"), ("к S-RCK", "S-RCK", "X1_R(S-RCK)"))
COMPS = [(RRK, b) for b in C.FAM] + [("S-RRD", "S-RCD"), ("S-RRKl", "S-RCK"), (C.LAYERS[0], C.LAYERS[1])]
GAP_KINDS = ("period", "half")
OWN = "S-RCK не заменяется без решения владельца (класс A)."
TXT = {"0": ("мера по диапазону не менее шумна RV на SBER M10", "пилот не запускается"),
       "5": ("менее шумная цель не лучше медленной калибровки", "шум цели не узкое место R; следующий механизм — из списков `NSR2_HYPOTHESES.md` / `NSR3_CANDIDATES.md`"),
       "4": ("не лучше перестановки той же добавки: выигрыш не связан с шумом своего дня", "эффект — от распределения добавки (регуляризация), а не от точности; отдельно не продолжать"),
       "3": ("дневное снижение шума помогает, но медленная калибровка вредит: итог не лучше S-RCK", "цель RV* без медленной части (ĉ ≡ константа месяца ≡ R по построению) — отдельная строка, если владелец решит"),
       "3з": ("численно лучше S-RRKl, S-RRKp и S-RCK, защита не пройдена", "мощность: n для 0,8 печатается в S_RR_POWER.csv; продолжение — на новом периоде, не на изученной истории"),
       "2": ("численно лучше S-RRKl, S-RRKp и S-RCK; не подтверждено", "мощность: n для 0,8 печатается в S_RR_POWER.csv; продолжение — на новом периоде, не на изученной истории"),
       "1": ("менее шумная цель улучшает R; подтверждено", "предложение владельцу (класс A); до решения S-RCK — основная база")}
ANS = {"1": "да", "2": "численно да, не подтверждено", "3з": "численно да, не подтверждено"}


def years(tp, ls: dict, act, tr34) -> pd.DataFrame:
    y, tp = AY.years(tp, ls, COMPS), pd.DatetimeIndex(tp)
    n, rows = len(tp), []
    for h, b in COMPS:
        d, lb = ls[h] - ls[b], ls[b]
        top = int(np.argmax(np.abs(d)))
        kd = np.ones(n, bool)
        kd[top] = False
        cuts = (("no_day 2022-02-24", tp != pd.Timestamp("2022-02-24")), ("no_top_day %s" % tp[top].date(), kd), ("active d>=" + C.ACTIVE_FROM, np.asarray(act, bool)), ("trunc22_34dates", np.asarray(tr34, bool)))
        rows += [dict(series=h, base=b, kind="slice", period=nm, n=int(k.sum()), delta_pct=100.0 * float(d[k].sum()) / float(lb[k].sum())) for nm, k in cuts]
        rows.append(dict(series=h, base=b, kind="slice", period="trim K=%d" % C.KTRIM, n=n - 2 * C.KTRIM, delta_pct=RT.trim_delta(ls[h], lb, C.KTRIM)))
    return pd.concat([y, pd.DataFrame(rows)], ignore_index=True)


def identity_gap(yrs: pd.DataFrame) -> float:
    p = yrs[(yrs["base"] != "-") & yrs["kind"].isin(GAP_KINDS)]
    return float(max(abs(g["contrib_pct"].sum() - g["delta_total_pct"].iloc[0]) for _, g in p.groupby(["series", "base", "kind"])))


def _row(rows, st, i, cond, v, thr, f, ok) -> None:
    AY._g(rows, RRK, st, i, cond, v, thr, f, ok)


def _set(rows, name, b, lay, tp, ls, yrs) -> None:
    w = yrs[(yrs["series"] == RRK) & (yrs["base"] == b) & yrs["kind"].isin(GAP_KINDS)].set_index("period")
    for i, p in (("У1-S", AY.H1), ("У2-S", AY.H2), ("У3-S", "2018")):
        v = float(w.at[p, "delta_pct"])
        _row(rows, name, i, "Δ(S-RRK к %s) в %s ≤ порога, %%" % (b, p), v, C.THR[i], "константа S_AM_SPEC.md разд. 6.2", v <= C.THR[i])
    best = w[w["kind"] == "period"]["contrib_pct"].idxmin()
    keep = ~SS.period_masks(pd.DatetimeIndex(tp))[best]
    loyo = 100.0 * float((ls[RRK] - ls[b])[keep].sum()) / float(ls[b][keep].sum())
    _row(rows, name, "У5-S", "Δ(S-RRK к %s) без лучшего для кандидата периода (%s) ≤ 0, %%" % (b, best), loyo, 0.0, "Δ без периода с наименьшим вкладом", loyo <= 0)
    t1, t2 = RT.trim_delta(ls[RRK], ls[b], C.KTRIM), RT.trim_delta(ls[C.LAYERS[0]], ls[lay], C.KTRIM)
    _row(rows, name, "У6-R", "Δ_trim (K = %d с каждой стороны) < 0 у F к %s и у слоя X1_R(S-RRK) к %s, %%" % (C.KTRIM, b, lay), "F %+.4f; слой %+.4f" % (t1, t2), 0.0, "симметричная обрезка, база — оставшиеся даты", t1 < 0 and t2 < 0)


def guard(tp, ls: dict, yrs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, b, lay in SETS:
        n0 = len(rows)
        _set(rows, name, b, lay, tp, ls, yrs)
        sub = rows[n0:]
        _row(rows, name, "набор", "все условия У1-S…У3-S, У5-S, У6-R набора %s выполнены" % name, "%d из %d" % (sum(r["passed"] for r in sub), len(sub)), "—", "выведено из строк выше", all(r["passed"] for r in sub))
    return pd.DataFrame(rows).rename(columns={"pair": "set", "candidate": "series"})


def _dq(q, b, h=RRK) -> float:
    return 100.0 * (q[h] - q[b]) / q[b]


def dec_rows(tbl: pd.DataFrame, g: pd.DataFrame, st: pd.DataFrame, chg_text: dict, p1: bool, diag: dict | None = None) -> pd.DataFrame:
    q = tbl.set_index("series")["qlike"]
    rows = [dict(id="П1", condition="предусловие П1 (RR_AUDIT.md разд. 3): шум и персистентность меры по диапазону лучше RV", value="истинно" if p1 else "ложно", threshold="—", passed=bool(p1))]
    rows += [dict(id=h, condition="QLIKE(%s) < QLIKE(%s) на D_M, все даты; Δ в %% QLIKE(%s)" % (a, b, b), value=_dq(q, b, a), threshold=0.0, passed=bool(q[a] < q[b])) for h, (a, b) in HYP.items()]
    for name, *_ in SETS:
        s = g[(g["set"] == name) & (g["id"] == "набор")].iloc[0]
        rows.append(dict(id="У " + name, condition="все условия разд. 5.3 " + name + " (входят в RR-DEC-3з / 2 / 1)", value=s["value"], threshold="—", passed=bool(s["passed"])))
    for h, (a, b) in HYP.items():
        r = _r(st, a, b)
        rows.append(dict(id="подтверждение " + h, condition="Δ < 0, p Холма (N = %d) < 0,05 и p SPA (%s) < 0,05" % (int(r["n_holm"]), r["p_spa_block"]),
                         value="Δ %+.4f; p Холма %.4g; p SPA %.4g" % (r["delta_pct"], r["p_holm_N"], r["p_spa_c"]), threshold=S.ALPHA, passed=better(st, a, b)))
    code, text, ans = decide(pd.DataFrame(rows), tbl, st, chg_text, g)
    rows += [dict(id="RR-DEC", condition="решение пилота RR (разд. 6), выведено кодом", value="RR-DEC-" + code, threshold="—", passed=code == "1", text=text),
             dict(id="ответ Ж-273", condition="улучшает ли менее шумная цель обучения R итог сверх медленной калибровки: «да» только при RR-DEC-1", value=ans, threshold="—", passed=ans == "да", text="%s — RR-DEC-%s: %s" % (ans, code, text)),
             dict(id="H-RR4 (S-RRD к S-RCD)", condition="отдельная строка при любом коде; кодом RR-DEC не управляет", value=chg_text.get("S-RRD|S-RCD", ""), threshold="—", passed=bool(q["S-RRD"] < q["S-RCD"]),
                  text="Δ = %s %%; %s" % (C.num(_dq(q, "S-RCD", "S-RRD")), chg_text.get("S-RRD|S-RCD", ""))),
             dict(id="формулировка 5.5 (S-RRK / S-RRKl)", condition="правило AC_DIAG.md без изменений", value=chg_text.get("S-RRK|S-RRKl", ""), threshold="—", passed="—", text=chg_text.get("S-RRK|S-RRKl", ""))]
    shown = [("Δ(S-RRK к %s), %%" % b, _dq(q, b)) for b in ("S-RRKl", "S-RRKp", "S-RCK", "S-RCD", "X1", "W5-G")] + [("Δ(S-RRKl к S-RCK), %", _dq(q, "S-RCK", "S-RRKl")), ("Δ(S-RRD к S-RCD), %", _dq(q, "S-RCD", "S-RRD"))] + list((diag or {}).items())
    return pd.concat([pd.DataFrame(rows), pd.DataFrame([dict(id="показ", condition=c, value=v, threshold="—", passed="—") for c, v in shown])], ignore_index=True)


def _failed(g: pd.DataFrame) -> str:
    f = g[(g["id"] != "набор") & ~g["passed"].astype(bool)]
    return "%s %s: %s" % (f.iloc[0]["id"], f.iloc[0]["set"], f.iloc[0]["value"]) if len(f) else "—"


def decide(dec: pd.DataFrame, tbl: pd.DataFrame, st: pd.DataFrame, chg_text: dict, g: pd.DataFrame) -> tuple:
    p = dec.set_index("id")["passed"].map(bool)
    q, d1 = tbl.set_index("series")["qlike"], None
    d1 = _dq(q, "S-RRKl")
    guard_ok = bool(p["У к W5-G"] and p["У к S-RCK"])
    if not p["П1"]:
        code = "0"
    elif not p["H-RR1"]:
        code = "5"
    elif not p["H-RR2"]:
        code = "4"
    elif not p["H-RR3"]:
        code = "3"
    elif not guard_ok:
        code = "3з"
    elif not p["подтверждение H-RR1"]:
        code = "2"
    else:
        code = "1"
    res, nxt = TXT[code]
    if code == "5":
        res = "%s (Δ = %s %%); %s" % (res, C.num(d1), chg_text.get("S-RRK|S-RRKl", ""))
    if code == "3з":
        res = "%s (%s)" % (res, _failed(g))
    return code, "%s. Следующий шаг: %s. %s" % (res, nxt, OWN), ANS.get(code, "нет")
