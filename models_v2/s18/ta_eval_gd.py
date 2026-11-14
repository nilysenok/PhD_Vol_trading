"""S-TA-EVAL (`S_TA_SPEC.md`, разд. 6.2, 6.5, 6.6, 6.7): годы и вклады, срезы, защитные условия (два набора), H-TA1…H-TA4, DX-LVL и решение TA-DEC — чистые функции по таблицам и массивам; ничего не пишут.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Пороги — константы `ta_eval_cfg` (из спецификации), не из результата; выбор по минимуму QLIKE и победы по годам не используются; S-RCK не заменяется без решения владельца (класс A).
Публичное API:
- `COMPS` — пары (ряд, база) таблицы YEARS; `years(tp, ls, s)`: периоды 2018…2025, 2026 до 27.02, 2026 F, половины h1 (n = 1010) / h2 (n = 1188), вклады c_p (Σ = Δ), плюс kind = "slice" (без 2022-02-24, без самого влиятельного дня, состояния N и E, Δ_trim K = 22)
  и kind = "top22" (22 даты с наибольшим |вкладом| S-TA к S-RCK); `identity_gap`.
- `guard(tp, ls, yrs) -> DataFrame`: по набору («к W5-G», «к S-RCK») условия У1-S, У2-S, У3-S, У5-S, У6-R (Δ_trim < 0 у F И у слоя X1), итог набора.
- `dec_rows(tbl, g, st, diag) -> DataFrame`, `decide(dec, tbl, st) -> (код 1…5, текст, ответ)`: выведено из строк по разд. 6.6; ответ «да» — только при TA-DEC-1."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w1_stat as SS
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_yr as AY
from models_v2.s18 import r_eval_tab as RT
from models_v2.s18 import ta_eval_cfg as C
from models_v2.s18.ta_eval_tab import HYP, TA

SETS = (("к W5-G", "W5-G", "X1"), ("к S-RCK", "S-RCK", "X1_R(S-RCK)"))
COMPS = [(TA, b) for b in C.FAM] + [(TA, C.LVL), ("X1(S-TA)", "X1_R(S-RCK)"), ("X1(S-TA)", "X1")] + [(h, "S-RCK") for h in ("S-TAC", "S-TAX", "S-TAP")]
GAP_KINDS = ("period", "half")
assert C.KTRIM == RT.KTRIM
OWN = "S-RCK не заменяется без решения владельца (класс A)."


def years(tp, ls: dict, s) -> pd.DataFrame:
    y, tp, s = AY.years(tp, ls, COMPS), pd.DatetimeIndex(tp), np.asarray(s)
    n, rows = len(tp), []
    for h, b in COMPS:
        d, lb = ls[h] - ls[b], ls[b]
        top = int(np.argmax(np.abs(d)))
        kd = np.ones(n, bool)
        kd[top] = False
        cuts = (("no_day 2022-02-24", tp != pd.Timestamp("2022-02-24")), ("no_top_day %s" % tp[top].date(), kd), ("state N (s=0)", s == 0), ("state E (s=1)", s == 1))
        for nm, keep in cuts:
            rows.append(dict(series=h, base=b, kind="slice", period=nm, n=int(keep.sum()), delta_pct=100.0 * float(d[keep].sum()) / float(lb[keep].sum())))
        rows.append(dict(series=h, base=b, kind="slice", period="trim K=%d" % C.KTRIM, n=n - 2 * C.KTRIM, delta_pct=RT.trim_delta(ls[h], lb, C.KTRIM)))
    d, qb = ls[TA] - ls["S-RCK"], float(ls["S-RCK"].mean())
    for i in np.argsort(-np.abs(d), kind="stable")[:22]:
        rows.append(dict(series=TA, base="S-RCK", kind="top22", period=str(tp[i].date()), n=1, contrib_pct=100.0 * float(d[i]) / (n * qb)))
    return pd.concat([y, pd.DataFrame(rows)], ignore_index=True)


def identity_gap(yrs: pd.DataFrame) -> float:
    p = yrs[(yrs["base"] != "-") & yrs["kind"].isin(GAP_KINDS)]
    return float(max(abs(g["contrib_pct"].sum() - g["delta_total_pct"].iloc[0]) for _, g in p.groupby(["series", "base", "kind"])))


def _row(rows, st, i, cond, v, thr, f, ok) -> None:
    AY._g(rows, TA, st, i, cond, v, thr, f, ok)


def _set(rows, name, b, lay, tp, ls, yrs) -> None:
    w = yrs[(yrs["series"] == TA) & (yrs["base"] == b) & yrs["kind"].isin(GAP_KINDS)].set_index("period")
    for i, p in (("У1-S", AY.H1), ("У2-S", AY.H2), ("У3-S", "2018")):
        v = float(w.at[p, "delta_pct"])
        _row(rows, name, i, "Δ(S-TA к %s) в %s ≤ порога, %%" % (b, p), v, C.THR[i], "константа S_RCD_SPEC.md разд. 7.3 (S_TA_SPEC.md разд. 6.2)", v <= C.THR[i])
    best = w[w["kind"] == "period"]["contrib_pct"].idxmin()
    keep = ~SS.period_masks(pd.DatetimeIndex(tp))[best]
    loyo = 100.0 * float((ls[TA] - ls[b])[keep].sum()) / float(ls[b][keep].sum())
    _row(rows, name, "У5-S", "Δ(S-TA к %s) без лучшего для кандидата периода (%s) ≤ 0, %%" % (b, best), loyo, 0.0, "Δ без периода с наименьшим вкладом", loyo <= 0)
    t1, t2 = RT.trim_delta(ls[TA], ls[b], C.KTRIM), RT.trim_delta(ls["X1(S-TA)"], ls[lay], C.KTRIM)
    _row(rows, name, "У6-R", "Δ_trim (K = %d с каждой стороны) < 0 у F к %s и у слоя X1(S-TA) к %s, %%" % (C.KTRIM, b, lay), "F %+.4f; слой %+.4f" % (t1, t2), 0.0, "симметричная обрезка, база — оставшиеся даты", t1 < 0 and t2 < 0)


def guard(tp, ls: dict, yrs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, b, lay in SETS:
        n0 = len(rows)
        _set(rows, name, b, lay, tp, ls, yrs)
        sub = rows[n0:]
        _row(rows, name, "набор", "все условия У1-S…У3-S, У5-S, У6-R набора %s выполнены" % name, "%d из %d" % (sum(r["passed"] for r in sub), len(sub)), "—", "выведено из строк выше", all(r["passed"] for r in sub))
    return pd.DataFrame(rows).rename(columns={"pair": "set", "candidate": "series"})


def _fmt(v) -> str:
    return AY._fmt(v)


def _conf(st: pd.DataFrame, b: str) -> tuple:
    r = st[(st["kind"] == "main") & (st["hypothesis"] == "%s|%s" % (TA, b))].iloc[0]
    return r, bool(r["delta_pct"] < 0 and r["p_holm_N"] < S.ALPHA and r["p_spa_c"] < S.ALPHA)


def _dq(q, b) -> float:
    return 100.0 * (q[TA] - q[b]) / q[b]


def dec_rows(tbl: pd.DataFrame, g: pd.DataFrame, st: pd.DataFrame, diag: dict) -> pd.DataFrame:
    q = tbl.set_index("series")["qlike"]
    rows = [dict(id=h, condition="QLIKE(S-TA) < QLIKE(%s) на D_M, все даты; Δ в %% QLIKE(%s)" % (b, b), value=_dq(q, b), threshold=0.0, passed=bool(q[TA] < q[b])) for h, b in HYP.items()]
    rows.append(dict(id="LVL", condition="DX-LVL: QLIKE(S-TA) < QLIKE(DX-LVL) — выигрыш не объясняется помесячным сдвигом статического уровня доверия; Δ в % QLIKE(DX-LVL)", value=_dq(q, C.LVL), threshold=0.0, passed=bool(q[TA] < q[C.LVL])))
    for name, *_ in SETS:
        s = g[(g["set"] == name) & (g["id"] == "набор")].iloc[0]
        rows.append(dict(id="У " + name, condition="все условия разд. 6.2 " + name, value=s["value"], threshold="—", passed=bool(s["passed"])))
    for h, b in HYP.items():
        r, ok = _conf(st, b)
        rows.append(dict(id="подтверждение " + h, condition="Δ < 0, p Холма (N = %d) < 0,05 и p SPA (%s) < 0,05" % (int(r["n_holm"]), r["p_spa_block"]), value="Δ %+.4f; p Холма %.4g; p SPA %.4g" % (r["delta_pct"], r["p_holm_N"], r["p_spa_c"]), threshold=S.ALPHA, passed=ok))
    code, text, ans = decide(pd.DataFrame(rows), tbl, st)
    rows += [dict(id="TA-DEC", condition="решение пилота TA (разд. 6.6), выведено кодом", value="TA-DEC-" + code, threshold="—", passed=code == "1", text=text),
             dict(id="ответ Ж-269", condition="даёт ли новая скорость обновления доверия дополнительную точность: «да» только при TA-DEC-1", value=ans, threshold="—", passed=ans == "да", text="%s — TA-DEC-%s: %s" % (ans, code, text))]
    shown = [("Δ(S-TA к %s), %%" % b, _dq(q, b)) for b in ("S-TAC", "S-TAX", "S-TAP", "S-RCD", "X1", "W5-G")] + list(diag.items())
    return pd.concat([pd.DataFrame(rows), pd.DataFrame([dict(id="показ", condition=c, value=v, threshold="—", passed="—") for c, v in shown])], ignore_index=True)


def decide(dec: pd.DataFrame, tbl: pd.DataFrame, st: pd.DataFrame) -> tuple:
    p, d = dec.set_index("id")["passed"].map(bool), dec.set_index("id")
    q = tbl.set_index("series")["qlike"]
    if not p["H-TA1"]:
        return "5", "скорость доверия по обороту не улучшила S-RCK на D_M (Δ = %s %%). %s" % (_fmt(_dq(q, "S-RCK")), OWN), "нет"
    if not (p["H-TA2"] and p["H-TA3"] and p["LVL"]):
        why = [t % _fmt(_dq(q, b)) for ok, t, b in ((p["H-TA2"], "не лучше S-TAC, средняя скорость (Δ = %s %%)", "S-TAC"), (p["H-TA3"], "не лучше S-TAX, активность как признак (Δ = %s %%)", "S-TAX"),
                                                    (p["LVL"], "объясняется помесячным уровнем доверия (Δ к DX-LVL = %s %%)", C.LVL)) if not ok]
        return "3", "выигрыш над S-RCK не от зависимости скорости от активности: %s. Ответ — нет, средняя скорость, признак или уровень. %s" % (" / ".join(why), OWN), "нет"
    if not p["H-TA4"]:
        return "4", "эффект не связан с датами оборота: сдвинутая активность не хуже (Δ к S-TAP = %s %%). %s" % (_fmt(_dq(q, "S-TAP")), OWN), "нет"
    bad = ["%s (%s)" % (n, _fmt(d.loc[n, "value"])) for n in ("У к W5-G", "У к S-RCK") if not p[n]]
    conf = all(_conf(st, b)[1] for b in HYP.values())
    cs = "H-TA1–H-TA4 подтверждены (p Холма N и p SPA < 0,05): предложение владельцу (класс A)" if conf else "H-TA1–H-TA4 не подтверждены (p Холма N ≥ 0,05 или p SPA ≥ 0,05)"
    if not bad:
        return "1", "скорость доверия по обороту численно улучшила S-RCK сверх средней скорости, активности как признака, сдвинутой активности и помесячного уровня доверия; %s. До решения владельца S-RCK остаётся кандидатом. %s" % (cs, OWN), "да"
    return "2", "S-TA численно лучше S-RCK и всех контролей; не выполнено: %s; %s. Численно да, защита не пройдена. %s" % ("; ".join(bad), cs, OWN), "нет"
