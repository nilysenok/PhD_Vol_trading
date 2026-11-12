"""S-T-EVAL (Ж-262; `S_T_SPEC.md`, разд. 9.1, 9.2, 9.5): годы и вклады, концентрация, защитные условия (два набора), H-T1, H-T2 и решение T-DEC — чистые функции по таблицам и массивам; ничего не пишут.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Все пороги — константы `t_eval_cfg` (из спецификации), не из результата; выбор по минимуму QLIKE и победы по годам не используются; S-RCK не заменяется без решения владельца (класс A, Ж-259).
Публичное API:
- `COMPS` — пары (ряд, база) таблиц YEARS и CONC; `years`, `conc` (прежние строки + trim / share_top1pct при K = 22 + n_slice), `identity_gap`.
- `guard(yrs, cnc) -> DataFrame`: по набору («к W5-G», «к S-RCK») пять условий У1-S, У2-S, У3-S, У5-S, У6-R, итог набора; У6-R — Δ_trim < 0 у F и у слоя X1_T (к X1 / к X1_R(S-RCK)).
- `dec_rows(tbl, g, st, par) -> DataFrame`, `decide(dec) -> (код 1…4, текст)`: T-DEC-1…4 выведены из строк (T-DEC-0 — C0 ложно, оценка отказана в `t_eval_cfg`); H-T1 — Q(T) < Q(S-RCK), H-T2 — Q(T) < Q(А1)."""
from __future__ import annotations

import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_yr as AY
from models_v2.s18 import r_eval_tab as RT
from models_v2.s18 import t_eval_cfg as C
from models_v2.s18.t_eval_tab import FAM, REF, RCK, T, TL, TP

SETS = (("к W5-G", "W5-G", "X1"), ("к S-RCK", RCK, "X1_R(S-RCK)"))
COMPS = list(FAM) + [(TL, "X1_R(S-RCK)")] + list(REF)
NOTE_G6 = "W.G6 (б) красный — диагностика: δ̂ не восстанавливаются на синтетике; вклад читается контрастами F"
identity_gap = AY.identity_gap
assert C.KTRIM == RT.KTRIM


def years(tp, ls: dict) -> pd.DataFrame:
    return AY.years(tp, ls, COMPS)


def conc(tp, ls: dict) -> pd.DataFrame:
    base = AY.conc(tp, ls, COMPS)
    ex = [dict(series=h, base=b, item=i, key="K=%d" % C.KTRIM, value=f(ls[h], ls[b], C.KTRIM)) for h, b in COMPS for i, f in (("trim", RT.trim_delta), ("share_top1pct", RT.share_top))]
    return pd.concat([base, pd.DataFrame(ex + _n_slices(tp, base))], ignore_index=True)


def _n_slices(tp, base: pd.DataFrame) -> list:
    tp, n, out = pd.DatetimeIndex(tp), len(tp), []
    for h, b in COMPS:
        top_y = int(base[(base["series"] == h) & (base["base"] == b) & (base["item"] == "no_top_year")]["key"].iloc[0])
        cnt = dict(no_day=int((tp != pd.Timestamp("2022-02-24")).sum()), no_year=int((tp.year != 2022).sum()), no_top_day=n - 1, no_top_year=int((tp.year != top_y).sum()), trim=n - 2 * C.KTRIM)
        out += [dict(series=h, base=b, item="n_slice", key=k, value=v) for k, v in cnt.items()]
    return out


def _cv(cnc, h, b, item, key=None) -> float:
    m = (cnc["series"] == h) & (cnc["base"] == b) & (cnc["item"] == item)
    if key is not None:
        m &= cnc["key"] == key
    return float(cnc[m]["value"].iloc[0])


def _row(rows, st, i, cond, v, thr, f, ok) -> None:
    AY._g(rows, T, st, i, cond, v, thr, f, ok)


def _set(rows, name, b, lay, yrs, cnc) -> None:
    w = yrs[(yrs["series"] == T) & (yrs["base"] == b)].set_index("period")
    for i, p in (("У1-S", AY.H1), ("У2-S", AY.H2), ("У3-S", "2018")):
        v = float(w.at[p, "delta_pct"])
        _row(rows, name, i, "Δ(F_T к %s) в %s ≤ порога, %%" % (b, p), v, C.THR[i], "константа S_T_SPEC.md разд. 9.2", v <= C.THR[i])
    best = w[w["kind"] == "period"]["contrib_pct"].idxmin()
    loyo = _cv(cnc, T, b, "loyo", best)
    _row(rows, name, "У5-S", "Δ(F_T к %s) без лучшего для кандидата периода (%s) ≤ 0, %%" % (b, best), loyo, 0.0, "Δ без периода с наименьшим вкладом", loyo <= 0)
    t1, t2 = _cv(cnc, T, b, "trim"), _cv(cnc, TL, lay, "trim")
    _row(rows, name, "У6-R", "Δ_trim (K = %d с каждой стороны) < 0 у F к %s и у слоя X1_T к %s, %%" % (C.KTRIM, b, lay), "F %+.4f; слой %+.4f" % (t1, t2), 0.0, "симметричная обрезка, база — оставшиеся даты", t1 < 0 and t2 < 0)


def guard(yrs: pd.DataFrame, cnc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, b, lay in SETS:
        n0 = len(rows)
        _set(rows, name, b, lay, yrs, cnc)
        sub = rows[n0:]
        _row(rows, name, "набор", "все условия У1-S…У3-S, У5-S, У6-R набора %s выполнены" % name, "%d из %d" % (sum(r["passed"] for r in sub), len(sub)), "—", "выведено из строк выше", all(r["passed"] for r in sub))
    return pd.DataFrame(rows).rename(columns={"pair": "set", "candidate": "series"})


def _fmt(v) -> str:
    return AY._fmt(v)


def _stat(st: pd.DataFrame, h: str, b: str) -> pd.Series:
    return st[(st["kind"] == "main") & (st["hypothesis"] == "%s|%s" % (h, b))].iloc[0]


def _dq(q, h, b) -> float:
    return 100.0 * (q[h] - q[b]) / q[b]


def _conf(r) -> bool:
    return bool(r["delta_pct"] < 0 and r["p_holm_N"] < S.ALPHA and r["p_spa_c"] < S.ALPHA)


def dec_rows(tbl: pd.DataFrame, g: pd.DataFrame, st: pd.DataFrame, par: pd.DataFrame) -> pd.DataFrame:
    q = tbl.set_index("series")["qlike"]
    h1, h2, pr = _stat(st, T, RCK), _stat(st, T, TP), par[par["variant"] == T].set_index(["kind", "item", "key"])["value"]
    rows = [dict(id="H-T1", condition="QLIKE(S-RCKT) < QLIKE(S-RCK) на D_M, все даты; Δ в % QLIKE(S-RCK)", value=_dq(q, T, RCK), threshold=0.0, passed=bool(q[T] < q[RCK])),
            dict(id="H-T2", condition="QLIKE(S-RCKT) < QLIKE(А1 = S-RCKTp); Δ в % QLIKE(А1)", value=_dq(q, T, TP), threshold=0.0, passed=bool(q[T] < q[TP])),
            dict(id="T против А1b", condition="QLIKE(S-RCKT) < QLIKE(А1b = S-RCKTs); Δ в % QLIKE(А1b)", value=_dq(q, T, "S-RCKTs"), threshold=0.0, passed=bool(q[T] < q["S-RCKTs"])),
            dict(id="T против А2", condition="QLIKE(S-RCKT) < QLIKE(А2 = S-RCKT0); Δ в % QLIKE(А2)", value=_dq(q, T, "S-RCKT0"), threshold=0.0, passed=bool(q[T] < q["S-RCKT0"]))]
    for name, *_ in SETS:
        s = g[(g["set"] == name) & (g["id"] == "набор")].iloc[0]
        rows.append(dict(id="У " + name, condition="все условия разд. 9.2 " + name, value=s["value"], threshold="—", passed=bool(s["passed"])))
    for i, r, blk in (("подтверждение H-T1", h1, "а"), ("подтверждение H-T2", h2, "б")):
        rows.append(dict(id=i, condition="Δ < 0, p Холма (N = %d) < 0,05 и p SPA (%s) < 0,05" % (int(r["n_holm"]), blk), value="Δ %+.4f; p Холма %.4g; p SPA %.4g" % (r["delta_pct"], r["p_holm_N"], r["p_spa_c"]), threshold=S.ALPHA, passed=_conf(r)))
    rows += [dict(id="Δ(А3 к S-RCKT)", condition="нужна ли структура: Δ в % QLIKE(S-RCKT); показ, не условие", value=_dq(q, "S-RCDT", T), threshold="—", passed=bool(q["S-RCDT"] < q[T])),
             dict(id="Δ(А2 к S-RCK)", condition="сводится ли к сдвигу уровня: Δ в % QLIKE(S-RCK); показ, не условие", value=_dq(q, "S-RCKT0", RCK), threshold="—", passed=bool(q["S-RCKT0"] < q[RCK])),
             dict(id="доля месяцев δ ≠ 0", condition="S-RCKT: доля активных месяцев с λ* > 0; показ, не условие", value=float(pr[("months", "share_theta_nonzero", "")]), threshold="—", passed=True),
             dict(id="ln(C_T/C_R)", condition="S-RCKT: квантили q01 / q50 / q99 на активных датах; показ, не условие", value="q01 %.6g; q50 %.6g; q99 %.6g" % tuple(float(pr[("lnratio", "q", k)]) for k in ("q01", "q50", "q99")), threshold="—", passed=True),
             dict(id="отметка W.G6 (б)", condition=NOTE_G6, value="параметры δ̂ — диагностика", threshold="—", passed=True)]
    code, text = decide(pd.DataFrame(rows))
    return pd.concat([pd.DataFrame(rows), pd.DataFrame([dict(id="T-DEC", condition="решение N1.6 (разд. 9.5), выведено кодом", value=code, threshold="—", passed=code == "1", text=text + " " + NOTE_G6)])], ignore_index=True)


def decide(dec: pd.DataFrame) -> tuple:
    p, d = dec.set_index("id")["passed"].map(bool), dec.set_index("id")
    t1, t2, conf = p["H-T1"], p["H-T2"], p["подтверждение H-T1"] and p["подтверждение H-T2"]
    if t1 and t2 and p["T против А1b"] and p["T против А2"] and p["У к W5-G"] and p["У к S-RCK"]:
        end = " H-T1 и H-T2 подтверждены: предложение владельцу (класс A) о кандидате; до его решения S-RCK остаётся кандидатом." if conf else " Не подтверждено (p Холма N ≥ 0,05 или p SPA ≥ 0,05); S-RCK остаётся кандидатом."
        return "1", "N1.6 численно улучшил S-RCK, и выигрыш связан с порядком баров (лучше перестановки, сдвига и константы)." + end
    if t1 and t2:
        miss = ["%s (Δ %s %%)" % (k, _fmt(d.loc[k, "value"])) for k in ("T против А1b", "T против А2") if not p[k]] + ["%s (%s)" % (k, _fmt(d.loc[k, "value"])) for k in ("У к W5-G", "У к S-RCK") if not p[k]]
        return "2", "N1.6 численно лучше S-RCK и перестановки; не выполнено: %s; S-RCKT — сравнительная версия, S-RCK остаётся кандидатом." % ", ".join(miss)
    if t1:
        return "3", "выигрыш над S-RCK не связан с порядком баров: перестановка не хуже (Δ к А1 = %s %%); N1.6 по существу — повтор C." % _fmt(d.loc["H-T2", "value"])
    return "4", "N1.6 не улучшил S-RCK на D_M (Δ = %s %%); направление не закрыто (Ж-262)." % _fmt(d.loc["H-T1", "value"])
