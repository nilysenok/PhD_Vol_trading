"""S-IV-EVAL (`S_IV_SPEC.md`, разд. 7.2, 7.5, 7.6): годы и вклады, срезы, защитные условия (два набора), H-IV1…H-IV3 и решение IV-DEC — чистые функции по таблицам и массивам; ничего не пишут.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Пороги — константы `iv_eval_cfg` (из спецификации), не из результата; выбор по минимуму QLIKE и победы по годам не используются; S-RCK не заменяется без решения владельца (класс A).
Публичное API:
- `COMPS` — пары (ряд, база) таблицы YEARS; `years(tp, ls)`: периоды 2018…2025, 2026 до 27.02, 2026 F, половины h1 (n = 1010) / h2 (n = 1188), вклады c_p (Σ = Δ), плюс строки kind = "slice" (без 2022-02-24, без самого влиятельного дня, Δ_trim K = 22, n среза); `identity_gap`.
- `guard(tp, ls) -> DataFrame`: по набору («к W5-G», «к S-RCK») условия У1-S, У2-S, У3-S, У5-S, У6-R (Δ_trim < 0; слоя X1 у S-IV нет), итог набора.
- `dec_rows(tbl, g, st, diag) -> DataFrame`, `decide(...) -> (код 1…5, текст)`: выведено из строк по разд. 7.5; «подтверждено» — Δ < 0, p Холма N < 0,05, p SPA (а/б/в) < 0,05; IV-DEC-0 (допуск IV-SYN не пройден) — `dec0`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w1_stat as SS
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_yr as AY
from models_v2.s18 import iv_eval_cfg as C
from models_v2.s18 import r_eval_tab as RT
from models_v2.s18.iv_eval_tab import HYP, IV

SETS = (("к W5-G", "W5-G"), ("к S-RCK", "S-RCK"))
COMPS = [(IV, b) for b in C.FAM] + [("S-IVC", "S-RCK"), ("S-IV", "S-IVF"), ("S-IVL", "S-IV")]
identity_gap_cols = ("period", "half")
assert C.KTRIM == RT.KTRIM


def years(tp, ls: dict) -> pd.DataFrame:
    y, tp = AY.years(tp, ls, COMPS), pd.DatetimeIndex(tp)
    n, rows = len(tp), []
    for h, b in COMPS:
        d, lb = ls[h] - ls[b], ls[b]
        top = int(np.argmax(np.abs(d)))
        kd = np.ones(n, bool)
        kd[top] = False
        d22 = tp != pd.Timestamp("2022-02-24")
        for nm, keep in (("no_day 2022-02-24", d22), ("no_top_day %s" % tp[top].date(), kd)):
            rows.append(dict(series=h, base=b, kind="slice", period=nm, n=int(keep.sum()), delta_pct=100.0 * float(d[keep].sum()) / float(lb[keep].sum())))
        rows.append(dict(series=h, base=b, kind="slice", period="trim K=%d" % C.KTRIM, n=n - 2 * C.KTRIM, delta_pct=RT.trim_delta(ls[h], lb, C.KTRIM)))
    return pd.concat([y, pd.DataFrame(rows)], ignore_index=True)


def identity_gap(yrs: pd.DataFrame) -> float:
    p = yrs[(yrs["base"] != "-") & yrs["kind"].isin(identity_gap_cols)]
    return float(max(abs(g["contrib_pct"].sum() - g["delta_total_pct"].iloc[0]) for _, g in p.groupby(["series", "base", "kind"])))


def _row(rows, st, i, cond, v, thr, f, ok) -> None:
    AY._g(rows, IV, st, i, cond, v, thr, f, ok)


def _set(rows, name, b, tp, ls, yrs) -> None:
    w = yrs[(yrs["series"] == IV) & (yrs["base"] == b) & yrs["kind"].isin(identity_gap_cols)].set_index("period")
    for i, p in (("У1-S", AY.H1), ("У2-S", AY.H2), ("У3-S", "2018")):
        v = float(w.at[p, "delta_pct"])
        _row(rows, name, i, "Δ(S-IV к %s) в %s ≤ порога, %%" % (b, p), v, C.THR[i], "константа S_IV_SPEC.md разд. 7.2", v <= C.THR[i])
    best = w[w["kind"] == "period"]["contrib_pct"].idxmin()
    keep = ~SS.period_masks(pd.DatetimeIndex(tp))[best]
    loyo = 100.0 * float((ls[IV] - ls[b])[keep].sum()) / float(ls[b][keep].sum())
    _row(rows, name, "У5-S", "Δ(S-IV к %s) без лучшего для кандидата периода (%s) ≤ 0, %%" % (b, best), loyo, 0.0, "Δ без периода с наименьшим вкладом", loyo <= 0)
    t1 = RT.trim_delta(ls[IV], ls[b], C.KTRIM)
    _row(rows, name, "У6-R", "Δ_trim (K = %d с каждой стороны) < 0 у S-IV к %s, %%" % (C.KTRIM, b), t1, 0.0, "симметричная обрезка, база — оставшиеся даты; слоя X1 у S-IV нет", t1 < 0)


def guard(tp, ls: dict, yrs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, b in SETS:
        n0 = len(rows)
        _set(rows, name, b, tp, ls, yrs)
        sub = rows[n0:]
        _row(rows, name, "набор", "все условия У1-S…У3-S, У5-S, У6-R набора %s выполнены" % name, "%d из %d" % (sum(r["passed"] for r in sub), len(sub)), "—", "выведено из строк выше", all(r["passed"] for r in sub))
    return pd.DataFrame(rows).rename(columns={"pair": "set", "candidate": "series"})


def _fmt(v) -> str:
    return AY._fmt(v)


def _conf(st: pd.DataFrame, b: str) -> tuple:
    r = st[(st["kind"] == "main") & (st["hypothesis"] == "%s|%s" % (IV, b))].iloc[0]
    return r, bool(r["delta_pct"] < 0 and r["p_holm_N"] < S.ALPHA and r["p_spa_c"] < S.ALPHA)


def dec_rows(tbl: pd.DataFrame, g: pd.DataFrame, st: pd.DataFrame, diag: dict) -> pd.DataFrame:
    q = tbl.set_index("series")["qlike"]
    rows = [dict(id=h, condition="QLIKE(S-IV) < QLIKE(%s) на D_M, все даты; Δ в %% QLIKE(%s)" % (b, b), value=100.0 * (q[IV] - q[b]) / q[b], threshold=0.0, passed=bool(q[IV] < q[b])) for h, b in HYP.items()]
    rows.append(dict(id="S-IV против S-IVL", condition="QLIKE(S-IV) ≤ QLIKE(S-IVL) (обратная связь не хуже логарифмической)", value=100.0 * (q[IV] - q["S-IVL"]) / q["S-IVL"], threshold=0.0, passed=bool(q[IV] <= q["S-IVL"])))
    for name, _ in SETS:
        s = g[(g["set"] == name) & (g["id"] == "набор")].iloc[0]
        rows.append(dict(id="У " + name, condition="все условия разд. 7.2 " + name, value=s["value"], threshold="—", passed=bool(s["passed"])))
    for h, b in HYP.items():
        r, ok = _conf(st, b)
        rows.append(dict(id="подтверждение " + h, condition="Δ < 0, p Холма (N = %d) < 0,05 и p SPA (%s) < 0,05" % (int(r["n_holm"]), r["p_spa_block"]), value="Δ %+.4f; p Холма %.4g; p SPA %.4g" % (r["delta_pct"], r["p_holm_N"], r["p_spa_c"]), threshold=S.ALPHA, passed=ok))
    code, text = decide(pd.DataFrame(rows), tbl, st)
    rows.append(dict(id="IV-DEC", condition="решение пилота IV (разд. 7.5), выведено кодом", value="IV-DEC-" + code, threshold="—", passed=code == "1", text=text))
    shown = [("Δ(S-IVC к S-RCK), % — цена закрепления уровня в R", 100.0 * (q["S-IVC"] - q["S-RCK"]) / q["S-RCK"]), ("Δ(S-IV к S-IVF), % — вклад правила выбора", 100.0 * (q[IV] - q["S-IVF"]) / q["S-IVF"]),
             ("Δ(S-IVL к S-IV), % — связь", 100.0 * (q["S-IVL"] - q[IV]) / q[IV])] + [(k, v) for k, v in diag.items()]
    return pd.concat([pd.DataFrame(rows), pd.DataFrame([dict(id="показ", condition=c, value=v, threshold="—", passed="—") for c, v in shown])], ignore_index=True)


def decide(dec: pd.DataFrame, tbl: pd.DataFrame, st: pd.DataFrame) -> tuple:
    p, own = dec.set_index("id")["passed"].map(bool), "S-RCK не заменяется без решения владельца (класс A)."
    h1, h2, h3 = p["H-IV1"], p["H-IV2"], p["H-IV3"]
    q = tbl.set_index("series")["qlike"]
    if not h1:
        return "5", "IV не улучшила S-RCK на D_M (Δ = %s %%); направление не закрыто. %s" % (_fmt(100.0 * (q[IV] - q["S-RCK"]) / q["S-RCK"]), own)
    if not h2:
        return "3", "выигрыш над S-RCK — уровень, а не условный эффект: IV-C не хуже IV (Δ(S-IVC к S-RCK) = %s %% — цена закрепления уровня в R). %s" % (_fmt(100.0 * (q["S-IVC"] - q["S-RCK"]) / q["S-RCK"]), own)
    if not h3:
        return "4", "условный эффект не связан со временем φ: перестановка не хуже (Δ к S-IVP = %s %%). %s" % (_fmt(100.0 * (q[IV] - q["S-IVP"]) / q["S-IVP"]), own)
    bad = ["%s (%s)" % (n, _fmt(dec.set_index("id").loc[n, "value"])) for n in ("У к W5-G", "У к S-RCK", "S-IV против S-IVL") if not p[n]]
    conf = all(_conf(st, b)[1] for b in HYP.values())
    cs = "H-IV1–H-IV3 подтверждены (p Холма N и p SPA < 0,05): предложение владельцу (класс A)" if conf else "H-IV1–H-IV3 не подтверждены (p Холма N ≥ 0,05 или p SPA ≥ 0,05)"
    if not bad:
        return "1", "IV численно улучшила S-RCK условным эффектом сверх калибровки, связанным со временем признаков; обратная связь не хуже логарифмической; %s. S-RCK остаётся кандидатом до решения владельца. %s" % (cs, own)
    return "2", "IV численно лучше S-RCK, IV-C и перестановки; не выполнено: %s; %s. S-IV — сравнительная версия. %s" % ("; ".join(bad), cs, own)


def dec0(syn: str) -> pd.DataFrame:
    """IV-DEC-0: ряды не считались, допуск IV-SYN не пройден — единственная строка таблицы DEC."""
    return pd.DataFrame([dict(id="IV-DEC", condition="допуск IV-SYN (а) или (в) не пройден", value="IV-DEC-0", threshold="—", passed=False, text="IV не запускался: синтетический допуск (а/в) не пройден (%s); решение — владелец" % syn)])
