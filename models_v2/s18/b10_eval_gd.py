"""S-B10-EVAL-1 (Ж-260; `S_B10_SPEC.md`, разд. 8.1–8.4, 8.7, 9): годы и срезы, концентрация, защита (два набора), H-B10, A-B10, B10-DEC — чистые функции по таблицам и массивам; ничего не пишут.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Пороги — константы `b10_eval_cfg` (из спецификации), не из результата; выбор по минимуму QLIKE и победы по годам не используются; S-RCK не заменяется без решения владельца (класс A).
Публичное API:
- `COMPS`, `years`, `conc` (прежние строки + trim / share_top1pct при K = 22 + n_slice), `identity_gap`; `guard(yrs, cnc)`: по набору («к W5-G», «к S-RCK») У1-S, У2-S, У3-S, У5-S, У6-R и итог набора.
- `read_comp(rep)`: вердикт COMP из `S_B10_COMP.csv` (строка kind = verdict, item = COMP, колонка text) или None («COMP — после EVAL-2»).
- `a_b10(...)` — ответ владельцу (разд. 8.3, по порядку); `dec_rows(tbl, g, st, comp)`, `decide(...)`: B10-DEC выводится из строк (разд. 8.7)."""
from __future__ import annotations

import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_yr as AY
from models_v2.s18 import b10_eval_cfg as C
from models_v2.s18 import r_eval_tab as RT
from models_v2.s18.b10_eval_tab import B, BC, BF, BP, BS, DEC4, FAM, LB, REF, RK

SETS = (("к W5-G", "W5-G", "X1"), ("к S-RCK", RK, "X1_R(S-RCK)"))
COMPS = list(dict.fromkeys(FAM + DEC4 + REF))
COMP_OK = "π и C обучаются, изменение F устойчиво"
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
    AY._g(rows, B, st, i, cond, v, thr, f, ok)


def _set(rows, name, b, lay, yrs, cnc) -> None:
    w = yrs[(yrs["series"] == B) & (yrs["base"] == b)].set_index("period")
    for i, p in (("У1-S", AY.H1), ("У2-S", AY.H2), ("У3-S", "2018")):
        v = float(w.at[p, "delta_pct"])
        _row(rows, name, i, "Δ(F_B10 к %s) в %s ≤ порога, %%" % (b, p), v, C.THR[i], "константа S_B10_SPEC.md разд. 8.4", v <= C.THR[i])
    best = w[w["kind"] == "period"]["contrib_pct"].idxmin()
    loyo = _cv(cnc, B, b, "loyo", best)
    _row(rows, name, "У5-S", "Δ(F_B10 к %s) без лучшего для S-B10 периода (%s) ≤ 0, %%" % (b, best), loyo, 0.0, "Δ без периода с наименьшим вкладом", loyo <= 0)
    t1, t2 = _cv(cnc, B, b, "trim"), _cv(cnc, LB, lay, "trim")
    _row(rows, name, "У6-R", "Δ_trim (K = %d с каждой стороны) < 0 у F к %s и у слоя X1_B10 к %s, %%" % (C.KTRIM, b, lay), "F %+.4f; слой %+.4f" % (t1, t2), 0.0, "симметричная обрезка, база — оставшиеся даты", t1 < 0 and t2 < 0)


def guard(yrs: pd.DataFrame, cnc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, b, lay in SETS:
        n0 = len(rows)
        _set(rows, name, b, lay, yrs, cnc)
        sub = rows[n0:]
        _row(rows, name, "набор", "все условия У1-S…У3-S, У5-S, У6-R набора %s выполнены" % name, "%d из %d" % (sum(r["passed"] for r in sub), len(sub)), "—", "выведено из строк выше", all(r["passed"] for r in sub))
    return pd.DataFrame(rows).rename(columns={"pair": "set", "candidate": "series"})


def read_comp(rep) -> str | None:
    p = rep / "S_B10_COMP.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, comment="#")
    if not {"kind", "item", "text"} <= set(d.columns):
        return None
    r = d[(d["kind"] == "verdict") & (d["item"] == "COMP")]
    return str(r["text"].iloc[0]) if len(r) else None


def read_caveat(rep) -> str | None:
    """Оговорка к вердикту COMP (S_B10_VERIFY, дефект 3): числа — из `S_B10_NULL.csv` (summary, b10, share_nonzero, mean) и `S_B10_COMP.csv` (condition, share_b); None, если таблиц нет."""
    pn, pc = rep / "S_B10_NULL.csv", rep / "S_B10_COMP.csv"
    if not (pn.exists() and pc.exists()):
        return None
    return caveat(pd.read_csv(pn, comment="#"), pd.read_csv(pc, comment="#"))


def caveat(n: pd.DataFrame, c: pd.DataFrame) -> str | None:
    if not ({"kind", "var", "item", "stat", "value"} <= set(n.columns) and {"kind", "item", "value"} <= set(c.columns)):
        return None
    a =n[(n["kind"] == "summary") & (n["var"] == "b10") & (n["item"] == "share_nonzero") & (n["stat"] == "mean")]["value"]
    b = c[(c["kind"] == "condition") & (c["item"] == "share_b")]["value"]
    if not (len(a) and len(b)):
        return None
    return "(вердикт COMP — о прогнозе F; M.G4 красный: идентифицируемость π и C не подтверждена; в нулевой синтетике b ≠ 0 в %.2f месяцев, в данных %.2f)" % (float(a.iloc[0]), float(b.iloc[0]))


def _fmt(v) -> str:
    return AY._fmt(v)


def _stat(st: pd.DataFrame, b: str) -> pd.Series:
    return st[(st["kind"] == "main") & (st["hypothesis"] == "%s|%s" % (B, b))].iloc[0]


def _conf(r: pd.Series) -> bool:
    return bool(r["delta_pct"] < 0 and r["p_holm_N"] < S.ALPHA and r["p_spa_c"] < S.ALPHA)


def a_b10(q: dict, comp: str | None) -> tuple:
    """Ответ A-B10 (разд. 8.3) — по порядку, первый сработавший пункт; код 1…5 или «4-5» (COMP ещё нет)."""
    d = lambda b: 100.0 * (q[B] - q[b]) / q[b]
    bad = ["%s (Δ %s %%)" % (b, _fmt(d(b))) for b in (RK, BP) if not q[B] < q[b]]
    if bad:
        return "1", "нет: совместное не лучше изменения одного компонента (%s)" % "; ".join(bad)
    if q[B] >= q[BC]:
        return "2", "численно лучше одного компонента, но выигрыш не превышает согласования состояния доверия (S-B10C, Δ %s %%)" % _fmt(d(BC))
    if q[B] >= q[BS]:
        return "3", "численно лучше, но не лучше последовательного обучения (π поверх C; S-B10S, Δ %s %%)" % _fmt(d(BS))
    if comp is None:
        return "4-5", "COMP — после EVAL-2: пункты 4–5 пересчитываются в EVAL-2"
    if comp != COMP_OK:
        return "4", "численно лучше, но %s" % comp
    return "5", "да, численно: совместное обучение лучше каждого однокомпонентного, состояния без обучения π и последовательного"


def dec_rows(tbl: pd.DataFrame, g: pd.DataFrame, st: pd.DataFrame, comp: str | None, cav: str | None = None) -> pd.DataFrame:
    q = tbl.set_index("series")["qlike"].to_dict()
    ha, hb, hr = _stat(st, RK), _stat(st, BP), _stat(st, BF)
    ca, cb = _conf(ha), _conf(hb)
    dl = lambda b: 100.0 * (q[B] - q[b]) / q[b]
    rows = [dict(id="H-B10a", condition="QLIKE(S-B10) < QLIKE(S-RCK) на D_M, все даты; Δ в % QLIKE(S-RCK)", value=dl(RK), threshold=0.0, passed=bool(q[B] < q[RK])),
            dict(id="H-B10b", condition="QLIKE(S-B10) < QLIKE(S-B10P) на D_M, все даты; Δ в % QLIKE(S-B10P)", value=dl(BP), threshold=0.0, passed=bool(q[B] < q[BP])),
            dict(id="H-B10", condition="H-B10a и H-B10b", value="%d из 2" % (int(q[B] < q[RK]) + int(q[B] < q[BP])), threshold="—", passed=bool(q[B] < q[RK] and q[B] < q[BP])),
            dict(id="H-B10R", condition="QLIKE(S-B10) < QLIKE(S-B10F) на D_M; Δ в % QLIKE(S-B10F); показ, не условие", value=dl(BF), threshold=0.0, passed=bool(q[B] < q[BF]))]
    for name, *_ in SETS:
        s = g[(g["set"] == name) & (g["id"] == "набор")].iloc[0]
        rows.append(dict(id="У " + name, condition="все условия разд. 8.4 " + name, value=s["value"], threshold="—", passed=bool(s["passed"])))
    for tag, r, c in (("H-B10a", ha, ca), ("H-B10b", hb, cb), ("H-B10R", hr, _conf(hr))):
        rows.append(dict(id="подтверждение " + tag, condition="Δ < 0, p Холма (N = %d) < 0,05 и p SPA < 0,05" % int(r["n_holm"]), value="Δ %+.4f; p Холма %.4g; p SPA %.4g" % (r["delta_pct"], r["p_holm_N"], r["p_spa_c"]), threshold=S.ALPHA, passed=c))
    code_a, text_a = a_b10(q, comp)
    rows += [dict(id="A-B10", condition="ответ на вопрос владельца (разд. 8.3), выведен кодом", value=code_a, threshold="—", passed=code_a == "5", text=text_a),
             dict(id="COMP", condition="вердикт компенсации (разд. 6.3), из S_B10_COMP.csv", value=comp if comp is not None else "COMP — после EVAL-2", threshold="—", passed=comp == COMP_OK)]
    code, text = decide(pd.DataFrame(rows), g, text_a, comp if comp is None or not cav else comp + " " + cav)     # оговорка к COMP — только в тексте решения
    return pd.concat([pd.DataFrame(rows), pd.DataFrame([dict(id="B10-DEC", condition="решение S-B10 (разд. 8.7), выведено кодом", value=code, threshold="—", passed=code == "1", text=text)])], ignore_index=True)


def decide(dec: pd.DataFrame, g: pd.DataFrame, text_a: str, comp: str | None) -> tuple:
    p, d = dec.set_index("id")["passed"].map(bool), dec.set_index("id")
    own = "S-RCK не заменяется без решения владельца (класс A). A-B10: %s. COMP: %s. H-B10R: Δ %s %% (%s)." % (
        text_a, comp if comp is not None else "COMP — после EVAL-2", _fmt(d.loc["H-B10R", "value"]), "подтверждено" if p["подтверждение H-B10R"] else "не подтверждено")
    a, b = bool(p["H-B10a"]), bool(p["H-B10b"])
    if a and b and p["У к W5-G"] and p["У к S-RCK"] and p["подтверждение H-B10a"]:
        return "1", "S-B10 превзошёл S-RCK (H-B10, оба набора, подтверждено над S-RCK). Предложение заменить кандидата идёт владельцу (класс A). До его решения S-RCK остаётся кандидатом. " + own
    if a and b and p["У к W5-G"]:
        return "2", "совместное обучение численно лучше изменения одного компонента; S-RCK остаётся кандидатом-контролем; S-B10 — сравнительная версия (как S-RCD, S-RL1, S-RCKZ). " + own
    if a and b:
        bad = ["%s|%s (%s)" % (r.id, r.set, _fmt(r.value)) for r in g[(g["set"] == "к W5-G") & ~g["passed"].map(bool) & (g["id"] != "набор")].itertuples()]
        return "3", "совместное лучше одного компонента, но S-B10 не проходит защиту к W5-G (%s). %s" % (", ".join(bad), own)
    if a or b:
        w, k = ("S-B10P", "H-B10b") if a else ("S-RCK", "H-B10a")
        return "4", "совместное не лучше %s (Δ %s %%). %s" % (w, _fmt(d.loc[k, "value"]), own)
    return "5", "совместное обучение не улучшило ни один однокомпонентный ряд (Δ к S-RCK %s %%, к S-B10P %s %%). %s" % (_fmt(d.loc["H-B10a", "value"]), _fmt(d.loc["H-B10b", "value"]), own)
