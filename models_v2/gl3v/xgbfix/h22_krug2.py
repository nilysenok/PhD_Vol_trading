"""Лист H22, круг 2 (04.12, замечания свежего аналитика `docs/plany/xgb/cikly/K2_h22.md`): таблицы П9, П10 и дополнение к П8. Дополнение, записано после счёта, на вердикт по правилам не влияет.

П9 — цель 1,100 в единицах D1 (печатное D1 исходной спецификации 1,127; цель — 1,100): L6 и исходная спецификация (печатный ряд `xgboost_h22_annual.parquet`, строки ≥ 2026 не читаются)
рядом: точка, зёрна, без каждой бумаги, без каждого года, бутстрап D1* (поток П4). П10 — L6 против исходной на общих строках: Δ, знак без каждой бумаги и года, доля выборок
«не лучше», DM проекта. P8_CELI — определение цели и даты, накрывающие 24.02.2022 (`h22_cover`). Определения метрик — `h22_core` (одно определение, Д7); П1–П8 и вердикт не меняются.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import evalq
from . import h22_boot as B
from . import h22_core as C
from . import h22_cover as V
from . import h22_d1 as D1
from . import h22_data as D
from . import h22_pair as PR
from . import spec_calc as SC
from . import spec_series as SS

STATUS = V.STATUS
SPEC_A, SPEC_B = D.VERSIONS["L6"][0], "печатный ряд xgboost_h22_annual"
MEASURES = (("m17", "m17_without"), ("d1", "d1_without"))


def swap(Lp: pd.DataFrame) -> pd.DataFrame:
    """Панель пары, где ряд b стоит на месте a (функции листа считают столбец `a`)."""
    return Lp.assign(a=Lp["b"])


def inputs(ctx: dict) -> dict:
    """Входы круга 2: кадры L6, печатный ряд, панель пары, таблицы потерь. Строки L6, исходной и пары обязаны совпасть (иначе отказ)."""
    fr, orig = D.frames_of("L6"), SS.printed("xgboost", D.H)
    Lp, Lo, L6 = SC.pair_L(fr, orig), SC.own_L(orig), ctx["L6"]["osn"]
    k = lambda L: L[["date", "ticker"]].reset_index(drop=True)  # noqa: E731
    if not (k(L6).equals(k(Lo)) and k(L6).equals(k(Lp))):
        raise ValueError("строки L6, исходной и общие не совпадают: П9 и П10 считаются на одном наборе строк")
    w = {SPEC_A: {"osn": L6, "strict": ctx["L6"]["strict"]}, SPEC_B: {"osn": Lo, "strict": D.restrict(Lo, D.strict_keys(orig[0]))}}
    return {"Lp": Lp, "w": w, "ycheck": SC.y_check(fr, orig), "a_vs_table": float(np.abs(Lp["a"].to_numpy() - L6["a"].to_numpy()).max())}


def tochka(w: dict) -> pd.DataFrame:
    """P9_TOCHKA: М17 и D1 точки в основном и строгом окнах (L6 и исходная)."""
    rows = [{"spec": s, "window": win, "n_rows": len(L), "m17": C.m17_of(L), "d1": C.d1_of(L), "goal": C.GOAL, "m17_ok": C.m17_of(L) <= C.GOAL, "d1_ok": C.d1_of(L) <= C.GOAL}
            for s, ws in w.items() for win, L in ws.items()]
    return pd.DataFrame(rows).assign(status=STATUS)


def zerna(ctx: dict) -> pd.DataFrame:
    """P9_ZERNA: М17 и D1 каждого зерна L6 (потери зерна, КЛ0) в основном и строгом окнах."""
    rows = [{"seed": s, "window": win, "m17": C.m17_of(L), "d1": C.d1_of(L), "d1_ok": C.d1_of(L) <= C.GOAL} for s, (a, b) in ctx["seeds"].items() for win, L in (("osn", a), ("strict", b))]
    return pd.DataFrame(rows).assign(status=STATUS)


def srezy(Lp: pd.DataFrame) -> pd.DataFrame:
    """P9_SREZY: М17 и D1 без каждой бумаги и без каждого года (L6 и исходная)."""
    t = pd.concat([D1.slices(L).assign(spec=s) for s, L in ((SPEC_A, Lp), (SPEC_B, swap(Lp)))], ignore_index=True)
    return t[["spec", "kind", "key", "m17", "d1"]].assign(status=STATUS)


def svodka(sl: pd.DataFrame) -> pd.DataFrame:
    """P9_SVODKA: по срезам — сколько значений ≤ цели (только «без бумаги»; для лет порога нет), минимум и максимум с ключом."""
    rows = []
    for (spec, kind), g in sl.groupby(["spec", "kind"], sort=False):
        for q in ("m17", "d1"):
            v = g.set_index("key")[q]
            rows.append({"spec": spec, "kind": kind, "quantity": q, "n": len(v), "n_ok": int((v <= C.GOAL).sum()) if kind == "without_ticker" else None,
                         "min": float(v.min()), "min_key": v.idxmin(), "max": float(v.max()), "max_key": v.idxmax()})
    return pd.DataFrame(rows).astype({"n_ok": "Int64"}).assign(status=STATUS)


def butstrap(w: dict, st: dict) -> pd.DataFrame:
    """P9_BUTSTRAP: доля М17* и D1* ≥ цели (блок 44, B = 9999, seed 2811 — поток П4), процентили и точка, при которой доля ≤ порога П4 (`needed_point`)."""
    rows = []
    for spec, (km, kd) in ((SPEC_A, ("m17_a", "d1_a")), (SPEC_B, ("m17_b", "d1_b"))):
        L = w[spec]["osn"]
        for stat, key, point in (("М17*", km, C.m17_of(L)), ("D1*", kd, C.d1_of(L))):
            s, need = B.summary(st[key]), PR.needed_point(st[key], point)
            rows.append({"spec": spec, "stat": stat, "window": "osn", "block": B.BLOCK_MAIN, "B": s["B"], "seed": B.SEED, "goal": C.GOAL, "point": point, "share_ge": s["share_ge"],
                         "n_invalid": s["n_invalid"], "p05": s["p05"], "p50": s["p50"], "p95": s["p95"], "max_share": B.MAX_SHARE, "needed_point": need,
                         "needed_vs_goal_pct": 100.0 * (need / C.GOAL - 1.0)})
    return pd.DataFrame(rows).assign(status=STATUS)


def p10_srezy(Lp: pd.DataFrame) -> pd.DataFrame:
    """P10_SREZY: L6 (a) и исходная (b) и Δ, % = 100·(a/b − 1): без каждой бумаги и года (М17, D1), потеря бумаги и годовая потеря пулом на своих строках."""
    sa, sb = D1.slices(Lp).set_index(["kind", "key"]), D1.slices(swap(Lp)).set_index(["kind", "key"])
    rows = [{"kind": kind, "measure": f"{q}_without", "key": key, "a": float(sa.loc[(kind, key), q]), "b": float(sb.loc[(kind, key), q])} for kind, key in sa.index for q in ("m17", "d1")]
    qa, qb, yr = C.q_ticker(Lp), C.q_ticker(swap(Lp)), evalq.by_year(Lp, ["a", "b"])
    rows += [{"kind": "ticker", "measure": "ticker_mean_loss", "key": t, "a": float(qa[t]), "b": float(qb[t])} for t in qa.index]
    rows += [{"kind": "year", "measure": "year_pooled_loss", "key": str(y), "a": float(yr.loc[y, "a"]), "b": float(yr.loc[y, "b"])} for y in yr.index]
    t = pd.DataFrame(rows)
    return t.assign(delta_pct=PR.delta_pct(t["a"], t["b"]), status=STATUS)


def p10_butstrap(st: dict) -> pd.DataFrame:
    """P10_BUTSTRAP: доля выборок, где потеря L6 не ниже потери исходной (М17* и D1*), и процентили Δ*, %."""
    rows = [{"stat": s, "block": B.BLOCK_MAIN, "seed": B.SEED} | PR.delta_summary(st[f"{k}_a"], st[f"{k}_b"]) for s, k in (("М17*", "m17"), ("D1*", "d1"))]
    return pd.DataFrame(rows).assign(status=STATUS)


def p10_dm(Lp: pd.DataFrame) -> pd.DataFrame:
    """P10_DM: DM проекта (`stat.core.dm_m17` через `spec_calc.dm_row`): статистика HLN, p односторонний (L6 лучше), обратный и двусторонний; без поправки на множественность."""
    r = SC.dm_row(Lp, D.H, C.YEARS)
    return pd.DataFrame([{"window": "full", "n_rows": r["n_rows"], "T": r["T"], "lag": r["lag"], "m17_a": r["m17_x"], "m17_b": r["m17_base"], "delta_pct": r["rel_pct"],
                          "dm_hln": r["dm_hln"], "p_one": r["p_one"], "p_rev": r["p_rev"], "p_two": r["p_two"]}]).assign(status=STATUS)


def p10_svodka(inp: dict, t: pd.DataFrame, tp: pd.DataFrame) -> pd.DataFrame:
    """P10_SVODKA: строки и цель на общих строках, Δ точки, сколько Δ отрицательны (без бумаги, без года, на своих строках бумаги и года), требуемое снижение до цели."""
    y, a, b = inp["ycheck"], tp[tp["spec"] == SPEC_A].set_index("window").loc["osn"], tp[tp["spec"] == SPEC_B].set_index("window").loc["osn"]
    neg = lambda kind, m: (int((t[(t["kind"] == kind) & (t["measure"] == m)]["delta_pct"] < 0).sum()), int(((t["kind"] == kind) & (t["measure"] == m)).sum()))  # noqa: E731
    rows = [("n_rows_common", y["n_common"], "строк на общих ключах (до фильтра rv > 0)"), ("n_rows_window", int(a["n_rows"]), "строк окна: L6, исходная и пара совпадают по ключам"),
            ("y_share_equal", y["share_equal"], "доля совпадений цели побитно"), ("y_max_abs", y["max_abs"], "максимум |rv L6 − rv исходной|"), ("y_max_rel", y["max_rel"], "максимум относительного расхождения цели"),
            ("a_vs_table_max_abs", inp["a_vs_table"], "максимум |потеря a пары − потеря L6 таблицы П1|"),
            ("delta_m17_pct", float(PR.delta_pct(a["m17"], b["m17"])), "100·(М17 L6 / М17 исходной − 1)"), ("delta_d1_pct", float(PR.delta_pct(a["d1"], b["d1"])), "100·(D1 L6 / D1 исходной − 1)"),
            ("goal_over_d1_orig_pct", 100.0 * (C.GOAL / float(b["d1"]) - 1.0), "100·(цель / D1 исходной − 1): снижение печатного D1 до цели")]
    for kind, m, name in (("without_ticker", "m17_without", "tick_m17"), ("without_ticker", "d1_without", "tick_d1"), ("without_year", "m17_without", "year_m17"), ("without_year", "d1_without", "year_d1"),
                          ("ticker", "ticker_mean_loss", "tick_own"), ("year", "year_pooled_loss", "year_own")):
        k, n = neg(kind, m)
        rows += [(f"n_negative_{name}", k, f"из {n}: Δ < 0 ({kind}, {m})"), (f"n_{name}", n, "")]
    return pd.DataFrame(rows, columns=["item", "value", "note"]).assign(status=STATUS)


def build(ctx: dict) -> dict:
    """Все таблицы круга 2: имя -> DataFrame (бутстрап детерминирован: тот же поток, что П4)."""
    inp = inputs(ctx)
    Lp, w = inp["Lp"], inp["w"]
    st = PR.stars(Lp)
    sl, tp = srezy(Lp), tochka(w)
    t10 = p10_srezy(Lp)
    return {"P9_TOCHKA": tp, "P9_ZERNA": zerna(ctx), "P9_SREZY": sl, "P9_SVODKA": svodka(sl), "P9_BUTSTRAP": butstrap(w, st),
            "P10_SVODKA": p10_svodka(inp, t10, tp), "P10_SREZY": t10, "P10_BUTSTRAP": p10_butstrap(st), "P10_DM": p10_dm(Lp),
            "P8_CELI": V.build(ctx["L6"]["osn"], ctx["frame0"], V.load_panel())}
