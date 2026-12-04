"""Метрики правила R2 (карточки H22-*) через существующие функции `common` и `t3/post`; вердикт по условиям (а)–(д) и контролям."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17, stats
from models_v2.gl3v.t3.post import r2_pass

H = 22
YEARS = list(range(2017, 2022))
HALF = 0.5  # эффект контроля должен быть меньше этой доли эффекта ступени


def seeds_ok(gains: list) -> bool:
    """(д): слой лучше на КАЖДОМ зерне (не на одном)."""
    return bool(len(gains) > 0 and all(g > 0 for g in gains))


def metrics(D: pd.DataFrame, series: dict, base: str, cand: str, seed_pairs: tuple = ()) -> dict:
    """R2-метрики cand против base: эффект по М17, годы (пул строк года), бумаги, DM (NW, лаг 21, односторонний), зёрна (база, кандидат)."""
    names = list(dict.fromkeys([base, cand] + [x for p in seed_pairs for x in p]))
    L = evalq.align({n: D[["date", "ticker", "rv"]].assign(f=series[n]) for n in names})
    T = m17.per_ticker(L, names, YEARS)
    q = m17.m17(T)
    by = evalq.by_year(L, [base, cand]).loc[YEARS]
    yg = (1 - by[cand] / by[base]) * 100
    gains = [float(evalq.rel_adv(q[c], q[b])) for b, c in seed_pairs]
    return {"m17_base": float(q[base]), "m17_cand": float(q[cand]), "gain_pct": float(evalq.rel_adv(q[cand], q[base])),
            "years_better": int((yg > 0).sum()), "worst_year_pct": float(yg.min()), "year_gain_pct": [float(v) for v in yg],
            "tickers_better": int((T[cand] < T[base]).sum()), "dm_nw_p1": float(stats.dm(L, base, cand, H)["nw"]["p1"]),
            "seed_gains": gains, "seeds_all_better": seeds_ok(gains) if gains else None}


def conditions(m: dict) -> dict:
    """Пять условий R2 по карточке: (а) эффект ≥ 1 %; (б) ≥ 3 лет и худший ≥ −5 %; (в) ≥ 10 бумаг; (г) p < 0,10; (д) все зёрна."""
    return {"а": m["gain_pct"] >= 1.0, "б": m["years_better"] >= 3 and m["worst_year_pct"] >= -5.0, "в": m["tickers_better"] >= 10,
            "г": m["dm_nw_p1"] < 0.10, "д": None if m["seeds_all_better"] is None else bool(m["seeds_all_better"])}


def r2_ok(m: dict) -> bool:
    """R2 целиком; (д) без зёрен не проверяется. Согласовано с `t3.post.r2_pass` (проверяется)."""
    c = conditions(m)
    ok = all(v is not False for v in c.values())
    if ok != r2_pass(m):
        raise AssertionError("условия карточки расходятся с t3.post.r2_pass")
    return ok


def failed(m: dict) -> str:
    return "".join(f"({k})" for k, v in conditions(m).items() if v is False)


def control_ok(stage_gain: float, ctrl: list, strict_r2: bool = False) -> tuple:
    """Контроли: эффект каждого меньше половины эффекта ступени; при strict_r2 контроль сам не проходит R2 (a–г)."""
    bad = [i for i, c in enumerate(ctrl) if not c["gain_pct"] < HALF * stage_gain]
    if strict_r2:
        bad += [i for i, c in enumerate(ctrl) if r2_pass(dict(c, seeds_all_better=None)) and i not in bad]
    return not bad, bad


def verdict(m: dict, ctrl_ok: bool, tail: str = "") -> tuple:
    """(принята, причина): условия R2 и контроли; причина — по какому условию «нет»."""
    why = []
    if (f := failed(m)):
        why.append("R2 " + f)
    if not ctrl_ok:
        why.append("контроль ≥ половины эффекта")
    return (not why), ("; ".join(why) if why else "все условия карточки выполнены") + tail
