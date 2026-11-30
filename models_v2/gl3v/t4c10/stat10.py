"""Р7-K10, K10-4: правило принятия R1 (а)–(е) цикла 10 и справочные сравнения. R1 — `t4c9.stat9.r1` без изменений (одна методика DM по STAT_CARD: HLN, Бартлетт, лаг h − 1 + ⌈4(T/100)^{2/9}⌉,
одностороннее «ступень лучше»; (е) — по точке: ступень не хуже каждого контроля по М17; (д) ≡ М17 ступени ≤ М17 базы, зёрен нет).
Сравнение `compare` — справочная пара (не R1): М17, преимущество (плюс — alt лучше), p DM по STAT_CARD, SE и MDE в процентах от М17 базы (SE = √(T·lrv) — ошибка разности М17 при длинной дисперсии D_t; MDE = 2,123·SE, как в просмотре;
числа SE/MDE методики STAT_CARD могут отличаться от просмотра `c9_common.dm` (там — среднее по строкам дат), решение они не определяют).
Холм — `common.stats.holm` с m = N цикла (пары без B0 и G, `ladder10.n_comparisons`), по своим строкам (№ 178/215)."""
from __future__ import annotations

import math

import numpy as np

from models_v2.gl3v.common import stats
from models_v2.gl3v.stat import core
from models_v2.gl3v.t4c2 import rule as R
from models_v2.gl3v.t4c9 import stat9 as S

P_MAX = S.P_MAX


def r1_row(fr: dict, ser: dict, name: str, base: str, ctls: tuple, strict: bool, slot: str) -> dict:
    x = S.r1(fr["key"], fr["h"], ser[base], ser[name], {k: ser[k] for k in ctls}, strict)
    x.update(slot=slot, name=name, base=base, h=fr["h"], ctls=list(ctls), accepted=False)
    return x


def compare(key, h: int, base, alt) -> dict:
    """alt против base: М17 обоих, adv (плюс — alt лучше), p DM (STAT_CARD), SE %, MDE %, число дат T."""
    L = R._L(key, {"B": base, "X": alt})
    m = R.m17_dev(L, ["B", "X"], True)
    dm = core.dm_from_d(S.d_series(L, "B", "X"), h)
    se = 100 * math.sqrt(dm["T"] * dm["lrv"]) / float(m["B"]) if dm["lrv"] > 0 else float("nan")
    return dict(m17_base=float(m["B"]), m17_alt=float(m["X"]), adv=float(1 - m["X"] / m["B"]), p_dm=float(dm["p1"]), se_pct=float(se), mde_pct=float(2.123 * se), T=int(dm["T"]))


def holm(ps: dict, n: int) -> dict:
    """{ключ: p} -> {ключ: p Холма при m = n}."""
    keys = list(ps)
    adj = stats.holm(np.asarray([ps[k] for k in keys], float), n)
    return dict(zip(keys, map(float, adj)))
