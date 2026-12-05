"""Т-004, Л25: правила круга 7 — ансамбли (CEL_KARTOCHKA.md, «Круг 7»). Только прошлое: отбор месяца — в первую сессию месяца по данным ДО предыдущей сессии включительно (`cel_sel4.before`).

AD (ансамбль окон отбора): для каждого окна набора отбираются N сильнейших за окно (как M круга 4); вес бумаги = среднее по окнам её весов 1/N (отобранная одним окном из двух — половина доли 1/N);
    сумма весов равна 1, пока у всех окон есть история на N бумаг (окно без истории даёт деньги: сумма ≤ 1); позиция = состояние бумаги × вес × 17 (17 — множитель «среднего по 17 бумагам»).
AE (ансамбль параметров под отбором 63): позиция отобранной бумаги = среднее состояний (0 / 1) по наборам параметров × вес 1/N; сделка — вход из нуля СРЕДНЕЙ позиции; комиссия — на |Δ средней
    позиции| × вес (встречные изменения наборов на одном баре гасятся — взаимозачёт; не считать комиссию по каждому набору отдельно).
AG: веса AD (окна E2) × позиция AE (набор параметров P4 / P6): позиция = среднее состояний × вес месяца × 17.
Отбор до усреднения состояний: окно моментума видит только данные до предыдущей сессии, состояния наборов — только прошлое бара (как у базовых точек).
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402

K17 = 17.0


def ad_weights(masks, n):
    """Вес бумаги = среднее по окнам её весов 1/N: masks — булевы векторы отбора по окнам (17 бумаг), n — число бумаг на окно. Сумма весов = 1, если каждое окно отобрало n бумаг."""
    return np.sum([np.asarray(m, float) for m in masks], axis=0) / (len(masks) * n)


def month_weights(mk, wins, n):
    """{ключ месяца: вектор весов 17} — первая сессия месяца, окна `wins`, N сильнейших по каждому окну (данные до предыдущей сессии)."""
    out = {}
    for key, f in SEL4.first_sessions(mk.cal["D"], "M").items():
        out[key] = ad_weights([SEL4.top_mask(SEL4.mom_scores(mk, f, w), n) for w in wins], n)
    return out


def bar_weights(b, sel, j):
    """Вес бумаги j на барах b: вектор месяца бара (месяц без отбора — 0)."""
    u, inv = np.unique(SEL4.period_key(b.day, "M"), return_inverse=True)
    return np.array([float(sel[x][j]) if x in sel else 0.0 for x in u])[inv]


def series7(b, states, wbar):
    """Дневные массивы бумаги: средняя по наборам позиция состояний × вес бара × 17; комиссия — на |Δ средней позиции| (встречные изменения наборов гасятся)."""
    return M.bar_series(b, np.mean(states, axis=0) * wbar * K17)


def set_states(mk, pt, cache=None):
    """Состояния баз (без отбора) по наборам параметров точки: список {бумага: состояние}; кэш общий с базовыми точками (ключ — параметры набора)."""
    return [R4.states(mk, replace(pt, a=a, b=b), cache) for a, b in pt.sets]


def series_of7(mk, pt, cache=None):
    """{бумага: дневные массивы} точки AD, AE, AG."""
    sel = month_weights(mk, pt.wins, pt.o("top"))
    sts = set_states(mk, pt, cache)
    return {t: series7(mk.bars[pt.tf][t], [s[t] for s in sts], bar_weights(mk.bars[pt.tf][t], sel, D.TICKERS.index(t))) for t in sts[0]}
