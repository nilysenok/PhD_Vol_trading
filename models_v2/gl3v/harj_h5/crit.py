"""HARJ H5: допуск и правило выбора (карточка, раздел 3). Допуск — по dev и коду, без full. Выбор — первая снизу ДОПУЩЕННАЯ ступень с М17 full ≤ цели (включительно); ступени по full между собой не сравниваются.
`walk` открывает full у очередной допущенной ступени и останавливается на первой прошедшей: выбор записывается (`on_select`) ДО следующего full; full остальных ступеней — справочно, после записи."""
from __future__ import annotations

from typing import Callable

import numpy as np

from . import spec as S

MEMBERS = {"d", "w", "m", "J"}


def members(st: S.Step) -> set:
    """Члены модели по спецификации: наклон у d, w (раздельно или в w + m), m (там же), скачок — столбец J при skachki ≥ 1."""
    out = {"d", "w", "m"} if st.forma in ("lvl", "sqrt", "ln") else set()
    return out | ({"J"} if st.skachki >= 1 else set())


def admission(st: S.Step, pit_bad: list, fr=None) -> list:
    """Причины отказа в допуске (пусто — допущена): члены d, w, m, J; k ≤ 2; закрытые пары (нет замечаний PIT); прогнозы конечны и > 0; ряд dev посчитан."""
    why = []
    if not MEMBERS <= members(st):
        why.append("нет члена из d, w, m, J")
    if st.k > 2:
        why.append(f"переоценка k = {st.k} > 2")
    if pit_bad:
        why.append(f"обучение не на закрытых парах: {pit_bad[0]}")
    if fr is None or not len(fr):
        why.append("ряд dev не посчитан")
    elif not (np.isfinite(fr["f"]).all() and (fr["f"] > 0).all()):
        why.append("прогноз не конечен или ≤ 0")
    return why


def passes(q: float | None) -> bool:
    return q is not None and q <= S.TARGET


def select_first(order: list, admitted: dict, full: dict) -> str | None:
    """Первая снизу допущенная ступень (по порядку `order`) с М17 full ≤ цели; None — нет."""
    return next((n for n in order if admitted.get(n) and passes(full.get(n))), None)


def walk(steps: list, admitted: dict, full_of: Callable, on_select: Callable) -> tuple:
    """Обход снизу вверх: full — только у допущенных, по одному; на первой прошедшей ворота `on_select(step, q)` вызывается СРАЗУ, обход останавливается.
    Возвращает (выбранная ступень | None, {n: М17 full} открытых до выбора)."""
    full = {}
    for st in steps:
        if not admitted[st.n]:
            continue
        full[st.n] = full_of(st)
        if passes(full[st.n]):
            on_select(st, full[st.n])
            return st, full
    return None, full


def verify_selection(order: list, admitted: dict, full: dict, chosen: str | None) -> list:
    """Для `--check`: записанный выбор равен первой прошедшей снизу допущенной (и ни одна ступень ниже неё не прошла)."""
    want = select_first(order, admitted, full)
    if chosen != want:
        return [f"выбор {chosen!r} ≠ первой снизу прошедшей ворота {want!r}"]
    return []


def neighbours(order: list, full: dict, admitted: dict) -> dict:
    """Ближайшие к коридору ступени: сверху (М17 > верхней границы, наименьшая из них) и снизу (М17 < нижней границы, наибольшая); по числам full после выбора, на выбор не влияет."""
    lo, hi = S.CORRIDOR
    have = [(n, full[n]) for n in order if full.get(n) is not None]
    above = min(((n, q) for n, q in have if q > hi), key=lambda x: x[1], default=None)
    below = max(((n, q) for n, q in have if q < lo), key=lambda x: x[1], default=None)
    inside = [(n, q) for n, q in have if lo <= q <= hi]
    return {"above": above, "below": below, "inside": inside}
