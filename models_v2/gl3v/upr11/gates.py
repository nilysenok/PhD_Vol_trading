"""UPR11: ворота ступени и правило выбора (толкование (138)) — чистые функции, числа читаются из кадров и мер. Выбор — только по dev; full — ворота выбранной, не критерий выбора.

(1) потеря М17 dev против базы ≤ LOSS_MAX_PCT (точечная оценка); (3) реальное сокращение (43): хотя бы одна мера меньше не менее чем на MIN_CUT_PCT, ни одна не растёт больше чем на GROW_TOL_PCT;
(2) М17 full кандидата ≤ цели — проверяется только у ступени, до которой дошёл выбор. Выбор: наименьшие «оценки за dev» (параметры × переоценки), при равенстве — меньшая М17 dev.
"""
from __future__ import annotations

from . import spec as S


def gate_loss(loss_pct: float) -> bool:
    """Ворота (1)."""
    return bool(loss_pct <= S.LOSS_MAX_PCT)


def full_ok(m17_full: float, target: float) -> bool:
    """Ворота (2): М17 full кандидата не выше цели."""
    return bool(m17_full <= target)


def cuts_pct(new: dict, old: dict) -> dict:
    """Сокращение мер, % (положительное — меньше), по мерам (43) из `S.MEASURES`."""
    return {m: 100.0 * (1.0 - new[m] / old[m]) for m in S.MEASURES if old[m]}


def real_cut(cuts: dict) -> bool:
    """Ворота (3)."""
    return bool(cuts) and max(cuts.values()) >= S.MIN_CUT_PCT and min(cuts.values()) >= -S.GROW_TOL_PCT


def verdict_dev(loss_pct: float, cuts: dict) -> dict:
    """Решение на dev по воротам (1) и (3); список причин отказа пуст — ступень допущена к выбору."""
    why = []
    if not gate_loss(loss_pct):
        why.append(f"(1) потеря {loss_pct:+.2f} % > {S.LOSS_MAX_PCT} %")
    if not real_cut(cuts):
        why.append(f"(3) нет реального сокращения сложности (≥ {S.MIN_CUT_PCT:.0f} % по одной мере, рост других ≤ {S.GROW_TOL_PCT:.0f} %)")
    return {"passed": not why, "why": why}


def rank_key(c: dict) -> tuple:
    """Ключ выбора среди допущенных: (оценки за dev, М17 dev). Поля full в ключ не входят."""
    return (c["cx"]["estimates"], c["m17_dev"])


def choose(cands: list, full_of, target: float) -> dict:
    """Выбор: допущенные на dev (verdict_dev.passed) по `rank_key`; у первой в порядке выбора считается full (`full_of(c)` -> М17 full), ворота (2) — принять или перейти к следующей.
    Возвращает {"winner": id | None, "tried": [{"id", "m17_full", "ok"}]}. full считается только до первой принятой."""
    order = sorted((c for c in cands if c["verdict"]["passed"]), key=rank_key)
    tried = []
    for c in order:
        m = float(full_of(c))
        ok = full_ok(m, target)
        tried.append({"id": c["id"], "m17_full": m, "ok": ok})
        if ok:
            return {"winner": c["id"], "tried": tried}
    return {"winner": None, "tried": tried}
