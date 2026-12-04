"""HARJ-H1: допуск и обход снизу вверх (карточка, разд. 3). Допуск — по dev и коду, без full. Обход: для очередной допущенной ступени открывается full; ворота — М17 full ≤ цели;
первая прошедшая — выбор; выбор записывается (`on_select`) ДО любого следующего числа full; ступени между собой по full не сравниваются."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import spec as S


def admission(step: S.Step, dev: pd.DataFrame, registered: bool, pit_ok: bool) -> dict:
    """Условия допуска карточки (разд. 3): 1 — в модели d, w, m и J; 2 — k ≤ 2; 3 — обучение только по закрытым парам (PIT-защита якорей не сработала);
    4 — все прогнозы конечные и положительные (у 1а/1б — после фильтра); 5 — ряд dev посчитан, пара (id, h) внесена в реестр до открытия full."""
    f = dev["f"].to_numpy(dtype=float) if dev is not None and len(dev) else np.array([np.nan])
    c = {"d_w_m_J": bool(step.has_hj), "k_le_2": bool(step.k <= 2), "pit": bool(pit_ok), "forecasts_finite_positive": bool(np.isfinite(f).all() and (f > 0).all()),
         "dev_and_registered": bool(registered and dev is not None and len(dev) > 0)}
    c["admitted"] = all(c.values())
    return c


def walk(steps: list, full_of, gate: float, on_select, is_admitted) -> tuple:
    """Обход по порядку `steps`. `full_of(step)` — М17 full (вызывается лениво, по одной ступени); `on_select(step, q)` вызывается сразу при первой прошедшей ступени,
    до любого дальнейшего вызова `full_of`. Возвращает (выбранная или None, {n: М17 full} посчитанных до остановки)."""
    done = {}
    for s in steps:
        if not is_admitted(s):
            continue
        q = full_of(s)
        done[s.n] = q
        if q <= gate:
            on_select(s, q)
            return s, done
    return None, done


def corridor_note(chosen: S.Step | None, q: float | None, full: dict, steps: tuple = S.STEPS) -> str:
    """Попала ли выбранная в коридор; если нет — ближайшие сверху и снизу по М17 full (справочно, ступени по full между собой на выбор не влияют) и что мешает."""
    lo, hi = S.CORRIDOR
    if chosen is not None and lo <= q <= hi:
        return f"выбранная {chosen.name} (М17 full {q:.6f}) в коридоре {lo}–{hi}"
    other = {n: v for n, v in full.items() if chosen is None or n != chosen.n}
    above = sorted((v, n) for n, v in other.items() if v > hi)
    below = sorted(((v, n) for n, v in other.items() if v < lo), reverse=True)
    near_up = f"{S.BY_N[above[0][1]].name} ({above[0][0]:.6f})" if above else "нет"
    near_dn = f"{S.BY_N[below[0][1]].name} ({below[0][0]:.6f})" if below else "нет"
    who = f"{chosen.name} ({q:.6f})" if chosen is not None else "ступени, проходящей цель, нет"
    return f"выбранная {who} вне коридора {lo}–{hi}; ближайшая сверху: {near_up}; ближайшая снизу: {near_dn}"
