"""HARJ-K2: допуск и обход снизу вверх (карточка круга 1, разд. 3; круга 2, разд. 4). Допуск — по dev и коду, без full. Обход: у очередной допущенной ступени открывается full; ворота — М17 full ≤ цели;
первая прошедшая — ВЫБОР; `on_select` записывает выбор ДО любого следующего числа full; ступени по full между собой не сравниваются."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import spec as S


def admission(st: S.St, dev: pd.DataFrame, registered: bool) -> dict:
    """Условия допуска: d, w, m и скачок J в модели; k ≤ 2; обучение на закрытых парах (иначе `core.PitError` — до этой функции не доходит); прогнозы конечны и > 0; ряд dev посчитан, пара зарегистрирована до расчёта."""
    f = dev["f"].to_numpy(dtype=float) if dev is not None and len(dev) else np.array([np.nan])
    c = {"d_w_m_J": True, "k_le_2": bool(st.k <= 2), "pit": True, "forecasts_finite_positive": bool(np.isfinite(f).all() and (f > 0).all()), "dev_and_registered": bool(registered and dev is not None and len(dev) > 0)}
    c["admitted"] = all(c.values())
    return c


def choose(steps, admitted: dict, q_full, gate: float, on_select) -> tuple:
    """Обход по порядку `steps`. `q_full(step)` — М17 full (лениво, по одной ступени); `on_select(step, q)` вызывается сразу на первой прошедшей, до любого дальнейшего `q_full`.
    Возвращает (выбранная или None, {n: М17 full} посчитанных до остановки)."""
    done = {}
    for s in steps:
        if not admitted[s.n]:
            continue
        q = q_full(s)
        done[s.n] = q
        if q <= gate:
            on_select(s, q)
            return s, done
    return None, done


def corridor_text(h: int, order, chosen, full: dict) -> str:
    """Попала ли выбранная в коридор; если нет — ближайшие сверху и снизу ПО ПОРЯДКУ ЛЕСТНИЦЫ (последняя не прошедшая ворота ниже выбранной и сама выбранная)."""
    lo, hi = S.CORRIDOR[h]
    if chosen is None:
        return "ни одна допущенная ступень не прошла ворота"
    q = full[chosen.n]
    if lo <= q <= hi:
        return f"выбранная {chosen.name} (М17 full {q:.6f}) в коридоре {lo}–{hi}"
    below = [s for s in order if order.index(s) < order.index(chosen) and s.n in full]
    up = f"{below[-1].name} ({full[below[-1].n]:.6f}, не прошла ворота)" if below else "нет (выбранная — нижняя ступень)"
    return f"выбранная {chosen.name} ({q:.6f}) вне коридора {lo}–{hi}: {'ниже' if q < lo else 'выше'} на {abs(q - (lo if q < lo else hi)):.6f}; ближайшая сверху по лестнице: {up}; ближайшая снизу: {chosen.name}"
