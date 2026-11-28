"""Оператор S по бумаге (цикл 7, ARH7 1.1, свойство П3, K7-7).

ln A_i(h) = clip(h; min_{T_i} h, max_{T_i} h) − ln mean_{T_i} e^{h}, границы и нормировка — по обучающему пулу T бумаги i (не по пулу бумаг).
Единственный путь применения — `apply_s`: тем же вызовом считаются и ln A на прогнозных строках, и проверка уровня на T
(`level_dev` применяет множитель к строкам T, класс № 205). Формула — как у `proc_r_loss.s_final`, но по бумаге; для одной бумаги совпадает с ним побитно.
Бумага без строк в T — ошибка (ValueError): молчаливое A ≡ 1 было бы скрытой подстановкой (Д4).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from models_v2.gl3v.common.proc_r_loss import lme


@dataclass(frozen=True)
class SBounds:
    """Границы обрезки и ln mean e^h по бумаге (код бумаги -> число)."""
    lo: dict
    hi: dict
    lme: dict


def fit_s(hT, tkT) -> SBounds:
    hT, tkT = np.asarray(hT, float), np.asarray(tkT)
    if len(hT) != len(tkT) or len(hT) == 0 or not np.isfinite(hT).all():
        raise ValueError("fit_s: пустой пул, разные длины или нечисловое h")
    lo, hi, lm = {}, {}, {}
    for u in np.unique(tkT):
        h = hT[tkT == u]
        lo[u], hi[u], lm[u] = float(h.min()), float(h.max()), lme(h)
    return SBounds(lo, hi, lm)


def apply_s(sb: SBounds, h, tk) -> np.ndarray:
    """ln A на строках (h, tk). Единый путь для прогноза и для проверки уровня."""
    h, tk = np.asarray(h, float), np.asarray(tk)
    if len(h) != len(tk):
        raise ValueError("apply_s: длины h и tk не совпадают")
    out = np.empty(len(h))
    for u in np.unique(tk):
        if u not in sb.lo:
            raise ValueError(f"apply_s: у бумаги {u} нет строк в обучающем пуле T")
        k = tk == u
        out[k] = np.clip(h[k], sb.lo[u], sb.hi[u]) - sb.lme[u]
    return out


def level_dev(sb: SBounds, hT, tkT) -> float:
    """max_i |mean_{T_i} A − 1| по ПРИМЕНЁННОМУ множителю: ln A на T берётся тем же `apply_s`, что и на прогнозных строках."""
    tkT = np.asarray(tkT)
    a = np.exp(apply_s(sb, hT, tkT))
    return float(max(abs(a[tkT == u].mean() - 1.0) for u in np.unique(tkT)))


def ln_a(hT, tkT, h, tk) -> np.ndarray:
    """Удобная обёртка: fit_s по T и apply_s на (h, tk)."""
    return apply_s(fit_s(hT, tkT), h, tk)
