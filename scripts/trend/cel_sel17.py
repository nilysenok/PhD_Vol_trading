"""Т-009, Л45: правило круга 17 (CEL_KARTOCHKA.md, «Круг 17 — сетка разработки», объявлена 07.12.2026 до счёта) — выход по цели прибыли `tpG`. Остальные правила круга 17 — прежние: веса `wS50` (`cel_sel12.hold_weight`,
капитал делится между бумагами отбора с сигналом, не больше 50 % на бумагу), канал N и полоса p (поля точки), фильтр `mfLe` / `xd` (`cel_sel15`, `cel_sel16`); их подключает `cel_sel16.positions16`.

tpG. Позиция закрывается на баре, где ЗАКРЫТИЕ бара не ниже цены входа × (1 + G) (цена входа — закрытие бара, на котором состояние стало длинным; максимум бара не смотрится); выход исполняется на закрытии этого бара.
  После выхода по цели новый вход — только по новому сигналу: состояние s должно сначала стать не длинным (переворот полосы вниз, выход по каналу), потом снова длинным. Если состояние s на баре выхода уже не длинное,
  новый сигнал — следующий же переход вверх. Выход по самому состоянию (s не длинное) — как раньше. Порядок правил состояния: объединение полосы и канала под фильтром → `xd` → `tpG` | `eo` | `mhH` → множитель
  неполного входа (цена входа берётся по состоянию до множителя). Дни, в которые сработала цель, для таблиц круга — `tp_exit_flags`."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_strat as S  # noqa: E402

njit = S.njit


@njit(cache=True)
def _tp_loop(s, c, g):
    n = len(s)
    out, ex = np.zeros(n), np.zeros(n)
    f, ent, blk = 0.0, 0.0, False
    for t in range(n):
        if f > 0.0:
            if c[t] >= ent * (1.0 + g):
                f, blk, ex[t] = 0.0, s[t] > 0.0, 1.0
            elif s[t] <= 0.0:
                f = 0.0
        elif s[t] <= 0.0:
            blk = False
        elif not blk:
            f, ent = 1.0, c[t]
        out[t] = f
    return out, ex


def tp_state(c, s, g):
    """Состояние под `tpG`: вход по s (цена входа — закрытие бара входа), выход — по s либо когда закрытие c не ниже цены входа × (1 + g); после выхода по цели вход — только по новому сигналу."""
    return _tp_loop(np.asarray(s, float), np.asarray(c, float), float(g))[0]


def tp_exit_flags(c, s, g):
    """Булев ряд: бары, на которых позиция закрыта по цели (закрытие не ниже цены входа × (1 + g))."""
    return _tp_loop(np.asarray(s, float), np.asarray(c, float), float(g))[1] > 0


if __name__ == "__main__":
    c = np.array([10.0, 10.0, 10.9, 11.6, 11.0, 12.0, 12.0, 12.0, 12.0])
    s = np.array([0, 1, 1, 1, 1, 1, 0, 1, 1.0])
    assert list(tp_state(c, s, 0.25)) == [0, 1, 1, 1, 1, 1, 0, 1, 1] and list(tp_state(c, s, 0.1)) == [0, 1, 1, 0, 0, 0, 0, 1, 1]
    assert list(tp_exit_flags(c, s, 0.1)) == [False, False, False, True, False, False, False, False, False]
    print("OK")
