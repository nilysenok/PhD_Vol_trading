"""Т-009, Л60: правила круга 28 (CEL_KARTOCHKA.md, «Круг 28 — сетка разработки», объявлена 08.12.2026 до счёта) — только S4, основа S4w: выход по широкой полосе `xmK` (Г58), выход с подтверждением на конце сессии `xc` (Г59).
Всё остальное — как в круге 25 / 27 (`cel_sel25`: пересмотр в первую сессию месяца, ранг `ch126` / `ch126p33`, условие `a63` / `a126`, три места или `top2`, веса `wS50`, сумма весов ≤ 1 — проверка-утверждение
`cel_sel12.check_leverage` в счёте позиций). Состояния бумаг точки с `xm` / `xc` берёт `cel_sel22.states22` отсюда (`states28`); у остальных точек — прежний путь.

Порядок правил состояния: полоса Supertrend (p40, m3) → `xmK` | `xc` (только компонента полосы) → фильтр рынка `mf100e50` на входе → объединение с каналом Дончиана H1 `uDN50` (max) → множитель неполного входа.
xmK. Позиция по полосе: есть, пока полоса (p40, m3) направлена вверх — как у основы; когда она развернулась вниз, позиция сохраняется, пока полоса (p40, mK) на тех же барах направлена вверх; как только полоса
  mK направлена не вверх (и полоса m3 не вверх) — позиции нет; новый вход — только когда полоса m3 вновь направлена вверх (разворот вверх: до этого бара позиции не было). Состояние бара t — по полосам на барах до t включительно.
xc. Выход по развороту полосы (p40, m3) вниз исполняется только на последнем четырёхчасовом баре сессии (бар, за которым в ряду бумаги идёт бар другого дня — расписание, не данные следующей сессии), и только если на нём
  полоса направлена вниз; развороты вниз, отменённые до конца сессии, не исполняются; вход — на любом баре (как у основы). Правило — `cel_sel15.xe_state(…, "xd")`, применённое к полосе, а не к объединению с каналом
  (объединение с каналом — после правила: основа с `xd` на объединении — прежняя точка круга 15 и далее)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_run4 as R4  # noqa: E402
import cel_sel11 as S11  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel14 as S14  # noqa: E402
import cel_sel15 as S15  # noqa: E402
import cel_sel16 as S16  # noqa: E402


def xm_state(up3, up_k):
    """Позиция по полосе под правилом `xmK` (float 0 / 1 по барам): up3 — полоса с множителем 3 вверх, up_k — полоса с множителем K вверх (те же бары). Бар t: полоса 3 вверх — позиция; иначе позиция сохраняется,
    если она была на баре t − 1 и полоса K вверх; иначе нет позиции (вход после выхода — только при полосе 3 вверх)."""
    up3, up_k, out = np.asarray(up3, bool), np.asarray(up_k, bool), np.zeros(len(up3))
    on = False
    for t in range(len(out)):
        on = bool(up3[t] or (on and up_k[t]))
        out[t] = on
    return out


def xc_state(b, s):
    """Позиция по полосе под правилом `xc`: выход только на последнем баре сессии, если на нём полоса не вверх; вход — на любом баре (`cel_sel15.xe_state`, режим `xd`)."""
    return S15.xe_state(b, s, "xd")


def band_rule(b, s, pt):
    """Состояние полосы (0 / 1 по барам) после правила точки: `xmK` (pt.xm = K) | `xc` (pt.xc); у прочих точек — без изменений."""
    if pt.xm:
        return xm_state(np.asarray(s) > 0, S11.band_up(b, pt.a, pt.xm))
    return xc_state(b, s) if pt.xc else np.asarray(s, float)


def states28(mk, pt, cache=None):
    """{бумага: (сигнал bool по барам, множитель веса по барам)} точки круга 28: как `cel_sel16.bar_states16`, но к полосе до фильтра рынка и объединения с каналом применено правило `xmK` | `xc`."""
    out = {}
    for t, s0 in R4.states(mk, pt, cache).items():
        b = mk.bars[pt.tf][t]
        s = band_rule(b, s0, pt)
        ch = S14.donchian_on(mk, pt, t, b).astype(float) if pt.dn else None
        if pt.mf:
            fl = S12.flag_of(mk, pt, pt.mf[0], t)
            s = S11.mf_apply(s, fl, "e")
            ch = None if ch is None else S11.mf_apply(ch, fl, "e")
        s = s if ch is None else np.maximum(s, ch)
        if pt.xe:
            s = S15.xe_state(b, s, pt.xe)
        s = S16.rule_state(b, s, pt)
        m = S12.entry_mult(s, S12.flag_of(mk, pt, pt.e5[0], t), pt.e5[1]) if pt.e5 else np.ones(len(s))
        out[t] = (s > 0, m)
    return out


if __name__ == "__main__":
    u3 = [0, 1, 1, 0, 0, 0, 1, 0, 0]
    uk = [0, 1, 1, 1, 1, 0, 1, 1, 1]
    assert list(xm_state(u3, uk)) == [0, 1, 1, 1, 1, 0, 1, 1, 1] and list(xm_state([0, 0, 0], [1, 1, 1])) == [0, 0, 0]
    print("OK")
