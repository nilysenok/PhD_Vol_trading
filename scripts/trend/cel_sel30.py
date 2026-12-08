"""Т-009, Л62: правила круга 30 (CEL_KARTOCHKA.md, «Круг 30 — сетка разработки», объявлена 09.12.2026 до счёта) — только S4, основа S4w: условие допуска `maW` (Г64). Основы сигнала ZA и одно место ZC (Г63, Г65)
отдельного кода не требуют: ZA — состояние основы (`cel_sel22.states22`; у основ `aDN` — `cel_sel23.and_states`) и хвост S4w (ранг `ch126`, условие `a63`, веса `wS50`); ZC — `top1wNu` (`cel_sel12.hold_weight`: вес 1 при
сигнале, множитель неполного входа основы сохраняется; сумма весов ≤ 1 — `cel_sel12.check_leverage` в счёте позиций).
Только прошлое: условие и ранг — по данным ДО первой сессии периода пересмотра (`cel_sel4.before`).

maW. На пересмотре f (первая сессия месяца): закрытие последней сессии строго раньше f больше среднего дневных закрытий за W сессий по неё включительно (последняя сессия и W − 1 перед ней); истории короче W
  сессий (или нет бумаги) — условие не выполнено. Бумага должна пройти и `a63` (доходность за 63 сессии выше накопленной ставки), и `maW`; место не заменяется (как у `a63`: места — первые n по рангу, затем
  отсев по условиям; освободившееся место остаётся пустым). Второе прочтение (не строго больше; средняя по скорректированным ценам) — не считалось."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402


def ma_ok(mk, f, w):
    """bool по 17 бумагам на пересмотре f: закрытие последней сессии до f > среднего закрытий за w сессий по неё включительно; история короче w сессий или нет бумаги — False."""
    out = np.zeros(M.NT, bool)
    for j, t in enumerate(D.TICKERS):
        b = mk.bars["D"].get(t)
        if b is None:
            continue
        i = SEL4.before(b.days, f)
        if i >= w - 1:
            out[j] = bool(b.c[i] > np.mean(b.c[i - w + 1:i + 1]))
    return out


if __name__ == "__main__":
    from types import SimpleNamespace as NS
    days = np.arange("2020-01-01", "2020-01-11", dtype="datetime64[D]")
    c = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 5.0])
    mk = NS(bars={"D": {D.TICKERS[0]: NS(days=days, c=c)}})
    assert ma_ok(mk, np.datetime64("2020-01-11"), 5)[0] and not ma_ok(mk, np.datetime64("2020-01-11"), 11)[0] and not ma_ok(mk, np.datetime64("2020-01-10"), 5)[0] and ma_ok(mk, np.datetime64("2020-01-11"), 5).sum() == 1
    print("OK")
