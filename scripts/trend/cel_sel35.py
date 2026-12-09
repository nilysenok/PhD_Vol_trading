"""Т-009, Л68: правила круга 35 (CEL_KARTOCHKA.md, «Круг 35 — сетка разработки», объявлена 09.12.2026 до счёта) — только S4. Остальное — прежнее: три места по рангу `cel_sel25` (`a63`, веса `wS50`), пересмотр в первую
сессию месяца. Плеча нет: сумма весов на любом баре ≤ 1 (`cel_sel12.check_leverage` в счёте позиций). Только прошлое: состояние на баре — по данным до этого бара включительно (бар i + 1 не читается); позиция бара —
после его закрытия, исполнение — как у основы (первым баром после); ранг — по данным ДО первой сессии периода (последняя завершённая сессия строго раньше).

bx (Г78, EA). Точка — S4r (`rs`, полоса отношения на дневных барах, канал цены, соединение `hDN`). Признак рынка — тот же, что у `mf100e50` (`cel_sel12.flag_of`: закрытие IMOEX последней завершённой сессии ниже
  (−1) или выше (+1) средней закрытий за 100 сессий по неё включительно; 0 — средняя не определена или равенство). Состояние полосы отношения на баре дня d (позиция действует с бара d + 1, то есть на барах сессии d + 1 — по закрытию
  индекса сессии d, как у прочих дневных основ) принудительно НЕ длинное, если флаг дня d равен −1 (индекс строго ниже средней), для входа и для удержания; далее — `hDN` с каналом цены, `xd`, правило состояния и множитель
  неполного входа `mf100e50` (он по-прежнему смотрит на флаг на баре входа: уменьшает вес входа вдвое при индексе ниже средней, но не гасит полосу — `bx` гасит её на каждом баре, а не только при входе).
rsaP (Г79, EB). Точка — S4x без канала Дончиана: полоса цены (H4 p40 m3, без `mf`: фильтр рынка — только множитель входа `mf100e50`) и дневная полоса отношения (P; 3) (`cel_sel34.rs_band`, состояние дня d действует на
  барах дней после d: на баре дня D берётся состояние последнего дня строго раньше D). Вход — на баре, где длинные и полоса цены, и полоса отношения; удержание — пока длинная полоса цены; после выхода новый вход — снова по обеим
  (`cel_sel31.edn_state(полоса отношения, полоса цены)`). Позиции нет, пока обе не длинные; выход полосы отношения позицию не закрывает.
cr126 (Г80, EC). Ранг `ch126` (`cel_sel20.mean_places`: среднее перцентильных мест близости к максимуму за 126 сессий и доходности за 63 сессии у бумаг, у которых есть оба значения) по дневному ряду «закрытие бумаги /
  закрытие IMOEX того же дня» (нет закрытия индекса на день бумаги — последнее известное; дни бумаги раньше первого дня ряда индекса в ряд не входят): близость — отношение на последней сессии до пересмотра / наибольшее
  за 126 сессий по неё включительно; доходность — логарифм отношения за 63 сессии. Условие `a63` — по цене (`cel_sel4.abs_pass`), как у основы."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel20 as S20  # noqa: E402
import cel_sel31 as S31  # noqa: E402
import cel_sel33 as S33  # noqa: E402
import cel_sel34 as S34  # noqa: E402

SMA, HH_WIN, MOM_WIN = 100, 126, 63


# ───────────── bx ─────────────
def bx_flag(mk, pt, t):
    """Флаг рынка на барах бумаги t (как у `mf100e50`): −1 — закрытие IMOEX последней завершённой сессии строго ниже средней за 100 сессий, +1 — выше, 0 — не определена."""
    return S12.flag_of(mk, pt, SMA, t)


def apply_bx(band, flag):
    """Полоса отношения под `bx`: на баре с флагом −1 состояние не длинное (bool по барам)."""
    return np.asarray(band, bool) & (np.asarray(flag) >= 0)


def bx_states(mk, pt):
    """{бумага: (сигнал bool, множитель)} точки `bx`: `hDN` полосы отношения под `bx` и канала цены, затем `xd`, правило состояния и неполный вход (`cel_sel33.finish`)."""
    out = {}
    for t, (band, chan) in S34.raw_states34(mk, pt).items():
        s = S31.hdn_state(apply_bx(band, bx_flag(mk, pt, t)), chan).astype(float)
        out[t] = S33.finish(mk, pt, t, mk.bars[pt.tf][t], s)
    return out


# ───────────── rsaP ─────────────
def day_state_on_bars(bar_day, day, state):
    """Состояние дневных баров (state по дням day; значение дня — после его закрытия) на барах bar_day: день бара — последний день строго раньше; нет такого — False."""
    i = np.searchsorted(np.asarray(day), np.asarray(bar_day), side="left") - 1
    return np.where(i >= 0, np.asarray(state, bool)[np.maximum(i, 0)], False)


def rsa_states(mk, pt, cache=None):
    """{бумага: (сигнал bool, множитель)} точек `rsaP`: вход — длинные полоса цены и дневная полоса отношения (P; 3), удержание — пока длинная полоса цены, затем `xd`, правило состояния, неполный вход."""
    from cel_run4 import states as price_states
    md, mc, out = mk.ref["idx"][0], mk.ref["idx"][1], {}
    for t, s0 in price_states(mk, pt, cache).items():
        b, db = mk.bars[pt.tf][t], mk.bars["D"][t]
        rs = day_state_on_bars(b.day, db.day, S34.rs_band(db, md, mc, pt.rsa, pt.b))
        out[t] = S33.finish(mk, pt, t, b, S31.edn_state(rs, np.asarray(s0) > 0).astype(float))
    return out


def states35(mk, pt, cache=None):
    """{бумага: (сигнал bool по барам, множитель по барам)} точек `bx` и `rsaP`."""
    assert pt.bx or pt.rsa, "круг 35: bx или rsaP"
    return bx_states(mk, pt) if pt.bx else rsa_states(mk, pt, cache)


# ───────────── cr126 ─────────────
def ratio_close(mk, t):
    """(дни, закрытие бумаги / закрытие IMOEX того же дня) дневных баров бумаги t (последнее известное закрытие индекса); дни раньше первого дня индекса не входят; нет бумаги — None."""
    b = mk.bars["D"].get(t)
    if b is None:
        return None
    rb, _ = S34.ratio_bars(b, mk.ref["idx"][0], mk.ref["idx"][1])
    return rb.day, rb.c


def hh_ratio(days, c, f, w=HH_WIN):
    """Близость к максимуму за w сессий по ряду c на сессии строго раньше f; истории меньше w сессий — −inf."""
    i = SEL4.before(days, f)
    return c[i] / np.max(c[i - w + 1:i + 1]) if i >= w - 1 else -np.inf


def mom_ratio(days, c, f, w=MOM_WIN):
    """Логарифм c[i] / c[i − w] на сессии i строго раньше f; нет w + 1 значений — −inf."""
    i = SEL4.before(days, f)
    return float(np.log(c[i] / c[i - w])) if i >= w else -np.inf


def scores35(mk, pt, f):
    """Счёт ранга `cr126` по 17 бумагам на пересмотре f: среднее мест двух слагаемых по ряду отношения к индексу (`cel_sel20.mean_places`); нет бумаги или истории — −inf."""
    hh, mom = np.full(M.NT, -np.inf), np.full(M.NT, -np.inf)
    for j, t in enumerate(D.TICKERS):
        r = ratio_close(mk, t)
        if r is not None:
            hh[j], mom[j] = hh_ratio(*r, f, pt.ch), mom_ratio(*r, f)
    return S20.mean_places(hh, mom)


# ───────────── сессии при индексе ниже средней ─────────────
def bear_sessions(mk, days):
    """Сессии из days (даты), перед которыми закрытие IMOEX последней завершённой сессии строго ниже средней за 100 сессий по неё включительно (то же условие, что у `bx` на позиции этой сессии)."""
    md, mc = mk.ref["idx"][0], mk.ref["idx"][1]
    fl = D.day_flags(md, mc, SMA)
    j = np.searchsorted(md, np.asarray(days), side="left") - 1
    return np.asarray(days)[(j >= 0) & (fl[np.maximum(j, 0)] < 0)]


if __name__ == "__main__":
    assert list(apply_bx([1, 1, 1, 0], [0, -1, 1, -1])) == [True, False, True, False]
    day = np.array([1, 2, 3, 4])
    assert list(day_state_on_bars(np.array([1, 2, 2, 4, 5]), day, [True, False, True, True])) == [False, True, True, True, True]
    c = np.arange(1.0, 201.0)
    assert abs(hh_ratio(np.arange(200), c, 200) - 1) < 1e-12 and hh_ratio(np.arange(200), c, 100) == -np.inf
    print("OK")
