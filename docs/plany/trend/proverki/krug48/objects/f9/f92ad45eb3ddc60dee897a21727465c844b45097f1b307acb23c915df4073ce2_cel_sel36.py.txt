"""Т-009, Л69: правила круга 36 (CEL_KARTOCHKA.md, «Круг 36 — сетка разработки», объявлена 09.12.2026 до счёта) — только S4, основы S4x и S4w. Остальное — прежнее: три места по рангу `cel_sel25`
(`a63`, веса `wS50`), пересмотр в первую сессию месяца. Плеча нет: сумма весов на любом баре ≤ 1 (`cel_sel12.check_leverage` в счёте позиций). Только прошлое: ранг и допуск — по данным ДО первой сессии
периода (последняя завершённая сессия строго раньше, `cel_sel4.before`); состояние на баре — по данным до этого бара включительно; позиция бара — после его закрытия, исполнение — первым баром после.

sq126 / sr126 (Г81, FA). Показатель бумаги = доходность за 63 сессии (c[i] / c[i − 63] − 1; простая, не логарифм) / стандартное отклонение дневных доходностей за 126 сессий (126 доходностей c[k] / c[k − 1] − 1,
  k = i − 125 … i; ddof = 1), i — последняя сессия строго раньше пересмотра; нет 127 закрытий, нет бумаги или разброс 0 — показатель не определён (бумага в ранг не входит). `sr126` — ранг по убыванию показателя;
  `sq126` — среднее перцентильных мест `hh126` и показателя (`cel_sel20.mean_places`, формула мест — как у `ch126`; в ранг входят бумаги, у которых есть оба значения). Условие `a63` — как у основы.
  Второе прочтение (логарифмическая доходность) — не считалось.
lvQ (Г82, FB). Допуск к `a63`: разброс бумаги (стандартное отклонение дневных доходностей за 126 сессий, по прошлую, ddof = 1) не выше квантили Q (`numpy.quantile`, линейная интерполяция) разбросов всех бумаг, у
  которых он определён на ту же дату; бумага без разброса не допускается. Место не заменяется: места — первые три по рангу `ch126`, затем отсев по условиям, освободившееся место пустует (как у `a63`, `maW`).
ce (Г83, FC; поле точки `cz`). Истинный диапазон дневного бара (из часовых): TR[i] = max(h − l, |h − c[i − 1]|, |l − c[i − 1]|) (у первого бара нет). Сессия d «спокойная», если TR сессии d − 1 не выше простого
  среднего TR за 20 сессий по d − 1 включительно (равенство — спокойная; меньше 20 значений TR — не спокойная). Состояние бумаги — по барам основы (`cel_sel31.raw_states`: полоса и канал): условие входа — у S4x:
  длинные оба, у S4w: длинный хотя бы один; условие удержания — длинный хотя бы один. Позиция точки: место за бумагой (как у основы, по состоянию основы) И [при уже открытой позиции — условие удержания; иначе —
  условие входа на ПЕРВОМ баре спокойной сессии]. Бумага, получившая место при уже длинном состоянии, входит по тому же правилу — с первого бара первой подходящей сессии (прочтение задания; в круге 33 `ec`
  было иначе — торговала сразу); потеря места или конец удержания — выход на любом баре; место на время ожидания остаётся за бумагой в деньгах (не передаётся следующей), вес `wS50` — по числу бумаг в позиции;
  множитель неполного входа `mf100e50` — по бару фактического входа. Входы внутри сессии не исполняются."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel20 as S20  # noqa: E402
import cel_sel24 as S24  # noqa: E402
import cel_sel31 as S31  # noqa: E402
import cel_sel33 as S33  # noqa: E402

STD_WIN, MOM_WIN, TR_WIN = 126, 63, 20


# ───────────── sq126 / sr126 / lvQ ─────────────
def std_at(days, c, f, w=STD_WIN):
    """Стандартное отклонение (ddof = 1) w дневных доходностей c[k] / c[k − 1] − 1 по прошлую сессию (последняя строго раньше f); нет w + 1 закрытий — nan."""
    i = SEL4.before(days, f)
    return float(np.std(c[i - w + 1:i + 1] / c[i - w:i] - 1.0, ddof=1)) if i >= w else float("nan")


def ret_at(days, c, f, w=MOM_WIN):
    """Доходность за w сессий c[i] / c[i − w] − 1 по прошлую сессию i (строго раньше f); нет w + 1 закрытий — nan."""
    i = SEL4.before(days, f)
    return float(c[i] / c[i - w] - 1.0) if i >= w else float("nan")


def per_ticker(mk, f, fn):
    """fn(дни, закрытия, f) по 17 бумагам дневных баров; нет бумаги — nan."""
    out = np.full(M.NT, np.nan)
    for j, t in enumerate(D.TICKERS):
        b = mk.bars["D"].get(t)
        if b is not None:
            out[j] = fn(b.days, b.c, f)
    return out


def ratio_scores(mk, f):
    """Показатель `sq126` / `sr126` по 17 бумагам на пересмотре f: доходность за 63 сессии / разброс за 126; не определён (нет истории, разброс 0) — −inf."""
    r, s = per_ticker(mk, f, ret_at), per_ticker(mk, f, std_at)
    ok = np.isfinite(r) & np.isfinite(s) & (s > 0)
    return np.where(ok, r / np.where(ok, s, 1.0), -np.inf)


def scores36(mk, pt, f):
    """Счёт ранга: `sq126` (pt.sq = 1) — среднее мест `hh126` и показателя; `sr126` (2) — показатель."""
    ratio = ratio_scores(mk, f)
    return S20.mean_places(S24.hh_scores(mk, f, pt.ch), ratio) if pt.sq == 1 else ratio


def lv_ok(mk, f, q):
    """bool по 17 бумагам: разброс за 126 сессий (по прошлую) не выше квантили q разбросов всех бумаг, у которых он определён на ту же дату; без разброса — False."""
    s = per_ticker(mk, f, std_at)
    fin = np.isfinite(s)
    return fin & (s <= np.quantile(s[fin], q)) if fin.any() else np.zeros(M.NT, bool)


# ───────────── ce ─────────────
def true_range(h, l, c):
    """Истинный диапазон по дневным барам: max(h − l, |h − c_пред|, |l − c_пред|); у первого бара — nan."""
    h, l, c = (np.asarray(x, float) for x in (h, l, c))
    out = np.full(len(c), np.nan)
    out[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    return out


def calm_flags(h, l, c, w=TR_WIN):
    """По дневным барам: TR бара не выше простого среднего TR за w баров по него включительно (равенство — да); меньше w значений TR — нет."""
    tr = true_range(h, l, c)
    out = np.zeros(len(tr), bool)
    for i in range(w, len(tr)):
        out[i] = tr[i] <= tr[i - w + 1:i + 1].mean()
    return out


def calm_on_bars(bar_day, days, calm):
    """Спокойна ли сессия каждого бара: берётся флаг последнего дня строго раньше дня бара (сессия d — по d − 1); раньше первого дня — нет."""
    i = np.searchsorted(np.asarray(days), np.asarray(bar_day), side="left") - 1
    return np.where(i >= 0, np.asarray(calm, bool)[np.maximum(i, 0)], False)


def first_bar_mask(day):
    """Первый бар сессии: предыдущий бар ряда — другого дня (первый бар ряда — тоже первый)."""
    day = np.asarray(day)
    return np.r_[True, day[1:] != day[:-1]]


def ce_inputs(mk, pt, tk, keys, grid, cache=None):
    """(вход [ключи × 17], удержание [ключи × 17]) на общей сетке: вход — условие входа основы на ПЕРВОМ баре спокойной сессии (точно по ключу бара); удержание — длинный хотя бы один из полосы и канала."""
    enter, hold = np.zeros((len(grid), M.NT), bool), np.zeros((len(grid), M.NT), bool)
    for t, (band, chan) in S31.raw_states(mk, pt, cache).items():
        b, db, j = mk.bars[pt.tf][t], mk.bars["D"][t], D.TICKERS.index(t)
        calm = calm_on_bars(b.day, db.days, calm_flags(db.h, db.l, db.c, pt.cz))
        ent = (band & chan if pt.ag == "hDN" else band | chan) & first_bar_mask(b.day) & calm
        ix = np.minimum(np.searchsorted(keys[t], grid), len(keys[t]) - 1)
        enter[:, j] = (keys[t][ix] == grid) & ent[ix]
        hold[:, j] = S12.on_grid(grid, keys[t], band | chan, False)
    return enter, hold


def ce_held(held0, enter, hold):
    """Позиции под `ce` на сетке: на каждом столбце — `ec_state` с условием входа enter и удержания hold, оба при месте за бумагой (held0); потеря места — выход."""
    out, always = np.zeros_like(held0), np.ones(len(held0), bool)
    for j in range(held0.shape[1]):
        out[:, j] = S33.ec_state(enter[:, j] & held0[:, j], hold[:, j] & held0[:, j], always)
    return out


def apply_ce(mk, pt, tk, keys, grid, held, mul, cache=None):
    """(позиции, множитель) точки `ce` по местам основы held: вход по первому бару спокойной сессии, множитель неполного входа — по бару фактического входа."""
    enter, hold = ce_inputs(mk, pt, tk, keys, grid, cache)
    pos, mul = ce_held(held, enter, hold), np.ones_like(mul)
    for t in tk:
        j = D.TICKERS.index(t)
        if pt.e5:
            mul[:, j] = S12.entry_mult(pos[:, j].astype(float), S12.on_grid(grid, keys[t], S12.flag_of(mk, pt, pt.e5[0], t), 0), pt.e5[1])
    return pos, mul


def ce_stats(mk, pt, cache=None, start=D.EVAL_START):
    """Статистика `ce` за период оценки: ce_runs — заходов бумаги на место при длинном состоянии основы; ce_delay — средняя задержка входа в сессиях (от начала такого захода до открытия позиции; вошедшие);
    ce_cancel — доля заходов, в которых позиция не открылась (место ушло раньше)."""
    from cel_sel25 import held_grid25
    _, keys, grid, held1, _ = held_grid25(mk, pt, cache)
    held0 = held_grid25(mk, replace(pt, cz=0), cache)[3]
    cal, use = mk.cal["D"], (grid // 64).astype("datetime64[D]") >= np.datetime64(start.date())
    sess = np.searchsorted(cal, (grid // 64).astype("datetime64[D]"))
    runs = cancel = 0
    delays = []
    for j in range(held0.shape[1]):
        h0 = held0[:, j]
        for a in np.flatnonzero(h0 & ~np.r_[False, h0[:-1]]):
            off = np.flatnonzero(~h0[a:])
            b = a + int(off[0]) if len(off) else len(h0)                                      # заход — до первого бара без места
            if not use[a]:
                continue
            runs += 1
            hit = np.flatnonzero(held1[a:b, j])
            cancel += not len(hit)
            delays += [int(sess[a + hit[0]] - sess[a])] if len(hit) else []
    return {"ce_runs": runs, "ce_delay": float(np.mean(delays)) if delays else 0.0, "ce_cancel": cancel / runs if runs else 0.0}


if __name__ == "__main__":
    tr = true_range([5, 6, 9], [3, 4, 2], [4, 5, 8])
    assert np.isnan(tr[0]) and list(tr[1:]) == [2.0, 7.0]                                         # бар 2: max(9 − 2, |9 − 5|, |2 − 5|) = 7
    c = np.array([1.0, 1.0, 1.0, 1.0, 1.01])
    assert not np.isnan(std_at(np.arange(5), c, 5, 3)) and std_at(np.arange(5), c, 4, 3) == 0.0 and np.isnan(std_at(np.arange(5), c, 3, 3))
    print("OK")
