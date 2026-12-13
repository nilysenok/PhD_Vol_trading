"""Т-009, Л70: правила круга 37 (CEL_KARTOCHKA.md, «Круг 37 — сетка разработки», объявлена 09.12.2026 до счёта) — только S4 на основе S4x. Остальное — прежнее: три места по рангу `cel_sel25` (`ch126`, `a63`, веса
`wS50`), пересмотр в первую сессию месяца. Плеча нет: сумма весов на любом баре ≤ 1 (`cel_sel12.check_leverage` в счёте позиций). Только прошлое: показатели бумаги — по сессиям строго раньше пересмотра (`cel_sel4.before`);
состояние на баре — по данным до этого бара включительно; позиция бара — после его закрытия, исполнение — первым баром после (соглашение движка: «вес на барах сессии d» — состояние баров этой сессии, как у `ce` круга 36).

eqK (Г84, G7A; поле `eq`). Теневой ряд — дневная доходность портфеля самой S4x (позиции S4x на том же рынке, из того же прогона: `cel_metr.bar_series` → `to_wide`, исполнение `close`; (G − C) · 1/17: валовая доходность с дивидендом
  минус комиссия; не из сохранённого файла). Сессия d — «включена», если сумма теневых значений сессий d − K … d − 1 строго больше нуля; иначе веса точки на всех барах сессии d равны нулю (комиссия — по её собственным
  изменениям веса); пока теневых значений меньше K — включена. Веса при включении — веса S4x (места, `wS50`, множитель `mf100e50`). Второе прочтение (исполнение `next` для теневого ряда) — не считалось.
wpa252 / wpr252 (Г85, G7B; поле `wp` = 1 | 2). Показатель бумаги на пересмотре f: среди 252 сессий бумаги по последнюю сессию строго раньше f берутся сессии, на ПЕРВОМ баре которых состояние сигнала основы (`cel_sel22.states22`:
  `hDN50` с фильтром `mf100e50`, без мест и отбора) длинное и доходность сессии определена; показатель — доля таких сессий с доходностью закрытие к закрытию > 0; таких сессий меньше 20 — не определён. Доходность сессии =
  (c[i] + дивиденд сессии после налога, если он есть на рынке точки и сигнал не скорректирован) / c[i − 1] − 1 («с дивидендом — как в сигнале основы»: сырой ряд рынка `dv` плюс зачисленный дивиденд; на рынке без дивидендов — просто
  закрытие к закрытию). Второе прочтение (сырое закрытие без дивиденда) — не считалось. `wpa252`: допуск = `a63` И показатель определён и ≥ 0,5, место не заменяется. `wpr252`: ранг по убыванию показателя вместо `ch126`; бумага
  без показателя — после всех (счёт −1; бумаги без баров вообще в ранг не входят); условие `a63` остаётся.
xuK (Г86, G7C; поле `xu` = k). Доходность бумаги r[i] = закрытие к закрытию (как выше). Сессия d пропускается бумагой, если r[d − 1] > k · std(r[d − 21 … d − 2], ddof = 1) (20 доходностей; меньше 20 — нет пропуска): вес бумаги ноль
  на всех барах сессии d; с сессии d + 1 — по состоянию основы (состояние считается непрерывно); место за бумагой сохраняется, веса остальных бумаг НЕ пересчитываются (число занятых мест прежнее)."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel22 as S22  # noqa: E402
import cel_sel36 as S36  # noqa: E402

WP_WIN, WP_MIN, WP_LEVEL, XU_WIN = 252, 20, 0.5, 20


def day_returns(b):
    """Доходность сессии закрытие к закрытию по дневным барам b: (c[i] + дивиденд сессии i) / c[i − 1] − 1; дивиденд — только на рынке с сырым рядом сигнала (`div` есть, `rc` нет); у первой сессии — nan."""
    c, out = np.asarray(b.c, float), np.full(len(b.c), np.nan)
    add = np.asarray(b.div, float)[1:] if (b.div is not None and b.rc is None) else 0.0
    out[1:] = (c[1:] + add) / c[:-1] - 1.0
    return out


# ───────────── eqK ─────────────
def shadow_net(mk, pt, cache=None):
    """(даты сессий, теневой ряд): дневная доходность портфеля S4x (позиции точки без правил круга 37, исполнение `close`): (валовая − комиссия), среднее по 17 бумагам."""
    from cel_sel25 import positions25
    pos = positions25(mk, replace(pt, eq=0, wp=0, xu=0), cache)
    w = M.to_wide(mk, pt.tf, {t: M.bar_series(mk.bars[pt.tf][t], s) for t, s in pos.items()}, "close")
    return np.asarray(w.dates).astype("datetime64[D]"), (w.G - w.C) @ np.full(M.NT, 1.0 / M.NT)


def eq_on(net, k):
    """bool по сессиям: сумма net[d − k … d − 1] строго больше нуля; пока значений меньше k — True."""
    on = np.ones(len(net), bool)
    for j in range(k, len(net)):
        on[j] = bool(net[j - k:j].sum() > 0)
    return on


def eq_keep(mk, pt, grid, cache=None):
    """[сетка × 17]: 1 — веса точки действуют, 0 — сессия выключена (день сетки вне календаря теневого ряда — включён)."""
    dates, net = shadow_net(mk, pt, cache)
    on, gd = eq_on(net, pt.eq), (grid // 64).astype("datetime64[D]")
    ix = np.minimum(np.searchsorted(dates, gd), len(dates) - 1)
    return np.repeat(np.where(dates[ix] == gd, on[ix], True)[:, None].astype(float), M.NT, axis=1)


# ───────────── wpa252 / wpr252 ─────────────
def first_bar_state(b, state, days):
    """Состояние на первом баре каждой сессии `days` (bar b — бары таймфрейма точки): bool по сессиям; нет баров сессии — False."""
    first = S36.first_bar_mask(b.day)
    ix = np.searchsorted(days, b.day[first])
    ok = (ix < len(days)) & (days[np.minimum(ix, len(days) - 1)] == b.day[first])
    out = np.zeros(len(days), bool)
    out[ix[ok]] = np.asarray(state, bool)[first][ok]
    return out


def wp_series(mk, pt, cache=None):
    """{бумага: (дни, длинный на первом баре сессии и доходность определена, доходность > 0)} по состояниям основы точки."""
    out = {}
    for t, (s, _) in S22.states22(mk, pt, cache).items():
        db = mk.bars["D"].get(t)
        if db is not None:
            r = day_returns(db)
            out[t] = (db.days, first_bar_state(mk.bars[pt.tf][t], s, db.days) & np.isfinite(r), r > 0)
    return out


def wp_values(series, f):
    """Показатель `wp` по 17 бумагам на пересмотре f: доля сессий с доходностью > 0 среди сессий (из 252 по прошлую) с длинным состоянием на первом баре; меньше 20 таких — nan; нет бумаги — nan."""
    out = np.full(M.NT, np.nan)
    for j, t in enumerate(D.TICKERS):
        if t in series:
            days, long, up = series[t]
            i = SEL4.before(days, f)
            m = long[max(i - WP_WIN + 1, 0):i + 1]
            out[j] = up[max(i - WP_WIN + 1, 0):i + 1][m].mean() if m.sum() >= WP_MIN else np.nan
    return out


def wp_ok(v):
    """`wpa252`: показатель определён и не ниже 0,5."""
    return np.isfinite(v) & (v >= WP_LEVEL)


def wp_rank(series, v):
    """Счёт ранга `wpr252`: показатель; без показателя — −1 (после всех); бумага без баров — −inf (в ранг не входит)."""
    return np.array([(-np.inf if D.TICKERS[j] not in series else (-1.0 if not np.isfinite(x) else x)) for j, x in enumerate(v)])


# ───────────── xuK ─────────────
def xu_skip(db, k):
    """bool по сессиям бумаги (дневные бары db): сессия пропускается, если r[d − 1] > k · std(r[d − 21 … d − 2], ddof = 1); меньше 20 доходностей — нет."""
    r, out = day_returns(db), np.zeros(len(db.c), bool)
    for i in range(XU_WIN + 2, len(r)):
        w = r[i - XU_WIN - 1:i - 1]
        out[i] = bool(np.isfinite(r[i - 1]) and np.isfinite(w).all() and r[i - 1] > k * np.std(w, ddof=1))
    return out


def xu_keep(mk, pt, tk, grid):
    """[сетка × 17]: 0 — бумага пропускает сессию дня сетки (после выброса), иначе 1."""
    keep, gd = np.ones((len(grid), M.NT)), (grid // 64).astype("datetime64[D]")
    for t in tk:
        db = mk.bars["D"][t]
        ix = np.minimum(np.searchsorted(db.days, gd), len(db.days) - 1)
        keep[(db.days[ix] == gd) & xu_skip(db, pt.xu)[ix], D.TICKERS.index(t)] = 0.0
    return keep


def keep37(mk, pt, tk, grid, cache=None):
    """Множитель весов [сетка × 17] для точек `eqK` / `xuK` (применяется после весов по числу занятых мест)."""
    return eq_keep(mk, pt, grid, cache) if pt.eq else xu_keep(mk, pt, tk, grid)


# ───────────── статистика ─────────────
def stats37(mk, pt, cache=None, start=D.EVAL_START):
    """Статистика правила за период оценки (с start): `eqK` — доля выключенных сессий по годам (`eq_off`), число сессий (`eq_n`), число переключений (`eq_sw`); `xuK` — бумаго-дней (`xu_days`), пропусков (`xu_trig`),
    бумаго-дней с местом на первом баре сессии (`xu_pos`), пропусков при месте (`xu_hit`)."""
    t0 = np.datetime64(start.date())
    if pt.eq:
        dates, net = shadow_net(mk, pt, cache)
        on, use = eq_on(net, pt.eq), dates >= t0
        yrs = dates.astype("datetime64[Y]").astype(int) + 1970
        return {"eq_off": {str(y): float((~on[use & (yrs == y)]).mean()) for y in sorted(set(yrs[use]))}, "eq_n": int(use.sum()), "eq_sw": int((on[use][1:] != on[use][:-1]).sum())}
    from cel_sel25 import held_grid25
    tk, keys, grid, held, _ = held_grid25(mk, pt, cache)
    out = {"xu_days": 0, "xu_trig": 0, "xu_pos": 0, "xu_hit": 0}
    for t in tk:
        db, b = mk.bars["D"][t], mk.bars[pt.tf][t]
        sk, use, first = xu_skip(db, pt.xu), db.days >= t0, S36.first_bar_mask(b.day)
        ix = np.searchsorted(db.days, b.day[first])
        ok = (ix < len(db.days)) & (db.days[np.minimum(ix, len(db.days) - 1)] == b.day[first])
        pos = np.zeros(len(db.days), bool)
        pos[ix[ok]] = held[np.searchsorted(grid, keys[t][first]), D.TICKERS.index(t)][ok]
        out["xu_days"] += int(use.sum())
        out["xu_trig"] += int((sk & use).sum())
        out["xu_pos"] += int((pos & use).sum())
        out["xu_hit"] += int((pos & sk & use).sum())
    return out


if __name__ == "__main__":
    assert list(eq_on(np.array([1.0, -1.0, 1.0, 1.0, -3.0, 1.0]), 2)) == [True, True, False, False, True, False]           # суммы окон: —, —, 0 (не > 0), 0, 2, −2
    r = day_returns(type("B", (), {"c": [100.0, 110.0, 99.0], "div": np.array([0.0, 0.0, 1.0]), "rc": None})())
    assert np.isnan(r[0]) and abs(r[1] - 0.1) < 1e-12 and abs(r[2] - (100 / 110 - 1)) < 1e-12
    print("OK")
