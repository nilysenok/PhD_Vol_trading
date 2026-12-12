"""Т-009, Л53: правила круга 22 (CEL_KARTOCHKA.md, «Круг 22 — сетка разработки», объявлена 08.12.2026 до счёта) — выход по времени `tsK` (Г40), вход после подтверждения `pcK` (Г41), запрет входа `bf100e0`, `krWe0`
(Г38, Г39). Остальное — прежнее: состояния S4u / S3x (`cel_sel19.states19`), три места по рангу `dm63`, условие `a63`, пересмотр в первую сессию месяца (`cel_sel16.month_ranks16`). Плеча нет: сумма весов
(позиции / 17) на любом баре не больше 1 — проверка-утверждение `cel_sel12.check_leverage`; правила только убирают позиции основы (позиция точки ⊂ места основы), вес места — 1/3 × множитель входа основы.
Только прошлое: флаги ширины и ставки — по последней завершённой сессии (`cel_sel21`); цены — закрытия баров, не позднее текущего бара.

Сессия и цена. Сессия бумаги — её день в барах таймфрейма (`Bars.didx`), счёт сессий — по дням бумаги; цена закрытия сессии — закрытие её последнего бара; решение принимается на закрытии бара, позиция бара — после него.
`ts` (tsK). Место основы — `held` (сигнал основы и место в тройке на баре бумаги). Вход — первый бар, на котором бумага занимает место и не заблокирована; цена входа — закрытие бара входа, сессия входа — нулевая;
  вход в бумагу по отбору (смена тройки при длинном сигнале) — тоже вход, счёт заново. На последнем баре K-й сессии после сессии входа при закрытии не выше цены входа позиция закрывается и бумага блокируется
  до тех пор, пока сигнал основы не окажется вне рынка (на любом баре бумаги); место в тройке при этом остаётся за бумагой и держится в деньгах (вес 0), пока бумага в тройке с длинным сигналом, — другая бумага его не берёт.
  Потеря места (сигнал кончился или смена тройки) обнуляет счёт; возврат на место без нового сигнала после выхода по времени — не вход (блок).
`pc` (pcK). Бар сигнала — бар, на котором бумага заняла место (сигнал основы стал длинным либо бумага с длинным сигналом вошла в тройку — бар входа по основе); цена сигнала — закрытие этого бара. Позиция открывается
  на последнем баре первой сессии, начиная с K-й после сессии сигнала, в которую закрытие выше цены сигнала, при том, что место за бумагой сохраняется; до этого место — в деньгах; потеря места отменяет ожидание;
  выход — по основе (потеря места). Множитель неполного входа основы (`mf100e50`) — как у основы, закреплён на сигнале основы.
`ban` (bf, kr). Запрет — на уровне сигнала основы: если на баре, где состояние основы стало длинным, флаг (`cel_sel21.breadth_days` — ширина < 0,5 либо не определена; `kr_days` — ставка повышалась за W сессий) -1,
  весь заход состояния (до выхода основы из рынка) обнуляется; удержание открытых — без изменений. Вход в бумагу по отбору при уже длинном сигнале запретом не затрагивается (сигнал был принят раньше)."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel18 as S18  # noqa: E402
import cel_sel19 as S19  # noqa: E402
import cel_sel21 as S21  # noqa: E402


# ───────────── запрет входа ─────────────
def skip_banned(s, flag):
    """Состояние s (bool по барам) без заходов, начавшихся на баре с флагом −1 (flag по барам): заход пропускается целиком до выхода основы из рынка."""
    s, flag = np.asarray(s, bool), np.asarray(flag)
    ent = s & ~np.r_[False, s[:-1]]
    run = np.cumsum(ent)
    banned = np.r_[False, flag[ent] < 0]
    return s & ~banned[run]


def states22(mk, pt, cache=None):
    """{бумага: (сигнал bool по барам, множитель по барам)} точки P22: состояния основы (`cel_sel19.states19`, `e5` — у точки с запретом по ставке остаётся основы), заходы на баре с запретом пропущены, затем множитель
    неполного входа основы (`mf100e50`) по состоянию после запрета; без запрета — как основа."""
    if getattr(pt, "xm", 0) or getattr(pt, "xc", 0):                                          # Л60: точки круга 28 с `xmK` / `xc` — состояния `cel_sel28.states28`
        import cel_sel28
        return cel_sel28.states28(mk, pt, cache)
    if getattr(pt, "bx", 0) or getattr(pt, "rsa", 0):                                          # Л68: точки круга 35 `bx` / `rsaP` — состояния `cel_sel35.states35`
        import cel_sel35
        return cel_sel35.states35(mk, pt, cache)
    if getattr(pt, "rs", 0):                                                                   # Л66: точки круга 34 `rs` (полоса на барах отношения к индексу) — `cel_sel34.states34`
        import cel_sel34
        return cel_sel34.states34(mk, pt, cache)
    if getattr(pt, "ec", 0) or getattr(pt, "agk", 0):                                        # Л65: точки круга 33 `ec` / `agK` — состояния `cel_sel33.states33`
        import cel_sel33
        return cel_sel33.states33(mk, pt, cache)
    if getattr(pt, "hm", 0):                                                                 # Л64: точки круга 32 `hDN50.M` — состояния `cel_sel32.states32` (удержание по каналу M)
        import cel_sel32
        return cel_sel32.states32(mk, pt, cache)
    if getattr(pt, "ag", "") in ("eDN", "hDN", "kDN"):                                       # Л63: точки круга 31 — состояния `cel_sel31.states31` (правило соединения полосы и канала)
        import cel_sel31
        return cel_sel31.states31(mk, pt, cache)
    if getattr(pt, "ag", "") == "dn":                                                          # Л62: точки круга 30 на основе `aDN` — состояния `cel_sel23.and_states` (полоса И канал)
        import cel_sel23
        return cel_sel23.and_states(mk, pt, cache)
    if not pt.ban:
        return S19.states19(mk, pt, cache)
    out = {}
    for t, (s0, _) in S19.states19(mk, replace(pt, e5=(), bf=0, kr=0, ban=0), cache).items():
        b, s = mk.bars[pt.tf][t], np.asarray(s0, bool)
        for fl in ([S21.bar_flag(*S21.breadth_days(mk, pt.bf), b, pt.tf)] if pt.bf else []) + ([S21.bar_flag(*S21.kr_days(mk, pt.kr), b, pt.tf)] if pt.kr else []):
            s = skip_banned(s, fl)
        m = S12.entry_mult(s.astype(float), S12.flag_of(mk, pt, pt.e5[0], t), pt.e5[1]) if pt.e5 else np.ones(len(s))
        out[t] = (s, m)
    return out


# ───────────── правила по барам бумаги ─────────────
def last_of_session(day):
    """Бар — последний в своей сессии."""
    return np.r_[day[1:] != day[:-1], True]


def time_exit(held, sig, close, sess, last, k):
    """(позиция bool по барам, [(бар входа, бар выхода по времени)]) правила `tsK`; held — место основы, sig — состояние основы, close — закрытия, sess — номер сессии бумаги, last — последний бар сессии."""
    pos, exits = np.zeros(len(held), bool), []
    blocked = inpos = False
    p0, s0, i0 = 0.0, 0, 0
    for i in range(len(held)):
        if not sig[i]:
            blocked = False
        if held[i] and not blocked:
            if not inpos:
                inpos, p0, s0, i0 = True, close[i], sess[i], i
        else:
            inpos = False
        if inpos and last[i] and sess[i] - s0 == k and close[i] <= p0:
            inpos, blocked = False, True
            exits.append((i0, i))
        pos[i] = inpos
    return pos, exits


def price_confirm(held, close, sess, last, k):
    """Позиция bool по барам правила `pcK`: ожидание с бара, на котором бумага заняла место; открытие — на последнем баре сессии не раньше K-й после сессии сигнала, если закрытие выше цены сигнала; выход — потеря места."""
    pos = np.zeros(len(held), bool)
    wait = inpos = False
    p0, s0 = 0.0, 0
    for i in range(len(held)):
        if not held[i]:
            wait = inpos = False
        else:
            if not (wait or inpos):
                wait, p0, s0 = True, close[i], sess[i]
            if wait and last[i] and sess[i] - s0 >= k and close[i] > p0:
                wait, inpos = False, True
        pos[i] = inpos
    return pos


def rule_bars(pt, held, sig, b):
    """Позиция бумаги по барам после правила точки (ts | pc) и бар-пары (вход, выход по времени); у точек без этих правил — held."""
    last = last_of_session(b.day)
    if pt.ts:
        return time_exit(held, sig, b.c, b.didx, last, pt.ts)
    if pt.pc:
        return price_confirm(held, b.c, b.didx, last, pt.pc), []
    return held, []


# ───────────── места и позиции ─────────────
def held_grid22(mk, pt, cache=None):
    """(бумаги, ключи баров, общая сетка, held [ключи × 17] — места основы, множитель [ключи × 17], состояния): три места по рангу основы, состояния — `states22`."""
    n, bs = pt.o("top"), states22(mk, pt, cache)
    tk = [t for t in D.TICKERS if t in bs]
    keys = {t: S12.bar_keys(mk.bars[pt.tf][t]) for t in tk}
    grid = np.unique(np.concatenate([keys[t] for t in tk]))
    sig, mul = np.zeros((len(grid), M.NT), bool), np.ones((len(grid), M.NT))
    for t in tk:
        j = D.TICKERS.index(t)
        sig[:, j], mul[:, j] = S12.on_grid(grid, keys[t], bs[t][0], False), S12.on_grid(grid, keys[t], bs[t][1], 1.0)
    order, mi, ok, _ = S21.month_ranks21(mk, pt, grid)
    return tk, keys, grid, S12._alloc(sig & ok[mi], mi, order, n, n, False), mul, bs


def point_bars(mk, pt, cache=None):
    """({бумага: позиция bool по барам после правила}, {бумага: [(вход, выход по времени)]}, tk, keys, grid, held, mul): правила `ts` и `pc` — по барам бумаги."""
    tk, keys, grid, held, mul, bs = held_grid22(mk, pt, cache)
    pos, exits = {}, {}
    for t in tk:
        h = held[np.searchsorted(grid, keys[t]), D.TICKERS.index(t)]
        pos[t], exits[t] = rule_bars(pt, h, bs[t][0], mk.bars[pt.tf][t])
    return pos, exits, tk, keys, grid, held, mul


def positions22(mk, pt, cache=None):
    """Позиции бумаг точки P22 на барах бумаги: вес места `cel_sel18.place_weight` × (место основы после правила) × множитель; сумма весов ≤ 1 проверяется (на общей сетке баров)."""
    pos, _, tk, keys, grid, held, mul = point_bars(mk, pt, cache)
    p = np.zeros(held.shape)
    for t in tk:
        j = D.TICKERS.index(t)
        k = np.searchsorted(keys[t], grid, side="right") - 1                                  # последнее решение бумаги не позже ключа сетки
        p[:, j] = np.where(k >= 0, pos[t][np.maximum(k, 0)], False) * held[:, j]
    p = S18.place_weight(pt.o("top")) * p * mul
    S12.check_leverage(p)
    return {t: p[np.searchsorted(grid, keys[t]), D.TICKERS.index(t)] for t in tk}


def max_held22(mk, pt, cache=None):
    """Наибольшее число бумаг, занимающих места основы одновременно, на любом баре общей сетки."""
    held = held_grid22(mk, pt, cache)[3]
    return int(held.sum(axis=1).max()) if len(held) else 0


def time_stats(mk, pt, cache=None, start=D.EVAL_START):
    """Для `ts`: {exits — число выходов по времени с start, base_win — доля этих сделок основы, которые закрылись бы в прибыли (закрытие бара последнего места основы выше цены входа; без комиссии и дивидендов)};
    нет `ts` — None."""
    if not pt.ts:
        return None
    _, exits, tk, keys, grid, held, _ = point_bars(mk, pt, cache)
    n = w = 0
    for t in tk:
        b, h = mk.bars[pt.tf][t], held[np.searchsorted(grid, keys[t]), D.TICKERS.index(t)]
        for i0, i1 in exits[t]:
            if b.day[i1] < np.datetime64(start.date()):
                continue
            end = i1 + int(np.argmin(h[i1:])) - 1 if not h[i1:].all() else len(h) - 1        # последний бар места основы
            n, w = n + 1, w + int(b.c[end] > b.c[i0])
    return {"exits": n, "base_win": w / n if n else 0.0}


if __name__ == "__main__":
    s = np.array([0, 1, 1, 0, 1, 1, 0, 1], bool)
    assert list(skip_banned(s, np.array([1, 1, 1, 1, -1, 1, 1, 1]))) == [0, 1, 1, 0, 0, 0, 0, 1]
    print("OK")
