"""K27: расчёт блока `razryv_div` — события отсечки, решения о входе, позиции, комиссия, дневные массивы для `pokazateli_schet._baru`.

Контракт — `KARTOCHKA_15.md`; принятые прочтения — `DVIZHOK.md`, «Дополнение K27». Событие: день отсечки g (первый бар бумаги строго позже последнего дня с
дивидендом), D — сумма выплат этого дня, P0 — неисправленное закрытие бара g−1 (даты и суммы выплат известны заранее; цены после бара решения в решение не входят).
Уровни и сравнения (U, high, SMA) — только в неисправленных ценах (`raw`, ряд без поправки); доход позиции — по ряду варианта `vh` (при `dividendy` — скорректированному,
с поправкой `dv` K16): цена исполнения по уровню переводится в ряд дохода множителем бара F = vh.c / raw.c. Событие не требует `dividendy`: таблица выплат нужна всегда.
"""
import numpy as np

from . import dividendy, indikatory as ik, signaly

SUTKI = 86400 * 10 ** 9


def p0_sobytiya(c, g):
    """P0 — неисправленное закрытие бара g−1 (цена до разрыва)."""
    return float(c[g - 1])


def uroven(p0, d, cel):
    """U = P0 − (1 − cel) · D, неисправленные цены; cel = 1 — возврат к цене до разрыва."""
    return p0 - (1.0 - cel) * d


def bar_resheniya(g, sdvig):
    """Бар решения о входе: g + sdvig (по счёту дневных баров бумаги)."""
    return g + sdvig


def dividend_bara(p_nachalo, p_konec, dv):
    """Дивиденд позиции на баре отсечки: получает позиция, стоявшая на начало бара (вход в этот день и позже дивиденда этой выплаты не получает)."""
    return p_nachalo * dv


def sobytiya(ist, tiker, raw):
    """[(g, D, P0)] по возрастанию g: выплаты таблицы движка, сложенные по бару отсечки; выплаты вне ряда (g = 0 или нет бара после) пропускаются."""
    dni = raw.t.astype("datetime64[ns]").astype("datetime64[D]")
    summa = {}
    for lc, d in ist.sobytiya(tiker):
        g = dividendy.bar_otsechki(dni, lc)
        if 0 < g < raw.n:
            summa[g] = summa.get(g, 0.0) + float(d)
    return [(g, d, p0_sobytiya(raw.c, g)) for g, d in sorted(summa.items())]


def resheniya(sob, raw, dop, r):
    """{бар решения t: (D, P0)} — события, прошедшие условия входа на закрытии t по барам ≤ t: x >= min_dolya, (P0 − C_t) / D >= min_razryv, фильтры на баре t."""
    out = {}
    for g, d, p0 in sob:
        t = bar_resheniya(g, r.sdvig)
        if t < raw.n and d / p0 >= r.min_dolya and (p0 - raw.c[t]) / d >= r.min_razryv and dop[t]:
            out[t] = (d, p0)
    return out


def dopusk(ist, vh, tiker, p, div, den):
    """Фильтры `trend` (длинная сторона) и `rynok` на каждом баре ряда — теми же функциями дневного сигнала."""
    ok_l, _ = signaly._fil_trend(ist, vh, tiker, p, div, den)
    return ok_l & signaly._fil_rynok(ist, vh, p, den)


def modelirovat(raw, vh, resh, r, e, comm, maxh, a):
    """Позиция одной бумаги по барам [a, n): (pos, gross, kom, сделки (k, 4)); сделка = (бар входа, 1, gross, комиссия), как у автомата.

    Порядок внутри бара t: исполнение отложенного по открытию (e = 1: выход, вход) → выход по уровню внутри бара (high неисправленного >= U; открылся выше —
    по открытию) → доход до закрытия → выход по средней / по времени на закрытии (проверки — с бара после бара решения) → решение о входе на закрытии t.
    e = 0: сделка по закрытию t; e = 1: по открытию t+1 (в конце ряда не исполняется). Вход возможен после выхода на том же закрытии (две сделки)."""
    n = raw.n
    O, C, F = vh.o, vh.c, vh.c / raw.c
    dv = np.zeros(n) if vh.dv is None else vh.dv
    vys, otk, zakr = raw.h, raw.o, raw.c
    sma = ik.sma(zakr, r.okno) if r.vyhod == "srednyaya" else None
    pos, gross, kom, tr = np.zeros(n), np.zeros(n), np.zeros(n), []
    p, held, tg, tk, tbar, U, U_otl = 0.0, 0, 0.0, 0.0, 0, np.nan, np.nan
    p_close = p_open = False
    for t in range(a, n):
        ref = C[t - 1] if t > 0 else O[t]
        g = k = 0.0
        pn, zakryta = p, False
        if e == 1 and (p_close or p_open):
            if p != 0.0:
                x = p * np.log(O[t] / ref)
                g, tg = g + x, tg + x
            ref = O[t]
            if p_close and p != 0.0:
                k, p, zakryta = k + comm, 0.0, True
                tr.append((tbar, 1.0, tg, tk + comm))
            if p_open:
                p, k, tg, tk, tbar, held, U = 1.0, k + comm, 0.0, comm, t, 0, U_otl
            p_close = p_open = False
        if p != 0.0:
            held += 1
            if r.vyhod == "uroven" and vys[t] >= U:
                x = p * np.log((otk[t] if otk[t] >= U else U) * F[t] / ref)
                k, p, zakryta = k + comm, 0.0, True
                tr.append((tbar, 1.0, tg + x, tk + comm))
            else:
                x = p * np.log(C[t] / ref)
            g, tg = g + x, tg + x
        if p != 0.0 and ((r.vyhod == "srednyaya" and zakr[t] >= sma[t]) or (maxh > 0 and held >= maxh)):
            if e == 0:
                k, p, zakryta = k + comm, 0.0, True
                tr.append((tbar, 1.0, tg, tk + comm))
            else:
                p_close = True
        if p == 0.0 and t in resh:
            d, p0 = resh[t]
            if e == 0:
                p, k, tg, tk, tbar, held, U = 1.0, k + comm, 0.0, comm, t, 0, uroven(p0, d, r.cel)
            else:
                p_open, U_otl = True, uroven(p0, d, r.cel)
        dd = dividend_bara(pn, p, dv[t])
        if dd != 0.0:                 # дивиденд — к закрытой на этом баре сделке (выход по открытию / по уровню / по закрытию его сохраняет), иначе к открытой
            if zakryta:
                tr[-1] = (tr[-1][0], 1.0, tr[-1][2] + dd, tr[-1][3])
            else:
                tg += dd
            g += dd
        pos[t], gross[t], kom[t] = p, g, k
    if p != 0.0:
        tr.append((tbar, 1.0, tg, tk))
    return pos, gross, kom, np.array(tr, dtype=np.float64).reshape(-1, 4)


def baru(ist, sid, p, es, bumagi, comm, razgon, div, den, pa_pb):
    """(pos, gro, kom, sdel) как у `pokazateli_schet._baru`: каждый — {e: {тикер}}; сделки — со входом в [pa, pb) периода показателей."""
    r = p.razryv_div
    pos, gro, kom, sdel = ({e: {} for e in es} for _ in range(4))
    for t in bumagi:
        raw = ist.ryad(p.tf_vhoda, p.sessii, t, False, den)
        vh = ist.ryad(p.tf_vhoda, p.sessii, t, div, den)
        resh = resheniya(sobytiya(ist, t, raw), raw, dopusk(ist, vh, t, p, div, den), r)
        for e in es:
            x = modelirovat(raw, vh, resh, r, e, comm, p.vyhod.max_bar or 0, razgon)
            pos[e][t], gro[e][t], kom[e][t] = x[0], x[1], x[2]
            a, b = pa_pb[t]
            sdel[e][t] = [x[3][(x[3][:, 0] >= a) & (x[3][:, 0] < b)] if len(x[3]) else x[3]]
    return pos, gro, kom, sdel
