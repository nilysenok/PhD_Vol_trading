"""K25: расчёт блока `rang` — состав по неделям, позиции, комиссия, дневные массивы для `pokazateli_schet._baru`.

День отбора L(W) — последний день недели в календаре индекса (`nedelya.dni_L`, последняя неделя ряда не закрыта). Оценка и допуск дня L(W) берут только
бары ≤ L(W) (бумаги, индекса); исполнение «открытие t+1» берёт открытие следующего бара, в отбор оно не входит. Фильтры `trend`, `rynok`, `dop.*`,
`obem.*` — функции дневного сигнала (`signaly._fil_*`) на баре L(W). Определения — `DVIZHOK.md`, «Дополнение K25».
Позиции: цель 1 у выбранных, 0 у остальных; выбранная снова бумага остаётся без сделки и комиссии; комиссия — только на изменение позиции.
"""
import numpy as np

from . import nedelya, rang as rg, signaly, variant

SUTKI = nedelya.SUTKI


def _dopusk(ist, ryad, ticker, p, div, den):
    """Допуск на каждом баре ряда бумаги по фильтрам дневного сигнала (длинная сторона)."""
    ed = np.ones(ryad.n, dtype=bool)
    cl, _ = signaly._fil_dop(ryad, p, ed, ed)
    cl, _ = signaly._fil_obem(ryad, p, cl, ed)
    ok_l, _ = signaly._fil_trend(ist, ryad, ticker, p, div, den)
    return cl & ok_l & signaly._fil_rynok(ist, ryad, p, den)


def zakrytye_nedeli(ist, p, den):
    """[L(W)] — дни отбора (дни от эпохи) по возрастанию: закрытые недели календаря индекса."""
    L, posl = nedelya.dni_L(ist.indeks("1d", p.sessii, den).t // SUTKI)
    return [L[w] for w in sorted(L) if w != posl]


def sostav(ist, sid, p, bumagi, div, den):
    """[(L(W), {тикеры с баром в L(W)}, [выбранные тикеры])] по закрытым неделям. Все оценки — по барам ≤ L(W)."""
    r = p.rang
    ryady = {t: ist.ryad(p.tf_vhoda, p.sessii, t, div, den) for t in bumagi}
    dni = {t: ryady[t].t // SUTKI for t in bumagi}
    dop = {t: _dopusk(ist, ryady[t], t, p, div, den) for t in bumagi}
    poryadok = {t: (variant.BUMAGI.index(t) if t in variant.BUMAGI else len(variant.BUMAGI) + i) for i, t in enumerate(bumagi)}
    Ls = zakrytye_nedeli(ist, p, den)
    out = []
    for i, Ld in enumerate(Ls):
        est, ocen, dopusk = set(), {}, {}
        for t in bumagi:
            k = int(np.searchsorted(dni[t], Ld, side="left"))
            if k >= len(dni[t]) or dni[t][k] != Ld:
                continue
            est.add(t)
            dopusk[t] = bool(dop[t][k])
            if r.sila == "polosa":
                ocen[t] = rg.ocenka_polosa(ryady[t].c, k, r.sila_okno)
            elif i >= r.okno:
                k0 = int(np.searchsorted(dni[t], Ls[i - r.okno], side="right")) - 1
                ocen[t] = rg.ocenka_z(ryady[t].c, k, k0, r.sila_okno)
        out.append((Ld, est, rg.otbor(ocen, dopusk, r.n, r.porog, poryadok)))
    return out


def raspisanie(dni, sost, tiker):
    """({индекс бара L(W): 1 | 0 — цель после отбора}, {индексы баров, на которых закрывается бумага без бара в L(W)}) для одной бумаги."""
    sel, pozdno = {}, set()
    for Ld, est, vyb in sost:
        k = int(np.searchsorted(dni, Ld, side="left"))
        if tiker in est:
            sel[k] = 1 if tiker in vyb else 0
        elif int(np.searchsorted(dni, Ld, side="right")) < len(dni):
            pozdno.add(int(np.searchsorted(dni, Ld, side="right")))
    return sel, pozdno


def modelirovat(O, C, dv, sel, pozdno, e, comm, maxh, a):
    """Позиция одной бумаги по барам [a, n). Возвращает (pos, gross, kom, сделки (k, 4)); сделка = (бар входа, 1, gross, комиссия), как у автомата.

    e = 0 — исполнение по закрытию бара решения; e = 1 — по открытию следующего бара. max_bar: бар входа при e = 0 не считается, при e = 1 первый
    бар входа считается. В день отбора бумага, ещё стоящая в позиции и выбранная снова, остаётся (счёт баров заново); вышедшая по времени раньше —
    новая покупка только в день отбора."""
    n = len(C)
    pos, gross, kom, tr = np.zeros(n), np.zeros(n), np.zeros(n), []
    p, held, tg, tk, tbar = 0.0, 0, 0.0, 0.0, 0
    p_close = p_open = False
    for t in range(a, n):
        ref = C[t - 1] if t > 0 else O[t]
        g = k = 0.0
        if dv[t] != 0.0 and p != 0.0:
            g += p * dv[t]
            tg += p * dv[t]
        zakryt = p_close or (e == 1 and t in pozdno)
        if e == 1 and (zakryt or p_open):
            if p != 0.0:
                x = p * np.log(O[t] / ref)
                g += x
                tg += x
            ref = O[t]
            if zakryt and p != 0.0:
                k += comm
                tr.append((tbar, 1.0, tg, tk + comm))
                p = 0.0
            if p_open and p == 0.0:
                p, k, tg, tk, tbar, held = 1.0, k + comm, 0.0, comm, t, 0
            p_close = p_open = False
        if p != 0.0:
            held += 1
            x = p * np.log(C[t] / ref)
            g += x
            tg += x
        if e == 0 and t in pozdno and p != 0.0:
            k += comm
            tr.append((tbar, 1.0, tg, tk + comm))
            p = 0.0
        hotet_zakryt, hotet_otkryt = maxh > 0 and p != 0.0 and held >= maxh, False
        if t in sel:
            if p != 0.0:
                hotet_zakryt = not sel[t]
                held = 0 if sel[t] else held
            else:
                hotet_otkryt = bool(sel[t])
        if e == 0:
            if hotet_zakryt:
                k += comm
                tr.append((tbar, 1.0, tg, tk + comm))
                p = 0.0
            if hotet_otkryt:
                p, k, tg, tk, tbar, held = 1.0, k + comm, 0.0, comm, t, 0
        else:
            p_close, p_open = hotet_zakryt, hotet_otkryt
        pos[t], gross[t], kom[t] = p, g, k
    if p != 0.0:
        tr.append((tbar, 1.0, tg, tk))
    return pos, gross, kom, np.array(tr, dtype=np.float64).reshape(-1, 4)


def baru(ist, sid, p, es, bumagi, comm, razgon, div, den, pa_pb):
    """(pos, gro, kom, sdel) как у `pokazateli_schet._baru`: каждый — {e: {тикер}}; сделки — со входом в [pa, pb) периода показателей."""
    sost = sostav(ist, sid, p, bumagi, div, den)
    ryady = {t: ist.ryad(p.tf_vhoda, p.sessii, t, div, den) for t in bumagi}
    pos, gro, kom, sdel = ({e: {} for e in es} for _ in range(4))
    for t in bumagi:
        r = ryady[t]
        sel, pozdno = raspisanie(r.t // SUTKI, sost, t)
        dv = np.zeros(r.n) if r.dv is None else r.dv
        for e in es:
            x = modelirovat(r.o, r.c, dv, sel, pozdno, e, comm, p.vyhod.max_bar or 0, razgon)
            pos[e][t], gro[e][t], kom[e][t] = x[0], x[1], x[2]
            a, b = pa_pb[t]
            sdel[e][t] = [x[3][(x[3][:, 0] >= a) & (x[3][:, 0] < b)] if len(x[3]) else x[3]]
    return pos, gro, kom, sdel
