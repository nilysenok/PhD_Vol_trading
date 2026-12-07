"""K13: автомат позиции одной бумаги по барам входа (numba). Медленная прозрачная копия — `avtomat_medl.py` (сверка тестом).

Исполнение e (PRAVILA_2.md, «Исполнение»): 0 — решение на закрытии бара t исполняется по закрытию t; 1 — по открытию t+1.
Стоп/цель/первый уровень срабатывают по high/low бара и исполняются по уровню, при разрыве — по открытию; стоп и цель в одном баре — стоп.
Бар, где позиция открыта по закрытию, дохода не приносит; при e=1 доход идёт с открытия t+1.
Комиссия `comm` на |Δпозиции| каждой сделки (вход, выход, частичный выход; выход и повторный вход на одном баре — обе).
Выходы по закрытию бара t: сигнал «к средней» (vyh), доля пути z (dolya), время (maxh); принудительное закрытие в конце отрезка (zakr).
Дивиденды (K16): необязательный массив `dv` — поправка дохода бара отсечки, начисляется позиции, удерживаемой с конца предыдущего бара (`dividendy.py`).
`yakor=True` — только для якоря к коду диссертации: стоп/цель исполняются по закрытию бара, комиссия — по |Δ позиции конца бара|.
Выход: pos[t] — позиция на конец бара, gross[t] — доход бара (сумма ln-движений по долям), kom[t] — комиссия бара; сделки (вход→полный выход):
tr[k] = (бар входа, направление, gross сделки, комиссия сделки).
"""
import numpy as np
from numba import njit

I_E, I_COMM, I_SL, I_TP, I_MAXH, I_PAUZA, I_DOLYA, I_Q, I_LVL, I_ZAKR, I_YAKOR = range(11)


def parametry(p, e, comm, zakr=False, yakor=False):
    """Вектор параметров автомата из набора правил p (variant.Pravila)."""
    y = p.vyhod
    ch = y.chastichnyj
    return np.array([e, comm, y.stop_atr or 0.0, y.cel_atr or 0.0, y.max_bar or 0, y.pauza,
                     y.srednyaya.doliya if y.srednyaya.tip == "doliya" else 0.0,
                     ch.doliya if ch else 0.0, ch.uroven_atr if ch else 0.0, 1.0 if zakr else 0.0, 1.0 if yakor else 0.0,
                     *([] if p.vhod_limit is None else [p.vhod_limit.x, float(p.vhod_limit.dnej)])])      # K37: при `vhod_limit` ещё x и dnej (индексы 11, 12); иначе вектор прежний, из 11 чисел


@njit(cache=True)
def _zapis(tr, k, tbar, tdir, tg, tk):
    if k < tr.shape[0]:
        tr[k, 0] = tbar
        tr[k, 1] = tdir
        tr[k, 2] = tg
        tr[k, 3] = tk
    return k + 1


def prognat(O, H, L, C, A, sig, vyh, zz, dop, a, b, par, pos, gross, kom, tr, dv=None):
    """Прогон по барам [a, b) с плоского состояния. Возвращает число сделок (в tr — первые min(k, len(tr)) строк).

    dv (K16) — поправка дохода бара отсечки дивиденда: позиция, удерживаемая с конца предыдущего бара, получает pos·dv[t] к доходу бара t
    (и к gross сделки); None — дивидендов нет, результат прежний побайтно."""
    dv = np.zeros(len(C)) if dv is None else np.ascontiguousarray(dv, dtype=np.float64)
    return _prognat(O, H, L, C, A, sig, vyh, zz, dop, a, b, par, pos, gross, kom, tr, dv)


@njit(cache=True)
def _prognat(O, H, L, C, A, sig, vyh, zz, dop, a, b, par, pos, gross, kom, tr, dv):
    e = int(par[0])
    comm = par[1]
    sl_m = par[2]
    tp_m = par[3]
    maxh = int(par[4])
    pauza = int(par[5])
    dolya = par[6]
    q = par[7]
    lvl = par[8]
    zakr = par[9] > 0.5
    yakor = par[10] > 0.5
    lim_x = par[11] if par.shape[0] > 12 else 0.0            # K37: лимитный вход — x (в долях ATR) и число баров действия заявки
    lim_n = int(par[12]) if par.shape[0] > 12 else 0
    limit = lim_x > 0.0
    ld = 0                                                   # направление стоящей заявки (0 — заявки нет), её цена, оставшиеся бары, ATR и z бара сигнала
    lz = 0.0
    lleft = 0
    l_ae = 0.0
    l_z0 = 0.0
    use_atr = sl_m > 0 or tp_m > 0 or lvl > 0 or limit
    p = 0.0
    dirn = 0.0
    ep = 0.0
    ae = 0.0
    slv = 0.0
    tpv = 0.0
    l1 = 0.0
    z0 = 0.0
    held = 0
    half = False
    cool = 0
    pend_exit = False
    pend_dir = 0
    pend_ae = 0.0
    pend_z0 = 0.0
    ntr = 0
    tg = 0.0
    tk = 0.0
    tbar = 0
    tdir = 0.0
    intr = False
    for t in range(a, b):
        ref = C[t - 1] if t > 0 else O[t]
        pst = p
        g = 0.0
        k = 0.0
        if cool > 0:
            cool -= 1
        if dv[t] != 0.0 and p != 0.0:
            x = p * dv[t]
            g += x
            tg += x
        if e == 1 and (pend_exit or pend_dir != 0):
            if p != 0.0:
                x = p * np.log(O[t] / ref)
                g += x
                tg += x
            ref = O[t]
            if pend_exit and p != 0.0:
                x = abs(p) * comm
                k += x
                tk += x
                ntr = _zapis(tr, ntr, tbar, tdir, tg, tk)
                intr = False
                p = 0.0
            if pend_dir != 0 and p == 0.0:
                p = float(pend_dir)
                dirn = p
                k += comm
                tg = 0.0
                tk = comm
                tbar = t
                tdir = p
                intr = True
                ep = O[t]
                ae = pend_ae
                z0 = pend_z0
                held = 0
                half = False
                slv = ep - dirn * sl_m * ae
                tpv = ep + dirn * tp_m * ae
                l1 = ep + dirn * lvl * ae
            pend_exit = False
            pend_dir = 0
        stoyala = ld != 0                                    # K37: заявка стояла на этом баре (новая заявка — не раньше следующего)
        fill = False
        if stoyala:
            if ld > 0:
                kosn = L[t] <= lz
            else:
                kosn = H[t] >= lz
            if kosn:                                         # исполнена по цене заявки, при открытии за ней — по открытию; выход на этом баре не проверяется
                pr = min(lz, O[t]) if ld > 0 else max(lz, O[t])
                p = float(ld)
                dirn = p
                k += comm
                tg = 0.0
                tk = comm
                tbar = t
                tdir = p
                intr = True
                ep = pr
                ae = l_ae
                z0 = l_z0
                held = 0
                half = False
                slv = ep - dirn * sl_m * ae
                tpv = ep + dirn * tp_m * ae
                l1 = ep + dirn * lvl * ae
                x = p * np.log(C[t] / pr)
                g += x
                tg += x
                fill = True
                ld = 0
            else:
                lleft -= 1
                if lleft == 0:
                    ld = 0
        if p != 0.0 and not fill:
            held += 1
            if dirn > 0:
                hit_sl = sl_m > 0 and L[t] <= slv
                hit_tp = tp_m > 0 and H[t] >= tpv
            else:
                hit_sl = sl_m > 0 and H[t] >= slv
                hit_tp = tp_m > 0 and L[t] <= tpv
            if hit_sl or hit_tp:
                if hit_sl:
                    x_ = slv
                else:
                    x_ = tpv
                if yakor:
                    x_ = C[t]
                elif dirn > 0:
                    x_ = min(x_, O[t]) if hit_sl else max(x_, O[t])
                else:
                    x_ = max(x_, O[t]) if hit_sl else min(x_, O[t])
                x = p * np.log(x_ / ref)
                g += x
                tg += x
                x = abs(p) * comm
                k += x
                tk += x
                ntr = _zapis(tr, ntr, tbar, tdir, tg, tk)
                intr = False
                p = 0.0
                if hit_sl:
                    cool = pauza
            else:
                if q > 0 and not half:
                    if dirn > 0:
                        hit1 = H[t] >= l1
                    else:
                        hit1 = L[t] <= l1
                    if hit1:
                        x_ = max(l1, O[t]) if dirn > 0 else min(l1, O[t])
                        x = p * np.log(x_ / ref)
                        g += x
                        tg += x
                        ref = x_
                        ps = dirn * q
                        x = abs(ps) * comm
                        k += x
                        tk += x
                        p = p - ps
                        half = True
                x = p * np.log(C[t] / ref)
                g += x
                tg += x
        last = zakr and t == b - 1
        want = False
        if p != 0.0 and not fill:
            if vyh[t]:
                want = True
            elif maxh > 0 and held >= maxh:
                want = True
            elif dolya > 0 and not np.isnan(zz[t]):
                thr = (1.0 - dolya) * z0
                if dirn > 0 and zz[t] >= thr:
                    want = True
                elif dirn < 0 and zz[t] <= thr:
                    want = True
        if last:
            if p != 0.0:
                x = abs(p) * comm
                k += x
                tk += x
                ntr = _zapis(tr, ntr, tbar, tdir, tg, tk)
                intr = False
                p = 0.0
        else:
            ok_atr = (not use_atr) or (A[t] == A[t] and A[t] > 0)
            if e == 0:
                if want and p != 0.0:
                    x = abs(p) * comm
                    k += x
                    tk += x
                    ntr = _zapis(tr, ntr, tbar, tdir, tg, tk)
                    intr = False
                    p = 0.0
                if limit:                                    # K37: вместо входа по рынку — заявка Z = C_t − dir·x·ATR_t на lim_n следующих баров
                    if p == 0.0 and cool == 0 and dop[t] and sig[t] != 0 and ok_atr and not stoyala:
                        ld = int(sig[t])
                        lz = C[t] - ld * lim_x * A[t]
                        lleft = lim_n
                        l_ae = A[t]
                        l_z0 = zz[t]
                elif p == 0.0 and cool == 0 and dop[t] and sig[t] != 0 and ok_atr:
                    p = float(sig[t])
                    dirn = p
                    k += comm
                    tg = 0.0
                    tk = comm
                    tbar = t
                    tdir = p
                    intr = True
                    ep = C[t]
                    ae = A[t] if A[t] == A[t] else 0.0
                    z0 = zz[t]
                    held = 0
                    half = False
                    slv = ep - dirn * sl_m * ae
                    tpv = ep + dirn * tp_m * ae
                    l1 = ep + dirn * lvl * ae
            else:
                if want:
                    pend_exit = True
                if (p == 0.0 or want) and cool == 0 and dop[t] and sig[t] != 0 and ok_atr:
                    if limit:                                # K37: заявка со следующего бара (выход, если он ждёт, исполнится по открытию раньше)
                        if not stoyala:
                            ld = int(sig[t])
                            lz = C[t] - ld * lim_x * A[t]
                            lleft = lim_n
                            l_ae = A[t]
                            l_z0 = zz[t]
                    else:
                        pend_dir = int(sig[t])
                        pend_ae = A[t] if A[t] == A[t] else 0.0
                        pend_z0 = zz[t]
        pos[t] = p
        gross[t] = g
        kom[t] = abs(p - pst) * comm if yakor else k
    if intr:
        ntr = _zapis(tr, ntr, tbar, tdir, tg, tk)
    return ntr


def zapusk(nab, dop, a, b, par):
    """Прогон набора nab (signaly.Nabor) на [a, b); dop — bool-массив допуска входов. Возвращает (pos, gross, kom, сделки (k, 4))."""
    n = len(nab.c)
    pos, gross, kom = np.zeros(n), np.zeros(n), np.zeros(n)
    tr = np.zeros((max(b - a, 0) + 2, 4))
    k = prognat(nab.o, nab.h, nab.l, nab.c, nab.atr, nab.sig, nab.vyh, nab.zz, np.ascontiguousarray(dop, dtype=np.bool_),
                a, b, par, pos, gross, kom, tr, nab.dv)
    return pos, gross, kom, tr[:k]
