"""K7: окна отбора круга и показатели окна — по ячейкам куба (вся сетка сразу) и по позициям на лету (этапный поиск).

Правило окна — ОДНО место, `pravilo_okna` (тесты честности подменяют его мутантами «включает последнюю сессию Y−1» и «включает год Y»):
окно года Y = календарные годы y0…y_last минус последняя сессия y_last (K5: её доходность берёт цену первой сессии года Y).
Окно "fiks": y_last не зависит от Y — выбор один раз по окну до конца заданного года.
"""
import numpy as np

from . import otbor_kuba, tri_ispolneniya as isp


def pravilo_okna(kub, god, okno):
    """(y0, y_last, minus_posl): годы окна и признак «последняя сессия y_last исключена»."""
    pervyj = kub.goda[0]
    if okno[0] == "rash":
        return pervyj, god - 1, True
    if okno[0] == "n":
        return max(pervyj, god - okno[1]), god - 1, True
    if okno[0] == "fiks":
        return pervyj, okno[1], True
    raise ValueError(f"окно {okno}")


def okno_strok(kub, t, god, okno):
    """Строки окна [a0, E) в ряду бумаги."""
    y0, yl, minus = pravilo_okna(kub, god, okno)
    return kub.granicy_goda(t, y0)[0], kub.granicy_goda(t, yl)[1] - int(minus)


def _gi(kub, y0, yl):
    return [kub.goda.index(g) for g in range(y0, yl + 1)]


def summy_okna(kub, sid, t, god, okno, e, ic):
    """(n, S, S2) по всем комбинациям: сумма ячеек лет окна; без последней строки y_last, если правило так велит."""
    y0, yl, minus = pravilo_okna(kub, god, okno)
    yc, gi = kub.yach(sid, t), _gi(kub, y0, yl)
    y = np.asarray(yc[:, gi, e, ic, :]).sum(axis=1)
    n, s, s2 = y[:, 0], y[:, 1], y[:, 2]
    if minus:
        nl = np.asarray(yc[:, gi[-1], e, ic, 8])
        n, s, s2 = n - 1, s - nl, s2 - nl * nl
    return n, s, s2


def sharpe_vektor(kub, sid, t, god, okno, e, ic):
    """Шарп окна (K,) по суммам ячеек, округлён до 9 знаков: «сумма ячеек минус последняя строка» даёт шум 1e-16, который не должен
    решать ничьи между комбинациями с равным Шарпом окна (последняя строка зависит от цены первой сессии года Y)."""
    return np.round(isp.sharpe_iz_summ(*summy_okna(kub, sid, t, god, okno, e, ic)), 9)


EPS_GOD = 1e-12          # год «прибыльный», если чистая сумма > EPS_GOD (шум вычитания последней строки не делает ноль плюсом)


def summy_po_godam(kub, sid, t, god, okno, e, ic):
    """(K, лет) чистая сумма net по календарным годам окна (последний — без последней строки, если правило так велит)."""
    y0, yl, minus = pravilo_okna(kub, god, okno)
    yc, gi = kub.yach(sid, t), _gi(kub, y0, yl)
    x = np.array(yc[:, gi, e, ic, 1])
    if minus:
        x[:, -1] -= np.asarray(yc[:, gi[-1], e, ic, 8])
    return x


class OknoOkno(otbor_kuba.Okno):
    """Метрики комбинации на окне [a0, E) по правилу `pravilo_okna` — на лету по позициям куба: (Шарп, просадка, экспозиция %)."""

    def __init__(self, kub, sid, t, god, okno, e, ic):
        self.P, self.c = kub.poz(sid, t), kub.ceny(t)
        self.a0, self.E = okno_strok(kub, t, god, okno)
        self.e, self.comm = e, isp.KOMISSII[ic]
        self.kesh = {}


def prosadka_i_ekspoziciya(kub, sid, t, god, okno, e, ic, ks, blok=1024):
    """Просадка окна (≤ 0, накопленная сумма net) и экспозиция окна, % — для комбинаций ks; формулы как в `otbor_kuba.Okno`."""
    a0, E = okno_strok(kub, t, god, okno)
    P, c, comm = kub.poz(sid, t), kub.ceny(t), isp.KOMISSII[ic]
    ks = np.asarray(ks, int)
    dd, ex = np.zeros(len(ks)), np.zeros(len(ks))
    for i in range(0, len(ks), blok):
        k = ks[i:i + blok]
        p = np.asarray(P[k, :E], float)
        net = isp.chistaya(p, e, c["lr"][:E], c["lo"][:E], c["lc"][:E], comm)[:, a0:]
        cum = np.cumsum(net, axis=1)
        dd[i:i + blok] = (cum - np.maximum.accumulate(cum, axis=1)).min(axis=1)
        ex[i:i + blok] = np.count_nonzero(isp.v_pozicii(p, e)[:, a0:], axis=1) / net.shape[1] * 100
    return dd, ex
