"""K61: общее для тестов `test_kontr_pr_k61_*` — синтетика `razryv_otkr.dobor`, `razryv_otkr.tolpa` (10-минутные бары руками, помощники K28, K48, K49, K51, K60). Сети и настоящих данных нет.

Добор (одна бумага AFLT): история `K.ISTORIYA`, C(D−1) = 101, день D = 6 (бары 72…83), длинная сделка: открытие `T49.VNIZ`, цель U = `T49.U_DL`, G = 101 − VNIZ; `den(**bary)` — день D из n плоских баров на открытии,
bary — замены баров {'b2': (o, h, l, c)}; `uroven(a)` — уровень добора длинной сделки при e = 0 (E = VNIZ): VNIZ − a·G. Короткая — зеркально (`VVERH`, `den_kr`).
Людные дни (17 бумаг): бумаги с разным σ (`istoriya(amp)` — закрытия 100 / 100 + amp попеременно), день D = 24: открытие с заданным |z| (`kontr_pr_k60.dni_zakr`); `mir(z, amp)` — {тикер: дни}.
"""
import math

import numpy as np

import kontr_pr_k28 as K
import kontr_pr_k48 as T48
import kontr_pr_k49 as T49
import kontr_pr_k51 as T
import kontr_pr_k60 as H60
from moex_volatility.kontr.pravila import razryv_otkr

BUMAGI = T.BUMAGI
NB = K.NB
BAR_D = 6 * NB                                       # номер первого бара дня D (короткая история)
G = 101.0 - T49.VNIZ                                 # размер разрыва в цене (вниз; у короткой — T49.VVERH − 101)
G_KR = T49.VVERH - 101.0


def uroven(a, kratko=False):
    """Уровень добора при e = 0 (E — открытие дня): длинная VNIZ − a·G, короткая VVERH + a·G."""
    return T49.VVERH + a * G_KR if kratko else T49.VNIZ - a * G


def den(n=NB, kratko=False, **bary):
    """День D из n плоских баров на открытии (VNIZ у длинной, VVERH у короткой); bary — {'b2': (o, h, l, c)} — замены баров (после замены закрытие бара не переносится: плоские бары сохраняют открытие)."""
    o = T49.VVERH if kratko else T49.VNIZ
    b = {int(k[1:]): v for k, v in bary.items()}
    return [b.get(i, (o, o, o, o)) for i in range(n)]


def dni(d, n_istor=None):
    """История `K.ISTORIYA` (плоские дни по NB баров, при n_istor — по n_istor баров) + день D = d."""
    return [K.pl(c, n_istor or NB) for c in K.ISTORIYA] + [d]


def pravila(dobor=None, sid="S1", pr_kw=None, **kw):
    """Набор правил S1 (`z`, окно 5, порог 1,5, цель 0,5, `maks_signalov` 5) с `dobor`; kw — замены полей блока."""
    return T49.pravila(sid=sid, pr_kw=pr_kw, **({"dobor": dobor} if dobor is not None else {}), **kw)


def sdelki(dd, p, e=0, modul=razryv_otkr):
    """Сделки AFLT блока `modul.sdelki`: [(бар входа, цена входа, бар выхода, цена выхода, сторона[, размер, True])]."""
    return T49.sd(K.istochnik(dd), p, e, modul)


def raschet(dd, p, e=0, comm=K.COMM):
    """(pos, gross, kom, сделки (k, 4)) `vnutridnevnye.raschet` по сделкам блока AFLT."""
    from moex_volatility.kontr.pravila import vnutridnevnye as vn
    ist = K.istochnik(dd)
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    return vn.raschet(vh, sdelki(dd, p, e), comm)


def kopiya(modul, staroe=None, novoe=None, **zamena):
    return H60.kopiya(modul, staroe, novoe, **zamena)


# --- людные дни -------------------------------------------------------------------------------------------------------------------------------------

def istoriya(amp):
    """24 закрытия: 100 / 100 + amp попеременно (последнее — 100 + amp); σ растёт с amp."""
    return [100.0 + (amp if i % 2 else 0.0) for i in range(24)]


def mir(z, amp=None, storona=None, c_d=None):
    """{тикер: дни} 17 бумаг: у названных в z (тикер → |z|) — разрыв вниз (storona[тикер] = +1 — вверх) с |z| = z при истории amp[тикер] (по умолчанию 1,0); у остальных — без разрыва."""
    out = {}
    for t in BUMAGI:
        zakr = istoriya((amp or {}).get(t, 1.0))
        if t in z:
            out[t] = H60.dni_zakr(zakr, z[t], (storona or {}).get(t, -1), (c_d or {}).get(t))
        else:
            out[t] = [K.pl(c) for c in zakr] + [K.pl(zakr[-1])]
    return out


def torg(dni_, p, e=0, modul=razryv_otkr):
    """{тикер: сторона} сделок дня D = 24 блока `razryv_otkr.baru` по 17 бумагам (полный путь: допуск, `maks_signalov`, `tolpa`, вес)."""
    x = T.baru17(T.istochnik(dni_), p, modul, es=(e,))
    dnya = lambda a: (a[:, 0] >= NB * 24) & (a[:, 0] < NB * 25)
    return {t: float(a[0][dnya(a[0])][0, 1]) for t, a in x[3][e].items() if len(a[0]) and dnya(a[0]).any()}


def tikery_po_z(spisok):
    """Первые len(spisok) тикеров состава — {тикер: z} по списку z."""
    return {t: z for t, z in zip(BUMAGI, spisok)}
