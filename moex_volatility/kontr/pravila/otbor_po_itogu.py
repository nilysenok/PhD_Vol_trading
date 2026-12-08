"""K57: поле `razryv_otkr.otbor_po_itogu` — отбор бумаг по прошлому итогу правила в этой бумаге.

Контракт — `KARTOCHKA_40.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K57».
Теневые сделки — сделки той же стратегии при том же исполнении без этого поля (после всех прочих отборов; тот же `razryv_otkr.sdelki`, не копия расчёта), на единицу веса, после комиссии.
Для бумаги i в день D: n_i — число теневых сделок бумаги в днях раньше D (с начала данных ряда, разгон входит), R_i — их суммарный результат. Сделка открывается, если n_i < m либо R_i > 0.
Теневые сделки ведутся и по пропущенным бумагам. Отбор — последним, после `maks_signalov` и `zapas_do_celi`. День D в итог не входит: сделки внутридневные, итог по дням раньше D известен до открытия D.
"""
import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from . import obshchee_k53 as ob, vnutridnevnye as vn

DOPUSTIMO = {
    "razryv_otkr.otbor_po_itogu.min_sdelok": "целое 1..1000 или блок otbor_po_itogu = null (K57; блок — один ключ обязателен; совместимо с ves.mnozhitel, ves.posle, ves.po_sigme, porog_storon, zapret_korotkih, ili, zapas_do_celi, "
                                             "maks_signalov; несовместимо с pauza_bumagi, ves.po_sile, ves.storony, ves.na_den, cel2, dolya_oborota и прочими необязательными полями блока) — сделка бумаги в день D открывается, "
                                             "если теневых сделок бумаги в днях раньше D меньше значения либо их суммарный результат на единицу веса после комиссии больше нуля; теневые сделки — той же стратегии "
                                             "при том же исполнении без этого поля (ведутся и по пропущенным бумагам); счёт с начала данных; нулевой итог — сделки нет; отбор после maks_signalov и zapas_do_celi",
}


@dataclass(frozen=True)
class OtborPoItogu:
    min_sdelok: int         # без умолчаний: пропущенный ключ — ошибка загрузки


def proverit(p, r, d, v):
    """Ошибки загрузки `otbor_po_itogu` блока r набора правил p (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    o = r.otbor_po_itogu
    if o is None:
        return
    m = o.min_sdelok
    v(not isinstance(m, bool) and isinstance(m, int) and 1 <= m <= 1000, f"{d}.otbor_po_itogu.min_sdelok: {m!r} (целое 1..1000)")
    v(r.pauza_bumagi is None, f"{d}.otbor_po_itogu: при pauza_bumagi не определено")
    v(r.cel2 is None and r.dolya_oborota is None, f"{d}.otbor_po_itogu: при cel2, dolya_oborota не определено")
    v(p.ves is None or p.ves.na_den is None, f"{d}.otbor_po_itogu: при ves.na_den не определено")
    ob.obshchie(p, r, d, v, "otbor_po_itogu")


def teni(sdelki, vh, d, dop, p, e, razgon, ind, chislo, comm):
    """(дни теневых сделок (номер дня ряда), результат каждой: доход минус комиссия при весе 1) — тот же `sdelki` набора правил без `otbor_po_itogu` и без `ves`."""
    if comm is None:
        raise ValueError("razryv_otkr.otbor_po_itogu требует комиссию (razryv_otkr.baru)")
    r = dataclasses.replace(p.razryv_otkr, otbor_po_itogu=None)
    sd = sdelki(vh, d, dop, dataclasses.replace(p, razryv_otkr=r, ves=None), e, razgon, ind, chislo)
    dni = np.array([int(np.searchsorted(d.nach, s[0], side="right")) - 1 for s in sd], dtype=np.int64)
    res = np.array([float(x[2]) - float(x[3]) for x in (vn.raschet(vh, [s[:5]], comm)[3][0] for s in sd)], dtype=np.float64)
    return dni, res


def mozhno(tn, k, m):
    """True — сделка дня k (номер дня ряда) открывается: теневых сделок в днях раньше k меньше m либо их суммарный результат > 0 (нуль — нет)."""
    dni, res = tn
    do = dni < k
    return int(do.sum()) < m or math.fsum(res[do].tolist()) > 0.0
