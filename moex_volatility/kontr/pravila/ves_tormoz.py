"""K59: поле `ves.tormoz` — тормоз по просадке: если текущая просадка ряда стратегии на закрытие дня D−1 не меньше `prosadka` (в процентах), вес каждой сделки дня D умножается на `koef`.

Контракт — `KARTOCHKA_42.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K59».
Ряд — тот же, по которому считается показатель «Просадка» (`metriki.metriki_bumagi`): у каждой бумаги дневной net (доход минус комиссия по барам дня, с фактическими весами сделок и `ves.mnozhitel`),
накопленная сумма, просадка = наибольшее прошлое значение накопленной суммы минус текущее (`tekushchaya`: её наибольшее значение × 100 и есть «Просадка» бумаги); П(D−1) — среднее текущих просадок
всех бумаг набора на закрытие дня D−1, в процентах (как «Просадка» стратегии — среднее по бумагам). Ряд ведётся с первого бара периода показателей бумаги (`pa_pb`), а не с начала данных.
Счёт последовательный по дням входа: вес дня D берёт ряд по сделкам дней до D (с их весами), затем сделки дня D добавляются в ряд. День D в П не входит.
Базовый вес дня (`ves.posle`, `ves.na_den`) считается независимо от тормоза и умножается на `koef`. Подсчёт и вызов — `ves_dnya.py`.
"""
import math
from dataclasses import dataclass

import numpy as np

from . import obshchee_k53 as ob, vnutridnevnye as vn

DOPUSTIMO = {
    "ves.tormoz.prosadka": "число > 0, % (K59; блок tormoz — два ключа обязательны; только при блоке razryv_otkr с maks_signalov; совместимо с ves.mnozhitel, ves.posle, ves.po_sigme, porog_storon, zapret_korotkih, ili, "
                           "zapas_do_celi, maks_signalov; несовместимо с ves.po_sile, ves.storony, ves.na_den, razryv_otkr.cel2, dolya_oborota и прочими необязательными полями блока) — порог просадки: если П(D−1) ≥ prosadka, "
                           "вес сделок дня D умножается на koef; П — средняя по бумагам текущая просадка ряда показателя «Просадка» на закрытие дня D−1 (день D не входит), ряд — с начала периода показателей",
    "ves.tormoz.koef": "число > 0 (K59) — множитель веса сделок дня при П(D−1) ≥ prosadka (вместе с mnozhitel и posle); mnozhitel · max(1, koef) · maks_signalov ≤ 17 (при posle и po_sigme — с их множителями)",
}


@dataclass(frozen=True)
class Tormoz:
    prosadka: float         # без умолчаний: пропущенный ключ — ошибка загрузки
    koef: float


def proverit(p, imya, v, m, rukavov):
    """Ошибки загрузки `ves.tormoz` ≠ null (вызов из `ves.proverit`; m — `maks_signalov` набора правил, rukavov — 17); v(условие, сообщение) бросает VariantOshibka."""
    r, d, b = p.ves, f"{imya}.ves.tormoz", p.razryv_otkr
    t = r.tormoz
    v(not isinstance(t.prosadka, bool) and math.isfinite(t.prosadka) and t.prosadka > 0, f"{d}.prosadka: {t.prosadka!r} (нужно число > 0)")
    v(not isinstance(t.koef, bool) and math.isfinite(t.koef) and t.koef > 0, f"{d}.koef: {t.koef!r} (нужно число > 0)")
    v(math.isfinite(r.mnozhitel) and r.mnozhitel >= 1, f"{imya}.ves.mnozhitel: {r.mnozhitel!r} (при tormoz нужно число ≥ 1)")
    v(r.po_sile is None and r.storony is None and r.na_den is None, f"{d}: при ves.po_sile, ves.storony, ves.na_den не определено")
    v(b is not None, f"{d}: только при блоке razryv_otkr")
    if b is None:
        return
    ob.obshchie(p, b, d, v, "ves.tormoz")
    v(b.cel2 is None and b.dolya_oborota is None, f"{d}: при razryv_otkr.cel2, dolya_oborota не определено")
    v(m is not None, f"{d}: нужен razryv_otkr.maks_signalov")
    if m is not None and math.isfinite(t.koef) and math.isfinite(r.mnozhitel):
        itog = r.mnozhitel * max(1.0, t.koef) * m
        if r.posle is not None and math.isfinite(r.posle.koef):
            itog *= max(1.0, r.posle.koef)
        if r.po_sigme is not None and math.isfinite(r.po_sigme.predel):
            itog *= r.po_sigme.predel
        v(itog <= rukavov * (1 + 1e-12), f"{d}: mnozhitel · max(1, koef) · maks_signalov (с множителями posle, po_sigme) = {itog:g} > {rukavov} (сумма позиций больше 100 % капитала)")


def tekushchaya(net):
    """Ряд текущей просадки по дневному net бумаги: накопленная сумма — наибольшее прошлое значение накопленной суммы минус текущее; его наибольшее значение × 100 — `prosadka_pct` показателя."""
    cum = np.cumsum(np.asarray(net, dtype=float))
    return np.maximum.accumulate(cum) - cum


def prosadka_na(net, start, i):
    """П на закрытие дня с номером i − 1 (день i не входит), %: среднее по бумагам текущей просадки ряда net[бумага, день] с первого дня start[бумага] (None — ряда нет)."""
    dd = [float(tekushchaya(net[j, s:i])[-1]) if s is not None and s < i else 0.0 for j, s in enumerate(start)]
    return 100.0 * float(np.mean(dd)) if dd else 0.0


def dobavit(netj, vh, a, s, w, mn, comm, lo):
    """Дневной net сделки s бумаги (вес сделки умножен на w, затем на `mn` = `ves.mnozhitel`) — в строку netj; только бары с номером ≥ a (период показателей). Расчёт — `vnutridnevnye.raschet`."""
    x = vn.raschet(vh, [(*s[:5], (s[5] if len(s) > 5 else 1.0) * w, *s[6:])], comm)
    n = x[1] - x[2]
    i = np.flatnonzero(n != 0.0)
    i = i[i >= a]
    np.add.at(netj, vh.t[i] // vn.SUTKI - lo, mn * n[i])


def schet(tor, mn, ryady, po_dnyam, comm, baza, pa_pb):
    """(вес по дням, net, start): ryady — {тикер: ряд}, po_dnyam — {день входа (целые сутки): [(тикер, сделка)]}, baza — {день: базовый вес} (нет дня — 1), pa_pb — {тикер: (a, b)} границы периода показателей.
    net — матрица дневного net (бумаги × календарные сутки от lo), start — первый столбец ряда каждой бумаги (None — нет баров периода). Вес дня = базовый · koef при П ≥ prosadka."""
    imena = [t for t in ryady if ryady[t].n]
    if not imena or not po_dnyam:
        return {}, np.zeros((0, 0)), []
    lo = min(int(ryady[t].t[0] // vn.SUTKI) for t in imena)
    hi = max(int(ryady[t].t[-1] // vn.SUTKI) for t in imena)
    net = np.zeros((len(imena), hi - lo + 1))
    start = [int(ryady[t].t[pa_pb[t][0]] // vn.SUTKI) - lo if pa_pb[t][0] < ryady[t].n else None for t in imena]
    ves = {}
    for D in sorted(po_dnyam):
        tormozim = prosadka_na(net, start, D - lo) >= tor.prosadka
        ves[D] = baza.get(D, 1.0) * (tor.koef if tormozim else 1.0)
        for t, s in po_dnyam[D]:
            dobavit(net[imena.index(t)], ryady[t], pa_pb[t][0], s, ves[D], mn, comm, lo)
    return ves, net, start


def vesa(tor, mn, ryady, po_dnyam, comm, baza, pa_pb):
    """{день: вес сделки} — первый результат `schet`."""
    return schet(tor, mn, ryady, po_dnyam, comm, baza, pa_pb)[0]
