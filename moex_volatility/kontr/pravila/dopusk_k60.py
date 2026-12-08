"""K60: допуск баров полей круга 43 — `bez_bumag`, `sklonnost`, `filtr_korotkih` (вызывается из `vnutridnevnye.dopusk`; тикер известен только там).

Допуск действует на бары, где сделка могла бы открыться (в том числе вход второго дня): отбор после `maks_signalov` (счёт сигналов допуска не знает) и до остальных отборов бумаги — результат тот же, что
у отбора после `zapas_do_celi`: отброшенный сигнал не открывает сделку и не занимает бумагу.
"""
import numpy as np

from . import bez_bumag, filtr_korotkih, sklonnost, vnutridnevnye as vn


def primenit(ist, vh, tiker, p, den, ok_l, ok_s):
    """(длинная, короткая) допуска баров с учётом трёх полей K60; все null — те же массивы."""
    r = p.razryv_otkr
    if r is None or (r.bez_bumag is None and r.sklonnost is None and r.filtr_korotkih is None):
        return ok_l, ok_s
    if bez_bumag.isklyucheno(r, tiker):
        return np.zeros_like(ok_l), np.zeros_like(ok_s)
    if r.sklonnost is not None:
        sk = sklonnost.maska(vh, vn.Dni(vh), r.sklonnost)
        ok_l, ok_s = ok_l & sk, ok_s & sk
    if r.filtr_korotkih is not None:
        ok_s = ok_s & filtr_korotkih.maska(ist, vh, p, den)
    return ok_l, ok_s
