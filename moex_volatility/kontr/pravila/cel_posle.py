"""K51: поле `razryv_otkr.cel_posle` — цель, сближающаяся со временем.

Контракт — `KARTOCHKA_35.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K51».
До бара смены (первый бар дня с началом не раньше `vremya`; при полном дне — бар с началом `vremya`) действует уровень блока U = O + cel·(C(D−1) − O); с бара смены включительно —
U′ = O + c·(C(D−1) − O), c < cel (ближе к цене входа). Бар смены открылся не хуже U′ — выход по открытию этого бара (правило `urovni`), иначе по U′. Остановки нет (`stop` — ошибка загрузки).
"""
import math
from dataclasses import dataclass

import numpy as np

from . import obshchee_k51 as ob, vnutridnevnye as vn

DOPUSTIMO = {
    "razryv_otkr.cel_posle.vremya": "строка ЧЧ:ММ (K51; блок cel_posle — оба ключа обязательны; нужен cel блока; несовместимо с cel_storon, ves.storony, oborot_rang, mediana_maks, otn_10, vtoroj_den, uderzhanie_dnej, povtor, "
                                    "limit, podtverzhdenie, stop, maks_signalov_storony, sila = diapazon, ves.po_sile) — начало 10-минутного бара основной сессии: с него (включительно) действует цель cel_posle.cel",
    "razryv_otkr.cel_posle.cel": "число (0, cel блока) (K51) — доля разрыва для уровня U′ = O + cel_posle.cel·(C(D−1) − O) с бара смены; меньше cel блока — цель ближе к цене входа; "
                                 "бар смены открылся не хуже U′ — выход по открытию этого бара",
}


@dataclass(frozen=True)
class CelPosle:
    vremya: str             # без умолчаний: пропущенный ключ — ошибка загрузки
    cel: float


def proverit(p, r, d, v):
    """Ошибки загрузки `cel_posle` набора правил p с блоком r (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    c = r.cel_posle
    if c is None:
        return
    ob.obshchie(p, d + ".cel_posle", v, "cel_posle")
    v(vn.vremya(c.vremya) is not None, f"{d}.cel_posle.vremya: {c.vremya!r} (ЧЧ:ММ — начало 10-минутного бара основной сессии)")
    v(r.cel is not None, f"{d}.cel_posle: нужна цель cel блока")
    v(math.isfinite(c.cel) and c.cel > 0 and (r.cel is None or c.cel < r.cel), f"{d}.cel_posle.cel: {c.cel!r} (нужно число в (0, cel блока = {r.cel!r}))")
    v(r.cel_storon is None and r.otn_10 is None, f"{d}.cel_posle: при cel_storon, otn_10 не определено")


def bar_smeny(d, k, vremya):
    """Первый бар дня k с началом не раньше `vremya` (строка ЧЧ:ММ); None — такого бара нет (уровень не меняется)."""
    i = np.flatnonzero(d.minuty[d.nach[k]:d.kon[k] + 1] >= vn.vremya(vremya))
    return int(d.nach[k] + i[0]) if len(i) else None


def urovni(urovni_, vh, d, k, ie, x, s, U, W, sdvig_U, c, O, cp):
    """Первое срабатывание цели в барах ie…x с учётом смены уровня; urovni_ — `razryv_otkr.urovni`, c — `CelPosle`, O — открытие первого бара дня, cp — C(D−1).
    Бары до бара смены — уровень U блока (с `sdvig_U`), бары с него — U′ (с бара не раньше ie + sdvig_U)."""
    b = bar_smeny(d, k, c.vremya)
    if b is None or b > x:
        return urovni_(vh, ie, x, s, U, W, sdvig_U)
    hit = urovni_(vh, ie, b - 1, s, U, W, sdvig_U) if ie < b else None
    if hit is not None:
        return hit
    return urovni_(vh, max(b, ie + sdvig_U), x, s, O + c.cel * (cp - O), None, 0)
