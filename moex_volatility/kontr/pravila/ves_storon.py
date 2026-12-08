"""K51: поле `ves.storony` — размер сделки по стороне: покупки × `dlinnye`, продажи × `korotkie`.

Контракт — `KARTOCHKA_35.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K51».
Размер умножает результат сделки, комиссию и долю капитала (шестой элемент сделки, `vnutridnevnye.raschet` — как у `ves.po_sile`); поверх — `ves.mnozhitel` (произведение).
"""
import math
from dataclasses import dataclass

from . import obshchee_k51 as ob

DOPUSTIMO = {
    "ves.storony.dlinnye": "число > 0 (K51; блок storony — оба ключа обязательны; только при блоке razryv_otkr с maks_signalov; несовместимо с ves.po_sile, maks_signalov_storony, vtoroj_den, uderzhanie_dnej, povtor, limit, "
                           "podtverzhdenie, stop, sila = diapazon, cel_posle, oborot_rang, mediana_maks; mnozhitel · max(dlinnye, korotkie) · maks_signalov ≤ 17) — размер покупки × значение "
                           "(результат, комиссия и доля капитала; вместе с ves.mnozhitel — произведение)",
    "ves.storony.korotkie": "число > 0 (K51; условия те же) — размер продажи × значение",
}


@dataclass(frozen=True)
class Storony:
    dlinnye: float          # без умолчаний: пропущенный ключ — ошибка загрузки
    korotkie: float


def proverit(p, imya, v, m, rukavov):
    """Ошибки загрузки `ves` при `storony` ≠ null (вызов из `ves.proverit`; m — `maks_signalov` набора правил, rukavov — 17); v(условие, сообщение) бросает VariantOshibka."""
    st, r, d = p.ves.storony, p.razryv_otkr, f"{imya}.ves.storony"
    v(all(math.isfinite(x) and x > 0 for x in (st.dlinnye, st.korotkie)), f"{d}: {st!r} (оба размера — числа > 0)")
    v(math.isfinite(p.ves.mnozhitel) and p.ves.mnozhitel >= 1, f"{imya}.ves.mnozhitel: {p.ves.mnozhitel!r} (при storony нужно число ≥ 1)")
    v(p.ves.po_sile is None, f"{d}: при ves.po_sile не определено")
    v(r is not None, f"{d}: только при блоке razryv_otkr")
    if r is None:
        return
    ob.obshchie(p, d, v, "ves.storony")
    v(r.maks_signalov is not None, f"{d}: нужен razryv_otkr.maks_signalov")
    if r.maks_signalov is not None and all(math.isfinite(x) and x > 0 for x in (st.dlinnye, st.korotkie)):
        itog = p.ves.mnozhitel * max(st.dlinnye, st.korotkie) * r.maks_signalov
        v(itog <= rukavov * (1 + 1e-12), f"{d}: mnozhitel · max(dlinnye, korotkie) · maks_signalov = {itog:g} > {rukavov} (сумма позиций больше 100 % капитала)")


def razmer(st, s):
    """Размер по стороне s (+1 — покупка, −1 — продажа)."""
    return st.dlinnye if s > 0 else st.korotkie


def s_vesom(p, sdelki):
    """Сделки с шестым элементом, умноженным на размер стороны (без него — 1); ves.storony = null — тот же список."""
    st = None if p.ves is None else p.ves.storony
    if st is None or not sdelki:
        return sdelki
    return [(*t[:5], (t[5] if len(t) > 5 else 1.0) * razmer(st, t[4])) for t in sdelki]
