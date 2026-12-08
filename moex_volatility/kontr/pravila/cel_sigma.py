"""K58: поле `razryv_otkr.cel_sigma` — цель по классу σ бумаги: у бумаг класса `klass` доля разрыва для цели — `cel` поля вместо `razryv_otkr.cel`, у остальных — `razryv_otkr.cel`.

Контракт — `KARTOCHKA_41.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K58».
Класс — `klass_sigma` (общий с `porog_sigma`). Уровень цели U = O + x·(C(D−1) − O) считает прежний код блока по цели дня (`razryv_otkr.sdelki`: блок на день подменяется копией с `cel = x`),
поэтому `zapas_do_celi` считается до фактической цели бумаги, а выход, комиссия и число сделок — как при обычной цели.
"""
import math
from dataclasses import dataclass, replace

from . import klass_sigma as ks, obshchee_k53 as ob53

DOPUSTIMO = {
    "razryv_otkr.cel_sigma.klass": "vysokaya | nizkaya (K58; блок cel_sigma — оба ключа обязательны; нужен cel блока; при sila = z | polosa_doh | atr | z_mad | polosa_mad; несовместимо с cel2, cel_storon, cel_posle и прочими "
                                   "необязательными полями блока (как у sila = atr); совместимо с porog_storon, porog_sigma, zapret_korotkih, ili, zapas_do_celi, ves.mnozhitel, ves.posle, ves.po_sigme, maks_signalov) — "
                                   "класс σ бумаги в день D (тот же, что у porog_sigma)",
    "razryv_otkr.cel_sigma.cel": "число (0, 1] (K58) — доля разрыва для цели бумаг класса klass вместо razryv_otkr.cel: U = O + cel_sigma.cel · (C(D−1) − O); zapas_do_celi считается до этой цели; у остальных бумаг — razryv_otkr.cel",
}


@dataclass(frozen=True)
class CelSigma:
    klass: str              # без умолчаний: пропущенный ключ — ошибка загрузки
    cel: float


def proverit(p, r, d, v):
    """Ошибки загрузки `cel_sigma` блока r набора правил p (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    o = r.cel_sigma
    if o is None:
        return
    v(o.klass in ks.KLASSY, f"{d}.cel_sigma.klass: {o.klass!r} (vysokaya либо nizkaya)")
    v(not isinstance(o.cel, bool) and math.isfinite(o.cel) and 0 < o.cel <= 1, f"{d}.cel_sigma.cel: {o.cel!r} вне (0, 1]")
    v(r.cel is not None, f"{d}.cel_sigma: нужна цель cel блока (цель остальных бумаг)")
    v(r.cel2 is None, f"{d}.cel_sigma: при cel2 не определено")
    ob53.obshchie(p, r, d, v, "cel_sigma")


def dlya_dnya(r, vh, k):
    """Блок на день k ряда vh: у бумаги класса `klass` — копия с `cel = cel_sigma.cel`, иначе сам блок."""
    o = r.cel_sigma
    return replace(r, cel=o.cel) if ks.maska(vh, o.klass)[k] else r
