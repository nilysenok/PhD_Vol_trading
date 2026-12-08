"""K47: поля `razryv_otkr.pereryv` и `razryv_otkr.bez_otsechki` — календарный отбор сделок дня D (известен до открытия).

Контракт — `KARTOCHKA_31.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K47».
`pereryv`: перерыв перед днём D — календарных дней между D−1 (предыдущий торговый день этой бумаги в данных) и D больше одного; `bez` — только дни без перерыва, `tolko` — только после перерыва.
`bez_otsechki`: день D — день дивидендной отсечки бумаги — бар отсечки K16 (`dividendy.bar_otsechki`: первый бар с датой позже последнего дня с дивидендом) — первый бар дня D,
в котором поправка `vh.dv` ≠ 0; сделок в такой день нет. Нужен вариант с `dividendy = true` (иначе ошибка загрузки). Отбор — после счёта `maks_signalov`.
"""
import numpy as np

from . import vnutridnevnye as vn

DOPUSTIMO = {
    "razryv_otkr.pereryv": "null | bez | tolko (K47) — перерыв перед днём D: между D−1 (предыдущий торговый день бумаги в данных) и D больше одного календарного дня; bez — сделки только в дни без перерыва, "
                           "tolko — только после перерыва; отбор после счёта maks_signalov; несовместимо с podtverzhdenie, stop, otn_10, obem_otkr, vchera, vchera_sigma, sila = vchera_*",
    "razryv_otkr.bez_otsechki": "null или true (K47; нужен dividendy = true) — в день дивидендной отсечки бумаги (бар отсечки K16 — первый бар с датой позже последнего дня с дивидендом, `dividendy.csv`) сделок нет; "
                                "несовместимо с podtverzhdenie, stop, otn_10, obem_otkr, vchera, vchera_sigma, sila = vchera_*",
}


def proverit(r, d, v):
    """Ошибки загрузки `pereryv`, `bez_otsechki` блока r (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    v(r.pereryv in (None, "bez", "tolko"), f"{d}.pereryv: {r.pereryv!r} (bez, tolko либо null)")
    v(r.bez_otsechki is None or r.bez_otsechki is True, f"{d}.bez_otsechki: {r.bez_otsechki!r} (true либо null)")
    if r.pereryv is None and r.bez_otsechki is None:
        return
    v(r.sila in ("z", "polosa_doh"), f"{d}: при pereryv, bez_otsechki sila только z или polosa_doh")
    v(r.podtverzhdenie is None and r.stop is None and r.otn_10 is None and r.obem_otkr is None and r.vchera is None and r.vchera_sigma is None,
      f"{d}: pereryv, bez_otsechki при podtverzhdenie, stop, otn_10, obem_otkr, vchera, vchera_sigma не определены")


def proverit_dividendy(variant, v):
    """`bez_otsechki` требует `dividendy = true` карточки (иначе ряд без поправки — отсечки в нём нет)."""
    est = any(s.razryv_otkr is not None and s.razryv_otkr.bez_otsechki for s in (variant.S1, variant.S2))
    v(not est or variant.dividendy, "razryv_otkr.bez_otsechki: нужен dividendy = true")


def pereryv(vh, d):
    """По дням ряда: перерыв перед днём (календарная разность дат с предыдущим днём бумаги > 1); у первого дня — False."""
    dni = vh.t[d.nach] // vn.SUTKI
    return np.r_[False, np.diff(dni) > 1]


def otsechka(vh, d):
    """По дням ряда: день отсечки (в первом баре дня поправка K16 ≠ 0); без выплат в ряду — везде False."""
    if vh.dv is None:
        return np.zeros(d.n, dtype=bool)
    return vh.dv[d.nach] != 0.0


def maska(vh, d, r):
    """Допуск по дням (True — сделка разрешена)."""
    ok = np.ones(d.n, dtype=bool)
    if r.pereryv is not None:
        p = pereryv(vh, d)
        ok &= ~p if r.pereryv == "bez" else p
    if r.bez_otsechki:
        ok &= ~otsechka(vh, d)
    return ok
