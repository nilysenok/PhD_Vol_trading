"""K53: поле `razryv_otkr.dolya_oborota` — размер сделки ограничен долей оборота первого 10-минутного бара дня.

Контракт — `KARTOCHKA_36.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K53».
R = K·10⁶ / 17 · `ves.mnozhitel` (размер без ограничения, руб.); V — оборот первого бара основной сессии бумаги в день D тем же расчётом, что `oborot_rang` и `otbor.oborot`
(закрытие без поправки × объём, VTBR до консолидации — поправка K38b; вызов `oborot_rang.oborot_dnej`, не копия). m = min(1, q·V / R); V не определён либо 0 — сделки нет.
m — шестой элемент сделки (результат, комиссия и доля капитала; `vnutridnevnye.raschet`), `ves.mnozhitel` применяется поверх (`ves.umnozhit`).
Тикер известен только `vnutridnevnye.dopusk`: он считает V (`zapomnit`) и кладёт в кэш ряда; `s_vesom` читает его оттуда.
"""
import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from . import obshchee_k53 as ob, oborot_rang, vnutridnevnye as vn

RUKAVOV = 17
KLYUCH = ("dolya_oborota_V",)
DOPUSTIMO = {
    "razryv_otkr.dolya_oborota.kapital_mln": "число > 0 (K53; блок dolya_oborota — оба ключа обязательны; при sila = z | polosa_doh | atr | z_mad | polosa_mad, porog_storon, zapret_korotkih, ili, ves.mnozhitel, maks_signalov, cel, "
                                             "vyhod_vremya; прочие поля блока, ves.po_sile, ves.storony — ошибка загрузки) — капитал, млн руб.: размер сделки без ограничения R = kapital_mln · 10⁶ / 17 · ves.mnozhitel",
    "razryv_otkr.dolya_oborota.dolya": "число (0, 1] (K53) — доля оборота первого 10-минутного бара дня D (тот же расчёт оборота, что у oborot_rang): размер × m = min(1, dolya · V / R); V не определён либо 0 — сделки нет",
}


@dataclass(frozen=True)
class DolyaOborota:
    kapital_mln: float      # без умолчаний: пропущенный ключ — ошибка загрузки
    dolya: float


def proverit(p, r, d, v):
    """Ошибки загрузки `dolya_oborota` блока r набора правил p (d — путь для сообщений); null — ничего не проверяется."""
    o = r.dolya_oborota
    if o is None:
        return
    v(math.isfinite(o.kapital_mln) and o.kapital_mln > 0, f"{d}.dolya_oborota.kapital_mln: {o.kapital_mln!r} (нужно число > 0)")
    v(math.isfinite(o.dolya) and 0 < o.dolya <= 1, f"{d}.dolya_oborota.dolya: {o.dolya!r} вне (0, 1]")
    ob.obshchie(p, r, d, v, "dolya_oborota")


def oborot_pervogo_bara(vh, d, tiker):
    """Оборот первого бара каждого дня ряда (руб.): `oborot_rang.oborot_dnej` по ряду из одних первых баров (день = один бар); NaN — объём не определён."""
    if d.n == 0:
        return np.zeros(0)
    pervye = SimpleNamespace(t=vh.t[d.nach], c=vh.c[d.nach], craw=vh.craw[d.nach], v=vh.v[d.nach], n=d.n)
    return oborot_rang.oborot_dnej(pervye, tiker)[1]


def zapomnit(vh, tiker):
    """Считает V по дням ряда бумаги tiker и кладёт в кэш ряда (вызывает `vnutridnevnye.dopusk`)."""
    vh.kesh(KLYUCH, lambda: oborot_pervogo_bara(vh, vn.Dni(vh), tiker))


def _net_oborota():
    raise ValueError("razryv_otkr.dolya_oborota требует оборот первого бара (его кладёт vnutridnevnye.dopusk)")


def mnozhitel(o, V, mnozhitel_ves):
    """m = min(1, q·V / R); V не определён либо 0 — 0 (сделки нет)."""
    if not (math.isfinite(V) and V > 0):
        return 0.0
    return min(1.0, o.dolya * V / (o.kapital_mln * 1e6 / RUKAVOV * mnozhitel_ves))


def s_vesom(vh, d, p, sdelki):
    """Сделки с шестым элементом, умноженным на m дня входа (сделка при V = 0 / NaN отброшена); `dolya_oborota` = null — тот же список."""
    o = None if p.razryv_otkr is None else p.razryv_otkr.dolya_oborota
    if o is None or not sdelki:
        return sdelki
    V = vh.kesh(KLYUCH, _net_oborota)
    mv = 1.0 if p.ves is None else p.ves.mnozhitel
    out = []
    for t in sdelki:
        m = mnozhitel(o, float(V[int(np.searchsorted(d.nach, t[0], side="right")) - 1]), mv)
        if m > 0:
            out.append((*t[:5], (t[5] if len(t) > 5 else 1.0) * m))
    return out
