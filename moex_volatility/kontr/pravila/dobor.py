"""K61: поле `razryv_otkr.dobor` — добор в ту же сделку, если после входа цена уходит дальше от вчерашнего закрытия (разрыв расширяется).

Контракт — `KARTOCHKA_44.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K61».
E — фактическая цена входа (открытие первого бара при «закрытии t», второго — при «следующем баре»), G = |O − C(D−1)| — размер разрыва в цене. Уровень добора: короткая L = E + shag·G, длинная L = E − shag·G.
Со следующего бара после бара входа и до бара 16:00 включительно (`vremya_bara`: бар с началом 16:00, иначе последний бар с началом раньше) цена достигает L по правилу уровня блока: бар коснулся уровня — по L,
бар открылся за уровнем — по открытию бара. Добор один; цель и выход прежние для всей позиции; L и цель в одном баре — добора нет (цель раньше — позиции уже нет). Добавленная часть — запись сделки с шестым элементом `dolya`
и седьмым True («продолжение», как у `cel2`): доход — от цены добора до цены выхода, комиссия — по обороту добавленной части (вход и выход), позиция с бара добора. Сделка одна.
"""
import math
from dataclasses import dataclass

from . import obshchee_k53 as ob, vnutridnevnye as vn

RUKAVOV = 17
CHAS = 16 * 60                              # последний бар добора — с началом 16:00
DOPUSTIMO = {
    "razryv_otkr.dobor.shag": "число > 0 (K61; блок dobor — оба ключа обязательны; при sila = z | polosa_doh | atr | z_mad | polosa_mad; нужен maks_signalov; совместимо с ves.mnozhitel, ves.posle, porog_storon, zapret_korotkih, ili, "
                              "zapas_do_celi, maks_signalov, cel (и без него), vyhod_vremya, pauza_bumagi, otrasl_odin, vchera_obem, sklonnost, bez_bumag, filtr_korotkih, porog_sigma, cel_sigma, tolpa; cel2, otbor_po_itogu, dolya_oborota, "
                              "ves.po_sile, ves.storony, ves.na_den, ves.tormoz, ves.po_sigme и прочие необязательные поля блока — ошибка загрузки) — уровень добора от цены входа E в долях размера разрыва G = |O − C(D−1)|: "
                              "короткая L = E + shag·G, длинная L = E − shag·G; добор после бара входа и не позже бара 16:00, один на сделку, по правилу уровня (бар коснулся — по L, открылся за L — по открытию); L и цель в одном баре — добора нет",
    "razryv_otkr.dobor.dolya": "число (0, 1] (K61) — размер добавленной части в долях исходного размера сделки; mnozhitel · (1 + dolya) · max(1, koef posle) · maks_signalov ≤ 17; комиссия — по обороту добавленной части",
}


@dataclass(frozen=True)
class Dobor:
    shag: float             # без умолчаний: пропущенный ключ — ошибка загрузки
    dolya: float


def proverit(p, r, d, v):
    """Ошибки загрузки `dobor` блока r набора правил p (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    x = r.dobor
    if x is None:
        return
    chislo = lambda y: not isinstance(y, bool) and math.isfinite(y)
    v(chislo(x.shag) and x.shag > 0, f"{d}.dobor.shag: {x.shag!r} (нужно число > 0)")
    v(chislo(x.dolya) and 0 < x.dolya <= 1, f"{d}.dobor.dolya: {x.dolya!r} вне (0, 1]")
    ob.obshchie(p, r, d, v, "dobor")
    v(r.cel2 is None and r.dolya_oborota is None and r.otbor_po_itogu is None, f"{d}: dobor при cel2, dolya_oborota, otbor_po_itogu не определено")
    ves = p.ves
    v(ves is None or (ves.na_den is None and ves.tormoz is None and ves.po_sigme is None), f"{d}: dobor при ves.na_den, ves.tormoz, ves.po_sigme не определено")
    v(r.maks_signalov is not None, f"{d}: dobor требует maks_signalov")
    if r.maks_signalov is not None and chislo(x.dolya) and (ves is None or math.isfinite(ves.mnozhitel)):
        mn = 1.0 if ves is None else ves.mnozhitel
        pk = 1.0 if ves is None or ves.posle is None or not chislo(ves.posle.koef) else max(1.0, ves.posle.koef)
        itog = mn * (1.0 + x.dolya) * pk * r.maks_signalov
        v(itog <= RUKAVOV * (1 + 1e-12), f"{d}.dobor: mnozhitel · (1 + dolya) · max(1, koef posle) · maks_signalov = {itog:g} > {RUKAVOV} (сумма позиций больше 100 % капитала)")


def uroven(E, G, s, shag):
    """Уровень добора L: против сделки на shag·G от цены входа E (длинная s = +1 — ниже, короткая s = −1 — выше)."""
    return E - s * shag * G


def dobrat(vh, d, k, ie, x, E, G, s, hit, dob):
    """(бар, цена) добора сделки дня k либо None. ie — бар входа, x — последний бар сделки, hit — (бар, цена) срабатывания цели либо None, E — цена входа, G — размер разрыва в цене."""
    posl = vn.bar_vremeni(d, k, CHAS)
    if posl is None:
        return None
    L = uroven(E, G, s, dob.shag)
    for b in range(ie + 1, min(x, posl, x if hit is None else hit[0] - 1) + 1):
        if vh.l[b] <= L if s > 0 else vh.h[b] >= L:
            return b, (vh.o[b] if s * (vh.o[b] - L) <= 0 else L)
    return None
