"""K49: поле `razryv_otkr.uderzhanie_dnej` — удержание позиции через ночь, если цель U за день D не достигнута.

Контракт — `KARTOCHKA_33.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K49».
Позиция не закрывается на закрытии D: в дни D+1 … D+n цель U (тот же уровень) проверяется с первого бара дня (бар открылся за целью в выгодную сторону — выход по цене открытия бара,
иначе по U); не достигнута — выход на закрытии последнего бара дня D+n (последний доступный день данных, если D+n за концом ряда). Дневные доходы, дивиденды (K16) и комиссия — `vnutridnevnye.raschet`
(сделка из нескольких дней считается по барам: день D — от входа до C(D), следующие дни — от C до C либо до цены выхода; комиссия — вход и выход по одному разу).
"""
DOPUSTIMO = {
    "razryv_otkr.uderzhanie_dnej": "null | 1 | 2 (K49; требует cel; несовместимо с vyhod_vremya, vtoroj_den, limit, podtverzhdenie, stop, otn_10, obem_otkr, vchera, vchera_sigma, sila = diapazon, vchera_z, vchera_polosa) — "
                                   "цель U за день D не достигнута: позиция держится до дней D+1 … D+n (цель проверяется с первого бара дня; бар открылся за целью — выход по открытию, иначе по U), не достигнута — выход на закрытии дня D+n; "
                                   "новые сигналы бумаги при открытой позиции не исполняются (в maks_signalov считаются); дивиденды — как K16",
}
SILY_NET = ("diapazon", "vchera_z", "vchera_polosa")


def proverit(r, d, v):
    """Ошибки загрузки `uderzhanie_dnej` блока r (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    n = r.uderzhanie_dnej
    if n is None:
        return
    v(n in (1, 2), f"{d}.uderzhanie_dnej: {n!r} (1, 2 либо null)")
    v(r.cel is not None, f"{d}.uderzhanie_dnej: нужна цель cel")
    v(r.vyhod_vremya is None and r.vtoroj_den is None, f"{d}.uderzhanie_dnej: при vyhod_vremya, vtoroj_den не определено")
    v(r.limit is None and r.podtverzhdenie is None and r.stop is None and r.otn_10 is None and r.obem_otkr is None and r.vchera is None and r.vchera_sigma is None,
      f"{d}.uderzhanie_dnej: при limit, podtverzhdenie, stop, otn_10, obem_otkr, vchera, vchera_sigma не определено")
    v(r.sila not in SILY_NET, f"{d}.uderzhanie_dnej: при sila = {r.sila!r} не определено")


def derzhat(vh, d, k, s, U, n, urovni):
    """(бар выхода, цена выхода, номер дня выхода) позиции дня k стороны s, не достигшей цели U за день: дни k+1 … k+n (но не дальше последнего дня ряда) с первого бара дня;
    urovni(vh, ie, x, s, U, W, sdvig_U) — `razryv_otkr.urovni`."""
    konec = min(k + n, d.n - 1)
    for j in range(k + 1, konec + 1):
        hit = urovni(vh, int(d.nach[j]), int(d.kon[j]), s, U, None, 0)
        if hit is not None:
            return hit[0], hit[1], j
    return int(d.kon[konec]), vh.c[int(d.kon[konec])], konec
