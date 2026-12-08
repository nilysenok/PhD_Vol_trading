"""K57: поле `razryv_otkr.pauza_bumagi` — пауза по бумаге после состоявшейся сделки.

Контракт — `KARTOCHKA_40.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K57».
Сигнал бумаги i в день D не даёт сделки, если у стратегии была состоявшаяся сделка в бумаге i в один из k предыдущих торговых дней бумаги (D−k … D−1; торговый день бумаги — день ряда с барами).
Считаются сделки, прошедшие все отборы (в том числе `maks_signalov`, `zapas_do_celi`), в том числе после паузы; пропущенные паузой сделкой не считаются. Отбор после `maks_signalov` и `zapas_do_celi`.
"""
from . import obshchee_k53 as ob

DOPUSTIMO = {
    "razryv_otkr.pauza_bumagi": "null или целое 1..250 (K57; совместимо с ves.mnozhitel, ves.posle, ves.po_sigme, porog_storon, zapret_korotkih, ili, zapas_do_celi, maks_signalov; несовместимо с otbor_po_itogu, "
                                "ves.po_sile, ves.storony, ves.na_den, cel2, dolya_oborota и прочими необязательными полями блока) — сигнал бумаги в день D не даёт сделки, если у стратегии была состоявшаяся сделка "
                                "в этой бумаге в один из k предыдущих торговых дней бумаги (дни ряда бумаги с барами, не календарные); считаются сделки, прошедшие все отборы; отбор после maks_signalov и zapas_do_celi",
}


def proverit(p, r, d, v):
    """Ошибки загрузки `pauza_bumagi` блока r набора правил p (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    k = r.pauza_bumagi
    if k is None:
        return
    v(not isinstance(k, bool) and isinstance(k, int) and 1 <= k <= 250, f"{d}.pauza_bumagi: {k!r} (целое 1..250)")
    v(r.cel2 is None and r.dolya_oborota is None, f"{d}.pauza_bumagi: при cel2, dolya_oborota не определено")
    v(p.ves is None or p.ves.na_den is None, f"{d}.pauza_bumagi: при ves.na_den не определено")
    ob.obshchie(p, r, d, v, "pauza_bumagi")


def razresheno(k, byli, pauza):
    """True — сделка в день k (номер дня ряда бумаги) разрешена: среди дней состоявшихся сделок `byli` нет ни одного из k−pauza … k−1."""
    return not any(k - pauza <= b < k for b in byli)
