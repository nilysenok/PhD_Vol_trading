"""K25: блок `rang` набора правил — раз в неделю покупать N худших из 17 за прошлую неделю (только длинные, фильтры дневного сигнала).

Контракт — `KARTOCHKA_14.md`, «Определение нового блока»; принятые прочтения — `DVIZHOK.md`, «Дополнение K25».
Здесь: описание блока, допуски, ошибки загрузки, оценки бумаги (`z`, `polosa`) и отбор N. Позиции и комиссия — `rang_schet.py`.
Оценки считаются заново на каждый день отбора и не кэшируются (все величины — в аргументах, чужого ключа кэша нет).
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

PERIODY = ("nedelya",)
SILY = ("z", "polosa")
SILA_SID = {"S1": "z", "S2": "polosa"}


@dataclass(frozen=True)
class Rang:
    period: str
    okno: int
    n: int
    sila: str
    sila_okno: int
    porog: Optional[float] = None


DOPUSTIMO = {
    "rang.period": "nedelya — день отбора: последний торговый день календарной недели по календарю индекса (K24), последняя неделя ряда не закрыта (K25)",
    "rang.okno": "целое 1..8 — за сколько последних недель считается доходность R = ln(C[L(W)] / C[L(W−okno)])",
    "rang.n": "целое 1..16 — сколько бумаг с наименьшей оценкой покупать",
    "rang.sila": "z (только S1): s = R / (σ·√k) | polosa (только S2): s = (C − SMA) / σ_C по sila_okno закрытиям",
    "rang.sila_okno": "целое 5..250 — окно σ или SMA/σ_C, дней (баров бумаги)",
    "rang.porog": "null или число > 0 — покупать только бумаги с s < −porog",
}


def proverit(p, imya, v):
    """Допуски и ошибки загрузки `rang` (контракт K25). v(условие, сообщение) бросает VariantOshibka. p.rang = null — ничего не проверяется."""
    r = p.rang
    if r is None:
        return
    v(p.tf_signala == "1d" and p.tf_vhoda == "1d", f"{imya}.rang: tf_signala и tf_vhoda только 1d")
    v(p.napravleniya == "dlinnye", f"{imya}.rang: napravleniya только dlinnye")
    v(p.vhod.baza == "cena", f"{imya}.rang: vhod.baza только cena")
    v(not p.vhod.razvorot, f"{imya}.rang: vhod.razvorot не определён")
    y = p.vyhod
    v(y.srednyaya.tip == "net", f"{imya}.rang: vyhod.srednyaya.tip только net (выход — следующий отбор или max_bar)")
    v(y.stop_atr is None and y.cel_atr is None and y.chastichnyj is None and y.pauza == 0, f"{imya}.rang: stop_atr, cel_atr, chastichnyj, pauza не определены")
    v(p.otbor.n_sil is None and p.otbor.pribylnost is None and p.otbor.sila == "z", f"{imya}.rang: otbor.* не определён")
    v(p.ansambl is None, f"{imya}.rang: ansambl не определён")
    v(p.parametry.rezhim == "postoyannye", f"{imya}.rang: parametry.rezhim только postoyannye")
    v(r.period in PERIODY, f"{imya}.rang.period: {r.period!r}")
    v(1 <= r.okno <= 8, f"{imya}.rang.okno: {r.okno} вне 1..8")
    v(1 <= r.n <= 16, f"{imya}.rang.n: {r.n} вне 1..16")
    v(r.sila in SILY, f"{imya}.rang.sila: {r.sila!r}")
    v(imya not in SILA_SID or r.sila == SILA_SID[imya], f"{imya}.rang.sila: у {imya} только {SILA_SID.get(imya)}")
    v(5 <= r.sila_okno <= 250, f"{imya}.rang.sila_okno: {r.sila_okno} вне 5..250")
    v(r.porog is None or r.porog > 0, f"{imya}.rang.porog: {r.porog!r}")


def ocenka_z(c, k, k0, sila_okno):
    """s = R / (σ·√m): R = ln(c[k] / c[k0]), m = k − k0 (дневных баров в (L(W−okno), L(W)]), σ — ddof = 1 дневных ln-доходностей последних
    `sila_okno` баров ≤ k. None — оценки нет (нет бара L(W−okno), нет окна, σ = 0). Используются только c[:k + 1]."""
    if k0 < 0 or k - sila_okno < 0 or k <= k0:
        return None
    r = np.diff(np.log(np.asarray(c[k - sila_okno:k + 1], dtype=np.float64)))
    if np.ptp(r) == 0.0:
        return None
    return float(np.log(c[k] / c[k0]) / (np.std(r, ddof=1) * np.sqrt(k - k0)))


def ocenka_polosa(c, k, sila_okno):
    """s = (c[k] − SMA) / σ_C по `sila_okno` закрытиям ≤ k (ddof = 1). None — нет окна или σ_C = 0."""
    if k + 1 < sila_okno:
        return None
    w = np.asarray(c[k + 1 - sila_okno:k + 1], dtype=np.float64)
    if np.ptp(w) == 0.0:
        return None
    return float((w[-1] - w.mean()) / np.std(w, ddof=1))


def otbor(ocenki, dopusk, n, porog, poryadok):
    """Список тикеров к покупке. ocenki — {тикер: s | None}, dopusk — {тикер: bool} (фильтры на день отбора), poryadok — {тикер: номер} для равенства
    (меньше — раньше). Берутся n с наименьшей s среди допущенных с оценкой (и s < −porog при porog); допущенных меньше n — все."""
    kand = [t for t, s in ocenki.items() if s is not None and np.isfinite(s) and dopusk.get(t, False) and (porog is None or s < -porog)]
    kand.sort(key=lambda t: (ocenki[t], poryadok[t]))
    return kand[:n]
