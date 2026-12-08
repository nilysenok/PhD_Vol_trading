"""K54: общее для блоков `polosa_chas` (часовая полоса) и `polosa_den` (дневная полоса) — ошибки загрузки, проверка `ves`, хэш файла фактов запрета коротких, число сигналов.

Контракт — `KARTOCHKA_37.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K54».
Поля блоков: `sila`, `okno`, `porog_storon`, `maks_signalov`, `zapret_korotkih` (+ `cel`, `s`, `po` у часовой; `cel`, `dnej` у дневной); `ves.mnozhitel` — поле набора правил.
Прочие необязательные поля разрыва в блоки не входят (неизвестный ключ — ошибка загрузки). `ves.py` вне владения K54: правило `mnozhitel · maks_signalov ≤ 17` для этих блоков проверяет `proverit_ves`.
"""
import math

import numpy as np

from . import ves, vnutridnevnye as vn, zapret_korotkih as zk
from .shirota import BUMAGI

BLOKI = ("polosa_chas", "polosa_den")
SILY = ("z", "polosa")
SILA_SID = {"S1": "z", "S2": "polosa"}
RUKAVOV = 17


def blok(p):
    """Блок набора правил p среди двух блоков K54 либо None."""
    for b in BLOKI:
        if getattr(p, b) is not None:
            return getattr(p, b)
    return None


def proverit(p, imya, v, svoj):
    """Общие ошибки загрузки блока `svoj` набора правил p (imya — S1 / S2); v(условие, сообщение) бросает VariantOshibka. Блок null — ничего не проверяется."""
    r = getattr(p, svoj)
    if r is None:
        return
    d = f"{imya}.{svoj}"
    vn.oshibki(p, d, v, svoj)
    v(r.sila in SILY and (imya not in SILA_SID or r.sila == SILA_SID[imya]), f"{d}.sila: {r.sila!r} (у S1 только z, у S2 только polosa)")
    ps = r.porog_storon
    v(all(math.isfinite(x) and x > 0 for x in (ps.dlinnye, ps.korotkie)), f"{d}.porog_storon: {ps!r} (оба порога — числа > 0)")
    v(r.maks_signalov is None or r.maks_signalov >= 1, f"{d}.maks_signalov: {r.maks_signalov!r} (нужно целое ≥ 1)")
    v(r.zapret_korotkih is None or r.zapret_korotkih is True, f"{d}.zapret_korotkih: {r.zapret_korotkih!r} (true либо null)")
    v(p.maks_pozicij is None and p.otbor.oborot is None, f"{d}: maks_pozicij, otbor.oborot не определены")


def proverit_ves(p, imya, v):
    """`ves` набора правил p с блоком K54: только `mnozhitel` > 1 и `mnozhitel · maks_signalov ≤ 17` (вместо `ves.proverit`, который блоков K54 не знает)."""
    r, d = p.ves, f"{imya}.ves"
    if r is None:
        return
    v(r.po_sile is None and r.storony is None, f"{d}: при блоках polosa_chas, polosa_den po_sile, storony не определены")
    v(r.tormoz is None, f"{d}: при блоках polosa_chas, polosa_den tormoz не определён (K59: только при razryv_otkr)")
    v(math.isfinite(r.mnozhitel) and r.mnozhitel > 1, f"{d}.mnozhitel: {r.mnozhitel!r} (нужно число > 1)")
    m = ves.maks_signalov(p)                      # K54b: один путь с `ves.py`
    v(m is not None, f"{d}: нужен maks_signalov блока")
    v(m is None or r.mnozhitel * m <= RUKAVOV * (1 + 1e-12), f"{d}.mnozhitel: {r.mnozhitel!r} · maks_signalov {m} = {r.mnozhitel * (m or 0):g} > {RUKAVOV} (сумма позиций больше 100 % капитала)")


def s_faylom(v, opisanie):
    """Описание варианта для хэша: при `zapret_korotkih = true` в блоке K54 хоть у одной стратегии — ключ `zapret_korotkih_fajl` с хэшем файла фактов (как у `razryv_otkr`)."""
    if any(blok(s) is not None and blok(s).zapret_korotkih for s in (v.S1, v.S2)):
        opisanie["zapret_korotkih_fajl"] = zk.hesh_fajla()
    return opisanie


def schitat(ist, p, div, den, signaly):
    """{ключ: число бумаг из 17 (имеющихся у источника) с сигналом любой стороны (короткая — если `napravleniya` её допускает)}; signaly(vh, d) → (ключи сигналов длинных, ключи коротких).
    Без фильтров `trend`, `rynok`, разгона, запрета коротких и учёта открытой позиции: общий счёт отдельным проходом, результат не зависит от порядка бумаг."""
    est, out = set(ist.tikery(p.tf_vhoda, den)), {}
    for t in (b for b in BUMAGI if b in est):
        vh = ist.ryad(p.tf_vhoda, p.sessii, t, div, den)
        dl, kr = signaly(vh, vn.Dni(vh))
        for x in (dl, kr if p.napravleniya != "dlinnye" else dl[:0]):
            for k in np.asarray(x).tolist():
                out[k] = out.get(k, 0) + 1
    return out
