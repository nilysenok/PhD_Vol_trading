"""K48: поле `razryv_otkr.zapret_korotkih` — в дни запрета коротких продаж короткая сделка (продажа после разрыва вверх) не открывается.

Контракт — `KARTOCHKA_32.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K48».
Периоды — `FAJL` (`docs/plany/kontr/fakty/zapret_korotkih_prodazh.csv`, `data_nachala`, `data_konca` включительно); день D — календарная дата первого бара дня бумаги.
Хэш содержимого файла входит в хэш варианта только при `zapret_korotkih = true` (`variant.hesh`). Отбор — после счёта `maks_signalov`.
"""
import csv
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import vnutridnevnye as vn

FAJL = Path(__file__).resolve().parents[3] / "docs/plany/kontr/fakty/zapret_korotkih_prodazh.csv"
DOPUSTIMO = {
    "razryv_otkr.zapret_korotkih": "null или true (K48; только при sila = z либо polosa_doh; несовместимо с podtverzhdenie, stop, otn_10, obem_otkr, vchera, vchera_sigma, limit) — в календарные дни периодов "
                                   "из fakty/zapret_korotkih_prodazh.csv (границы включены) короткая сделка не открывается, длинные — как обычно; maks_signalov считает сигналы до этого отбора; "
                                   "хэш файла фактов входит в хэш варианта",
}


@lru_cache(maxsize=None)
def _chitat(put):
    with open(put, encoding="utf-8", newline="") as f:
        return tuple((int(np.datetime64(r["data_nachala"], "D").astype(np.int64)), int(np.datetime64(r["data_konca"], "D").astype(np.int64))) for r in csv.DictReader(f))


def periody():
    """((первый день, последний день), …) — номера суток от эпохи, границы включены."""
    return _chitat(str(FAJL))


def hesh_fajla():
    """sha256 содержимого файла фактов."""
    return hashlib.sha256(Path(FAJL).read_bytes()).hexdigest()


def s_faylom(v, opisanie):
    """Описание варианта для хэша (`variant.hesh`): при `zapret_korotkih = true` хоть у одной стратегии — ключ `zapret_korotkih_fajl` с хэшем файла фактов; иначе описание без изменений."""
    if any(s.razryv_otkr is not None and s.razryv_otkr.zapret_korotkih for s in (v.S1, v.S2)):
        opisanie["zapret_korotkih_fajl"] = hesh_fajla()
    return opisanie


def maska(vh, d):
    """По дням ряда: короткая сделка разрешена (False — день внутри периода запрета, границы включены)."""
    dni = vh.t[d.nach] // vn.SUTKI
    ok = np.ones(d.n, dtype=bool)
    for a, b in periody():
        ok &= ~((dni >= a) & (dni <= b))
    return ok
