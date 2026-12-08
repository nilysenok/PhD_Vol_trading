"""K55: поле `razryv_otkr.pered` — отбор по движению бумаги перед разрывом.

Контракт — `KARTOCHKA_38.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K55».
`dvizhenie`: R5 = C(D−1) / C(D−1−`dnej`) − 1 (закрытия дней бумаги, цены варианта); σ — та же, что у `sila = z` (`vnutridnevnye.sigma_dnej`, 20 дней до D). s = знак разрыва g = O / C(D−1) − 1 (g = 0 — сделки нет).
`po`: сделка только если s·R5 ≥ `porog`·σ·√`dnej`; `protiv`: только если s·R5 ≤ −`porog`·σ·√`dnej` (граница включена). `seriya`: только если каждая из `dnej` дневных доходностей дней D−`dnej` … D−1 имеет знак s.
День D (его закрытие и открытие) в R5 и серию не входит. Допуск баров (после `maks_signalov`); известно до открытия.
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import obshchee_k53 as ob, vnutridnevnye as vn

OKNO = 20                       # окно σ, дней (как у `sila = z` базы круга)
VIDY, ZNAKI, MAX_DNEJ = ("dvizhenie", "seriya"), ("po", "protiv"), 250
DOPUSTIMO = {
    "razryv_otkr.pered.vid": "dvizhenie | seriya (K55; блок pered; допуски — как у razryv_otkr.sila = atr; можно вместе с rynok_bar1, zapas_do_celi) — dvizhenie: R5 = C(D−1) / C(D−1−dnej) − 1 против σ·√dnej (σ — 20 дней до D, как у z); "
                             "seriya: каждая из dnej дневных доходностей до D имеет знак разрыва; день D не входит; отбор после maks_signalov",
    "razryv_otkr.pered.dnej": "целое 1..250 (K55) — число дней движения / серии",
    "razryv_otkr.pered.znak": "po | protiv (K55; обязателен при vid = dvizhenie, запрещён при seriya) — po: s·R5 ≥ porog·σ·√dnej (разрыв продолжает движение); protiv: s·R5 ≤ −porog·σ·√dnej, s = знак разрыва",
    "razryv_otkr.pered.porog": "число ≥ 0 (K55; обязателен при vid = dvizhenie, запрещён при seriya) — порог в единицах σ·√dnej; граница включена",
}


@dataclass(frozen=True)
class Pered:
    vid: str                        # без умолчаний: пропущенный ключ — ошибка загрузки
    dnej: int
    znak: Optional[str] = None
    porog: Optional[float] = None


def proverit(p, r, d, v):
    """Ошибки загрузки `pered` блока r набора правил p (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    x = r.pered
    if x is None:
        return
    v(x.vid in VIDY, f"{d}.pered.vid: {x.vid!r} (dvizhenie либо seriya)")
    v(1 <= x.dnej <= MAX_DNEJ, f"{d}.pered.dnej: {x.dnej!r} вне 1..{MAX_DNEJ}")
    if x.vid == "dvizhenie":
        v(x.znak in ZNAKI, f"{d}.pered.znak: {x.znak!r} (po либо protiv)")
        v(x.porog is not None and math.isfinite(x.porog) and x.porog >= 0, f"{d}.pered.porog: {x.porog!r} (число ≥ 0)")
    else:
        v(x.znak is None and x.porog is None, f"{d}.pered: при seriya znak и porog не определены")
    ob.obshchie(p, r, d, v, "pered")


def nazad(x, m):
    """x[k−m] для каждого k (NaN — раньше начала ряда)."""
    out = np.full(len(x), np.nan)
    if len(x) > m:
        out[m:] = x[:len(x) - m]
    return out


def maska(vh, d, x):
    """bool по дням ряда: день проходит отбор `pered` x (NaN — нет окна, не проходит); d — `vnutridnevnye.Dni`."""
    if d.n == 0:
        return np.zeros(0, dtype=bool)
    s = np.sign(vh.o[d.nach] / np.r_[np.nan, d.cl[:-1]] - 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        if x.vid == "seriya":
            r = np.r_[np.nan, np.diff(np.log(d.cl))]
            return (s != 0) & np.all(np.sign(vn.okna(r, x.dnej)) == s[:, None], axis=1)
        r5 = nazad(d.cl, 1) / nazad(d.cl, 1 + x.dnej) - 1.0
        prag = x.porog * vn.sigma_dnej(d.cl, OKNO) * math.sqrt(x.dnej)
        return (s != 0) & ((s * r5 >= prag) if x.znak == "po" else (s * r5 <= -prag))


def maska_bar(vh, x):
    """bool по барам ряда: решение дня на все его бары."""
    d = vn.Dni(vh)
    return np.repeat(maska(vh, d, x), d.baru)
