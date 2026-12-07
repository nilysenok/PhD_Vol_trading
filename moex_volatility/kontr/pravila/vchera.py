"""K44: поля `razryv_otkr.vchera` и `razryv_otkr.vchera_sigma` — отбор сделок по вчерашнему дню.

Контракт — `KARTOCHKA_29.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K44».
r(D−1) = C(D−1) / C(D−2) − 1, g = O(D) / C(D−1) − 1. `vchera`: «po» — sign r = sign g (r ≠ 0, g ≠ 0), «protiv» — знаки противоположны. `vchera_sigma`: σ — выборочное (ddof = 1) стандартное
отклонение дневных доходностей за 20 дней D−21 … D−2 (вчерашний день не входит; нулевой размах окна — σ нет, сделки нет); `maks`: |r| ≤ k·σ, `min`: |r| ≥ k·σ. Всё известно до открытия дня D.
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import vnutridnevnye as vn

OKNO = 20
DOPUSTIMO = {
    "razryv_otkr.vchera": "null | po | protiv (K44) — сделка разрешена, если знак вчерашней доходности r(D−1) = C(D−1) / C(D−2) − 1 совпадает (po) либо противоположен (protiv) знаку разрыва g дня D; r = 0 — сделки нет",
    "razryv_otkr.vchera_sigma.maks": "число > 0 или null (K44; ровно одно из maks, min) — сделка разрешена при |r(D−1)| ≤ maks·σ; σ (ddof = 1) — дневные доходности за 20 дней D−21 … D−2",
    "razryv_otkr.vchera_sigma.min": "число > 0 или null (K44; ровно одно из maks, min) — сделка разрешена при |r(D−1)| ≥ min·σ",
}


@dataclass(frozen=True)
class VcheraSigma:
    maks: Optional[float] = None
    min: Optional[float] = None


def proverit(r, d, v):
    """Ошибки загрузки `vchera`, `vchera_sigma` блока r (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    v(r.vchera in (None, "po", "protiv"), f"{d}.vchera: {r.vchera!r} (po, protiv либо null)")
    s = r.vchera_sigma
    if s is not None:
        v((s.maks is None) != (s.min is None), f"{d}.vchera_sigma: ровно одно из maks, min")
        k = s.maks if s.maks is not None else s.min
        v(k is not None and math.isfinite(k) and k > 0, f"{d}.vchera_sigma: порог {k!r} (нужно число > 0)")


def vchera_r(d):
    """r(D−1) по дням ряда (NaN — нет C(D−2))."""
    r = np.r_[np.nan, d.cl[1:] / d.cl[:-1] - 1.0]
    return np.r_[np.nan, r[:-1]]


def sigma(d):
    """σ (ddof = 1) доходностей r(D−21) … r(D−2) по дням ряда; NaN — нет окна либо нулевой размах (строка k окна — r[k−20:k], сдвинутая на день: вчерашняя r(D−1) не входит)."""
    r = np.r_[np.nan, d.cl[1:] / d.cl[:-1] - 1.0]
    w = vn.okna(r, OKNO)
    w = np.r_[np.full((1, OKNO), np.nan), w[:-1]]
    return np.where(np.ptp(w, axis=1) == 0.0, np.nan, np.std(w, axis=1, ddof=1))


def maska(vh, d, r):
    """Допуск по дням для блока r (True — сделка разрешена): условия `vchera` и `vchera_sigma` — вместе; NaN-условие — нет."""
    rr = vchera_r(d)
    ok = np.ones(d.n, dtype=bool)
    with np.errstate(invalid="ignore"):
        if r.vchera is not None:
            g = vh.o[d.nach] / np.r_[np.nan, d.cl[:-1]] - 1.0
            ok &= (rr * g > 0) if r.vchera == "po" else (rr * g < 0)
        if r.vchera_sigma is not None:
            s = r.vchera_sigma
            ok &= (np.abs(rr) <= s.maks * sigma(d)) if s.maks is not None else (np.abs(rr) >= s.min * sigma(d))
    return ok
