"""K49: поле `ves.po_sile` — размер сделки зависит от силы сигнала.

Контракт — `KARTOCHKA_33.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K49».
s = |g| / σ, g = ln(O / C(D−1)) — разрыв дня D, σ — стандартное отклонение (ddof = 1) дневных доходностей за 20 дней до D (тот же расчёт, что у `sila = z` с окном 20: `vnutridnevnye.sigma_dnej`).
`maks` k: m = min(max(s / p, 1), k), p — порог стороны сделки (`porog_storon`, иначе `porog`); `stupen` {ot, mnozhitel}: m = q при s ≥ s0 (граница включена), иначе 1.
Известно на открытии дня D. Размер m умножает результат сделки, комиссию и долю капитала (шестой элемент сделки, `vnutridnevnye.raschet`); поверх — `ves.mnozhitel`.
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import vnutridnevnye as vn

OKNO = 20
DOPUSTIMO = {
    "ves.po_sile.maks": "число > 1 или null (K49; ровно одно из maks, stupen; только при блоке razryv_otkr с maks_signalov; несовместимо с vtoroj_den) — размер сделки × min(max(s / p, 1), maks), s = |g| / σ "
                        "(g = ln(O / C(D−1)), σ — ddof = 1, 20 дней до D, как sila = z), p — порог стороны (porog_storon, иначе porog > 0); mnozhitel · maks · maks_signalov ≤ 17",
    "ves.po_sile.stupen.ot": "число > 0 (K49; блок stupen — вместо maks) — граница силы s0: при s = |g| / σ ≥ s0 размер × stupen.mnozhitel, иначе × 1 (граница включена)",
    "ves.po_sile.stupen.mnozhitel": "число > 1 (K49) — размер сделки при s ≥ ot; mnozhitel (ves) · stupen.mnozhitel · maks_signalov ≤ 17",
}


@dataclass(frozen=True)
class Stupen:
    ot: float               # без умолчаний: пропущенный ключ — ошибка загрузки
    mnozhitel: float


@dataclass(frozen=True)
class PoSile:
    maks: Optional[float] = None
    stupen: Optional[Stupen] = None


def verh(ps):
    """Наибольший множитель размера по силе сигнала: `maks` либо `stupen.mnozhitel`."""
    return ps.maks if ps.maks is not None else ps.stupen.mnozhitel


def proverit(p, imya, v, m, rukavov):
    """Ошибки загрузки `ves` при `po_sile` ≠ null (вызов из `ves.proverit`; m — `maks_signalov` набора правил, rukavov — 17); v(условие, сообщение) бросает VariantOshibka."""
    ps = p.ves.po_sile
    d, r = f"{imya}.ves.po_sile", p.razryv_otkr
    v(math.isfinite(p.ves.mnozhitel) and p.ves.mnozhitel >= 1, f"{imya}.ves.mnozhitel: {p.ves.mnozhitel!r} (при po_sile нужно число ≥ 1)")
    v((ps.maks is None) != (ps.stupen is None), f"{d}: ровно одно из maks, stupen")
    v(r is not None, f"{d}: только при блоке razryv_otkr")
    v(m is not None, f"{d}: нужен razryv_otkr.maks_signalov")
    if ps.maks is not None:
        v(math.isfinite(ps.maks) and ps.maks > 1, f"{d}.maks: {ps.maks!r} (нужно число > 1)")
        v(r is None or r.porog_storon is not None or r.porog > 0, f"{d}.maks: порог стороны должен быть > 0")
    if ps.stupen is not None:
        v(math.isfinite(ps.stupen.ot) and ps.stupen.ot > 0, f"{d}.stupen.ot: {ps.stupen.ot!r} (нужно число > 0)")
        v(math.isfinite(ps.stupen.mnozhitel) and ps.stupen.mnozhitel > 1, f"{d}.stupen.mnozhitel: {ps.stupen.mnozhitel!r} (нужно число > 1)")
    v(r is None or r.vtoroj_den is None, f"{d}: при razryv_otkr.vtoroj_den не определено")
    if m is not None and (ps.maks is None) != (ps.stupen is None):
        itog = p.ves.mnozhitel * verh(ps) * m
        v(itog <= rukavov * (1 + 1e-12), f"{d}: mnozhitel · (maks | stupen.mnozhitel) · maks_signalov = {itog:g} > {rukavov} (сумма позиций больше 100 % капитала)")


def sila(vh, d):
    """s = |g| / σ по дням ряда (NaN — нет окна σ или σ = 0)."""
    g = np.log(vh.o[d.nach] / np.r_[np.nan, d.cl[:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(g) / vn.sigma_dnej(d.cl, OKNO)


def mnozhitel(ps, s, por):
    """Размер m по силе s и порогу стороны por; s не определена — 1 (сделка есть только при определённой σ, кроме `diapazon` с `porog` = 0)."""
    if not math.isfinite(s):
        return 1.0
    if ps.maks is not None:
        return min(max(s / por, 1.0), ps.maks)
    return ps.stupen.mnozhitel if s >= ps.stupen.ot else 1.0


def s_vesom(vh, d, p, sdelki):
    """Сделки с шестым элементом — размером по силе сигнала дня входа; ves.po_sile = null — тот же список."""
    ps = None if p.ves is None else p.ves.po_sile
    if ps is None or not sdelki:
        return sdelki
    r, s = p.razryv_otkr, sila(vh, d)
    out = []
    for t in sdelki:
        k = int(np.searchsorted(d.nach, t[0], side="right")) - 1
        por = r.porog if r.porog_storon is None else (r.porog_storon.dlinnye if t[4] > 0 else r.porog_storon.korotkie)
        out.append((*t[:5], mnozhitel(ps, float(s[k]), por)))
    return out
