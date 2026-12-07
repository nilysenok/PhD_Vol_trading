"""K36: поле `dop.shirota` — дополнительное условие входа дневного движка по широте рынка: доля из 17 бумаг с крайним z цены на том же баре.

Контракт — `KARTOCHKA_23.md`, «`dop.shirota`»; принятые прочтения — `DVIZHOK.md`, «Дополнение K36». Для бумаги z_t = (C_t − SMA_okno) / σ_okno (как у `dop.cena_z`, бар t в окне).
Доля вниз d⁻_t — доля бумаг с z < −`porog`, вверх d⁺_t — с z > +`porog`; в знаменатель входят бумаги, у которых бар с тем же началом t есть и z определён
(нет бара t или полного окна — не входят; σ — как у `cena_z`, `indikatory.std` с полом 1e-12, плоское окно даёт z = 0 и бумага в знаменателе); меньше `MIN_BUMAG` бумаг — вход закрыт. Только бары с началом ≤ t: бар чужой бумаги берётся по точному совпадению времени.
Длинная разрешена при `dolya_min` ≤ d⁻_t ≤ `dolya_max`, короткая — то же по d⁺_t (граница null не проверяется, границы включены). Выход не меняется.
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

BUMAGI = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")      # 17 бумаг диссертации
MIN_BUMAG = 10


@dataclass(frozen=True)
class Shirota:
    okno: int
    porog: float
    dolya_min: Optional[float] = None
    dolya_max: Optional[float] = None


DOPUSTIMO = {
    "dop.shirota.okno": "целое 5..250 (или весь блок null) — окно SMA и σ цены каждой из 17 бумаг, баров tf_signala; бар t в окне (K36)",
    "dop.shirota.porog": "число > 0 — бумага «внизу» при z цены < −порог, «вверху» при z > порог (K36)",
    "dop.shirota.dolya_min": "число 0..1 или null — длинная разрешена при доле «внизу» не меньше, короткая — при доле «вверху» (K36)",
    "dop.shirota.dolya_max": "число 0..1 или null — длинная разрешена при доле «внизу» не больше, короткая — при доле «вверху»; не меньше dolya_min (K36)",
}


def proverit(p, imya, v):
    """Допуски `dop.shirota`; v(условие, сообщение) бросает VariantOshibka."""
    o = p.dop.shirota
    if o is None:
        return
    d = f"{imya}.dop.shirota"
    v(5 <= o.okno <= 250, f"{d}.okno: {o.okno} вне 5..250")
    v(math.isfinite(o.porog) and o.porog > 0, f"{d}.porog: {o.porog!r}")
    for nm, x in (("dolya_min", o.dolya_min), ("dolya_max", o.dolya_max)):
        v(x is None or (math.isfinite(x) and 0 <= x <= 1), f"{d}.{nm}: {x!r} вне 0..1")
    v(o.dolya_min is None or o.dolya_max is None or o.dolya_min <= o.dolya_max, f"{d}: dolya_min больше dolya_max")
    v(p.tf_signala != "1w", f"{d}: tf_signala 1w не определён")
    v(p.rang is None, f"{d}: несовместимо с rang")


def doli(ist, p, o, t, div, den):
    """(d⁻, d⁺, n) на моментах `t` (начала баров): по барам всех бумаг из `BUMAGI`, имеющихся у источника, с тем же началом."""
    n, vniz, vverh = (np.zeros(len(t)) for _ in range(3))
    est_u = ist.tikery(p.tf_signala, den)
    for tk in (x for x in BUMAGI if x in est_u):
        r = ist.ryad(p.tf_signala, p.sessii, tk, div, den)
        if r.n == 0:
            continue
        i = np.minimum(np.searchsorted(r.t, t), r.n - 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (r.c - r.sma("c", o.okno)) / r.std(o.okno)
        zi = np.where(r.t[i] == t, z[i], np.nan)
        est = ~np.isnan(zi)
        n += est
        vniz += est & (zi < -o.porog)
        vverh += est & (zi > o.porog)
    with np.errstate(divide="ignore", invalid="ignore"):
        return vniz / n, vverh / n, n


def uslovie(ist, sg, p, o, div=False, den="fajl"):
    """(длинная, короткая) разрешены по барам `sg`."""
    if ist is None:
        raise ValueError("dop.shirota требует источник рядов всех бумаг")
    vniz, vverh, n = doli(ist, p, o, sg.t, div, den)
    lo = -np.inf if o.dolya_min is None else o.dolya_min
    hi = np.inf if o.dolya_max is None else o.dolya_max
    ok = n >= MIN_BUMAG
    with np.errstate(invalid="ignore"):
        return ok & (vniz >= lo) & (vniz <= hi), ok & (vverh >= lo) & (vverh <= hi)
