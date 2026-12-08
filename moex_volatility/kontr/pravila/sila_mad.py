"""K53: силы `z_mad` (S1) и `polosa_mad` (S2) блока `razryv_otkr` — те же оценки, что `z` и `polosa_doh`, но с устойчивой σ.

Контракт — `KARTOCHKA_36.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K53».
σ_MAD = 1,4826 · медиана |r − медиана(r)| по `okno` дневным доходностям дней D−okno … D−1 (день D не входит). Нулевая оценка либо нет полного окна — сигнала нет.
`z_mad`: r — логарифмические доходности (как `sigma_dnej`), z = ln(O / C(D−1)) / σ_MAD; покупка при z < −porog, продажа при z > porog (строго, как `z`).
`polosa_mad`: r(d) = C(d) / C(d−1) − 1 (как `polosa_doh`), m — медиана r, g = O / C(D−1) − 1; покупка при g < m − porog·σ_MAD, продажа при g > m + porog·σ_MAD (строго).
"""
import numpy as np

from . import obshchee_k53 as ob, vnutridnevnye as vn

SILY = ("z_mad", "polosa_mad")
K_MAD = 1.4826
OPISANIE = "z_mad (только S1, K53; допуски — как у atr): z = ln(O / C(D−1)) / σ_MAD, σ_MAD = 1,4826 · медиана |r − медиана r| по okno логарифмическим дневным доходностям до D; покупка при z < −porog, продажа при z > porog | " \
           "polosa_mad (только S2, K53; допуски — как у atr): как polosa_doh, но m — медиана, σ = σ_MAD по okno простым дневным доходностям до D; g < m − porog·σ — покупка, g > m + porog·σ — продажа (строго)"


def proverit(p, r, d, v):
    """Ошибки загрузки при `sila` = `z_mad` | `polosa_mad` блока r набора правил p (d — путь для сообщений)."""
    if r.sila in SILY:
        ob.obshchie(p, r, d, v, f"sila = {r.sila}")


def mediana_sigma(w):
    """(медиана, σ_MAD) по строкам окон w; нулевая σ — NaN, строка с NaN — NaN."""
    with np.errstate(invalid="ignore"):
        m = np.median(w, axis=1)
        s = K_MAD * np.median(np.abs(w - m[:, None]), axis=1)
    return m, np.where(s == 0.0, np.nan, s)


def signal(vh, d, r):
    """(длинная, короткая) по дням для `sila = z_mad` | `polosa_mad`."""
    cp = np.r_[np.nan, d.cl[:-1]]
    with np.errstate(invalid="ignore", divide="ignore"):
        if r.sila == "z_mad":
            _, s = mediana_sigma(vn.okna(np.r_[np.nan, np.diff(np.log(d.cl))], r.okno))
            z = np.log(vh.o[d.nach] / cp) / s
            return z < -r.porog, z > r.porog
        m, s = mediana_sigma(vn.okna(np.r_[np.nan, d.cl[1:] / d.cl[:-1] - 1.0], r.okno))
        g = vh.o[d.nach] / cp - 1.0
        return g < m - r.porog * s, g > m + r.porog * s
