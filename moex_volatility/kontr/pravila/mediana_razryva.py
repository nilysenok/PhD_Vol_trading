"""K51: поле `razryv_otkr.mediana_maks` — фильтр общего разрыва рынка.

Контракт — `KARTOCHKA_35.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K51».
m(D) — медиана величин g_i / σ_i по всем бумагам из 17 (имеющимся у источника) с открытием в день D и определённой σ: g_i = ln(O_i / C_i(D−1)) — разрыв дня D (O — открытие первого бара дня),
σ_i — стандартное отклонение (ddof = 1) логарифмических дневных доходностей за 20 дней до D (тот же расчёт, что у `sila = z` с окном 20: `vnutridnevnye.sigma_dnej`). Известно на открытии D:
используется только цена открытия первого бара дня D и закрытия дней до D. Сделки дня D разрешены, только если |m(D)| ≤ k (граница включена; m не определена — сделок нет). Допуском баров, то есть после `maks_signalov`.
"""
import math

import numpy as np

from . import obshchee_k51 as ob, ves_po_sile as vps, vnutridnevnye as vn
from .shirota import BUMAGI

DOPUSTIMO = {
    "razryv_otkr.mediana_maks": "null или число > 0 (K51; несовместимо с ves.storony, cel_posle, oborot_rang, vtoroj_den, uderzhanie_dnej, povtor, limit, podtverzhdenie, stop, maks_signalov_storony, sila = diapazon, ves.po_sile) — "
                                "сделки дня D разрешены, только если |m(D)| ≤ значения, m — медиана g / σ по всем бумагам из 17 с открытием в день D и определённой σ (g = ln(O / C(D−1)), σ — ddof = 1, 20 дней до D); "
                                "известно на открытии; граница включена; m не определена — сделок нет; отбор после maks_signalov",
}


def proverit(p, r, d, v):
    """Ошибки загрузки `mediana_maks` набора правил p с блоком r (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    k = r.mediana_maks
    if k is None:
        return
    ob.obshchie(p, d + ".mediana_maks", v, "mediana_maks")
    v(not isinstance(k, bool) and math.isfinite(k) and k > 0, f"{d}.mediana_maks: {k!r} (нужно число > 0)")


def razryv_sigma(vh):
    """(сутки каждого дня ряда, g / σ дня; NaN — нет предыдущего дня, нет окна σ или σ = 0). Используются открытие первого бара дня и закрытия дней до D."""
    d = vn.Dni(vh)
    if d.n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    g = np.log(vh.o[d.nach] / np.r_[np.nan, d.cl[:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        return vh.t[d.nach] // vn.SUTKI, g / vn.sigma_dnej(d.cl, vps.OKNO)


def tablica(ist, p, div, den):
    """(сутки по возрастанию, m(D) на эти сутки; NaN — нет ни одной бумаги с определённой g / σ). Один расчёт на источник: кэш на ряде первой имеющейся бумаги."""
    imeyutsya = set(ist.tikery(p.tf_vhoda, den))
    est = [t for t in BUMAGI if t in imeyutsya]
    ryady = [ist.ryad(p.tf_vhoda, p.sessii, t, div, den) for t in est]

    def schet():
        dn = [razryv_sigma(r) for r in ryady]
        sutki = np.unique(np.concatenate([x[0] for x in dn])) if dn else np.zeros(0, dtype=np.int64)
        z = np.full((len(sutki), len(dn)), np.nan)
        for i, (dni, zz) in enumerate(dn):
            z[np.searchsorted(sutki, dni), i] = zz
        m = np.full(len(sutki), np.nan)
        est_z = np.isfinite(z).any(axis=1)
        m[est_z] = [np.median(x[np.isfinite(x)]) for x in z[est_z]]
        return sutki, m
    return ryady[0].kesh(("mediana_maks", div, den, tuple(est)), schet) if est else (np.zeros(0, dtype=np.int64), np.zeros(0))


def maska(ist, vh, p, div, den):
    """bool по барам ряда vh: |m(D)| ≤ mediana_maks для дня бара (m не определена — False)."""
    sutki, m = tablica(ist, p, div, den)
    with np.errstate(invalid="ignore"):
        return np.abs(m[np.searchsorted(sutki, vh.t // vn.SUTKI)]) <= p.razryv_otkr.mediana_maks
