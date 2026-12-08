"""K55: поле `razryv_otkr.rynok_bar1` — отбор по первому 10-минутному бару остального рынка.

Контракт — `KARTOCHKA_38.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K55».
r1_i(D) = закрытие первого бара основной сессии дня D / открытие того же бара − 1 (только первый бар). M1(D) — медиана r1 по остальным бумагам из 17 (имеющимся у источника) с первым баром в день D;
сама бумага в медиану не входит; остальных меньше `MIN_BUMAG` — M1 не определена, сделки нет. s = знак разрыва g = O / C(D−1) − 1 (g = 0 — сделки нет).
`protiv`: сделка только если s·M1 < 0; `po`: s·M1 > 0; `otn_protiv`: s·(r1 бумаги − M1) < 0 (строго: M1 = 0 — сделки нет у `protiv` и `po`).
Допуск баров (после `maks_signalov`); известно к закрытию первого бара: при «следующем баре» — до входа, при «закрытии t» — допущение карточки.
"""
import numpy as np

from . import obshchee_k53 as ob, vnutridnevnye as vn
from .shirota import BUMAGI

VIDY = ("protiv", "po", "otn_protiv")
MIN_BUMAG = 5
DOPUSTIMO = {
    "razryv_otkr.rynok_bar1": "null | protiv | po | otn_protiv (K55; допуски — как у razryv_otkr.sila = atr; можно вместе с pered, zapas_do_celi) — r1 = закрытие первого бара дня D / его открытие − 1, M1 — медиана r1 по остальным бумагам "
                              "из 17 с первым баром в день D (без самой бумаги; меньше пяти — сделки нет), s = знак разрыва g = O / C(D−1) − 1; protiv — только если s·M1 < 0, po — только если s·M1 > 0, "
                              "otn_protiv — только если s·(r1 − M1) < 0 (строго; M1 = 0 — сделки нет у protiv и po); отбор после maks_signalov",
}


def proverit(p, r, d, v):
    """Ошибки загрузки `rynok_bar1` блока r набора правил p (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    x = r.rynok_bar1
    if x is None:
        return
    v(x in VIDY, f"{d}.rynok_bar1: {x!r} (protiv, po либо otn_protiv)")
    ob.obshchie(p, r, d, v, "rynok_bar1")


def r1_dnej(vh):
    """(сутки каждого дня ряда, r1 дня): доходность первого бара дня — закрытие первого бара к его открытию."""
    d = vn.Dni(vh)
    if d.n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    return vh.t[d.nach] // vn.SUTKI, vh.c[d.nach] / vh.o[d.nach] - 1.0


def tablica(ist, p, div, den):
    """(тикеры, сутки по возрастанию, r1: сутки × тикеры; NaN — у бумаги нет первого бара в этот день). Один расчёт на источник (кэш на ряде первой бумаги)."""
    imeyutsya = set(ist.tikery(p.tf_vhoda, den))
    est = tuple(t for t in BUMAGI if t in imeyutsya)
    ryady = [ist.ryad(p.tf_vhoda, p.sessii, t, div, den) for t in est]

    def schet():
        dn = [r1_dnej(r) for r in ryady]
        sutki = np.unique(np.concatenate([x[0] for x in dn])) if dn else np.zeros(0, dtype=np.int64)
        R = np.full((len(sutki), len(dn)), np.nan)
        for i, (dni, r1) in enumerate(dn):
            R[np.searchsorted(sutki, dni), i] = r1
        return est, sutki, R
    return ryady[0].kesh(("rynok_bar1", div, den, est), schet) if est else ((), np.zeros(0, dtype=np.int64), np.zeros((0, 0)))


def mediana_ostalnyh(ist, vh, tiker, p, div, den):
    """(сутки, M1 на эти сутки для бумаги tiker): медиана r1 по остальным бумагам; NaN — их меньше `MIN_BUMAG`. Кэш — на ряде бумаги."""
    est, sutki, R = tablica(ist, p, div, den)

    def schet():
        X = np.delete(R, est.index(tiker), axis=1) if tiker in est else R
        M = np.full(len(X), np.nan)
        for i in range(len(X)):
            x = X[i][np.isfinite(X[i])]
            if len(x) >= MIN_BUMAG:
                M[i] = np.median(x)
        return M
    return sutki, vh.kesh(("rynok_bar1_M1", tiker, div, den, est), schet)


def maska(ist, vh, tiker, p, div, den):
    """bool по барам ряда vh: день бара проходит отбор `rynok_bar1` (NaN — не проходит). Одна маска на обе стороны: условие зависит от знака разрыва, не от стороны сделки."""
    d = vn.Dni(vh)
    if d.n == 0:
        return np.zeros(vh.n, dtype=bool)
    sutki, M = mediana_ostalnyh(ist, vh, tiker, p, div, den)
    dni, r1 = r1_dnej(vh)
    M1 = M[np.searchsorted(sutki, dni)]
    s = np.sign(vh.o[d.nach] / np.r_[np.nan, d.cl[:-1]] - 1.0)
    with np.errstate(invalid="ignore"):
        ok = {"protiv": s * M1 < 0, "po": s * M1 > 0, "otn_protiv": s * (r1 - M1) < 0}[p.razryv_otkr.rynok_bar1]
    return np.repeat(ok, d.baru)
