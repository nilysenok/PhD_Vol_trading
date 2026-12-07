"""K37: относительный разрыв `razryv_otkr.otnositelno_indeksa` — разрыв бумаги за вычетом разрыва индекса и относительные дневные доходности для σ.

Контракт — `KARTOCHKA_24.md`, «`razryv_otkr.otnositelno_indeksa`»; принятые прочтения — `DVIZHOK.md`, «Дополнение K37». Индекс — 10-минутные бары основной сессии (`ist.indeks("10m", …)`);
дни индекса и бумаги сопоставляются по календарной дате. g^инд(D) = ln(O^инд / C^инд(D−1)): O^инд — открытие первого бара индекса дня D (его начало обязано совпасть с началом первого бара бумаги),
C^инд(D−1) — закрытие последнего бара индекса в календарный день предыдущего дня бумаги. Нет дня индекса (или совпадения начала) — NaN, сигнала нет.
Относительная дневная доходность дня d: ln(C(d) / C(d−1)) − ln(C^инд(d) / C^инд(d−1)) (закрытия последних баров дней); NaN, если у индекса нет одного из дней.
"""
import numpy as np

from . import vnutridnevnye as vn


def _den_indeksa(ind):
    """(Dni индекса, календарные дни индекса — целые сутки от эпохи)."""
    di = vn.Dni(ind)
    return di, ind.t[di.nach] // vn.SUTKI


def otnositelnye(vh, d, ind):
    """(g^инд, относительные дневные доходности) по дням бумаги; NaN — не определено. ind — ряд индекса (`signaly.Ryad`) 10-минутных баров основной сессии."""
    gi, rd = np.full(d.n, np.nan), np.full(d.n, np.nan)
    if ind is None or ind.n == 0 or d.n == 0:
        return gi, rd
    di, dni_i = _den_indeksa(ind)
    dni_b = vh.t[d.nach] // vn.SUTKI
    j = np.minimum(np.searchsorted(dni_i, dni_b), di.n - 1)
    est = dni_i[j] == dni_b                                              # у индекса есть день с той же календарной датой
    cl_i = np.where(est, di.cl[j], np.nan)                               # закрытие дня индекса, сопоставленного дню бумаги
    pervyj = np.where(est & (ind.t[di.nach[j]] == vh.t[d.nach]), ind.o[di.nach[j]], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        gi[1:] = np.log(pervyj[1:] / cl_i[:-1])
        rd[1:] = np.log(d.cl[1:] / d.cl[:-1]) - np.log(cl_i[1:] / cl_i[:-1])
    return gi, rd


def sigma_ryada(x, okno):
    """σ (ddof = 1) по `okno` прошлым значениям x (день D в окно не входит) — как `vnutridnevnye.sigma_dnej`; NaN — нет окна, NaN в окне или размах окна 0."""
    w = vn.okna(x, okno)
    return np.where(np.ptp(w, axis=1) == 0.0, np.nan, np.std(w, axis=1, ddof=1))
