"""K28: общее для внутридневных блоков `nochnoj` и `razryv_otkr` — 10-минутные бары основной сессии, дни, оценки `z` и `polosa`, фильтры, позиции и комиссия.

Контракты — `KARTOCHKA_16.md`, `KARTOCHKA_17.md`; принятые прочтения — `DVIZHOK.md`, «Дополнение K28».
Ряд бумаги — `ist.ryad("10m", "osnovnaya", тикер, div, den)` (бары основной сессии, при `dividendy` — скорректированные назад, `dv` — поправка K16).
День бумаги — календарная дата баров ряда; F(D) — первый бар дня, L(D) — последний, C(D) — закрытие L(D) в ряду варианта; D−1 — предыдущий день бумаги с барами.
Ничего не кэшируется: ряды берутся из источника (ключи `ist.ryad` и `Ryad.kesh` фильтров — полные), оценки считаются заново из аргументов.
"""
import re

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import oborot, signaly, storony

SUTKI = 86400 * 10 ** 9
MINUTA = 60 * 10 ** 9
MIN_BAROV = 10                              # день короче — сигнала нет
NACHALO, KONEC = 9 * 60 + 50, 19 * 60       # основная сессия: начало бара в [09:50, 19:00)
BLOKI = ("rang", "razryv_div", "nochnoj", "razryv_otkr", "impuls", "lozhnyj_proboj", "shok", "polosa_chas", "polosa_den")      # K35: + impuls, lozhnyj_proboj; K46: + shok; K54: + polosa_chas, polosa_den
VNUTRIDNEVNYE = BLOKI[2:]                   # блоки на 10-минутных барах (`den = osnovnaya` обязателен)


def vremya(s):
    """Минуты суток из строки `ЧЧ:ММ` — начало 10-минутного бара основной сессии; None — строка не такая (формат, вне [09:50, 19:00), не кратно 10 минутам)."""
    m = re.fullmatch(r"(\d\d):(\d\d)", s) if isinstance(s, str) else None
    if m is None or int(m[2]) > 59:
        return None
    x = int(m[1]) * 60 + int(m[2])
    return x if NACHALO <= x < KONEC and x % 10 == 0 else None


def oshibki(p, d, v, svoj, dlinnye=False):
    """Общая часть ошибок загрузки обоих блоков (контракты 16 и 17). svoj — имя блока; v(условие, сообщение) бросает VariantOshibka."""
    v(p.tf_signala == "10m" and p.tf_vhoda == "10m", f"{d}: tf_signala и tf_vhoda только 10m")
    v(p.sessii == "osnovnaya", f"{d}: sessii только osnovnaya")
    v(not dlinnye or p.napravleniya == "dlinnye", f"{d}: napravleniya только dlinnye")
    v(p.vhod.baza == "cena", f"{d}: vhod.baza только cena")
    v(not p.vhod.razvorot, f"{d}: vhod.razvorot не определён")
    y = p.vyhod
    v(y.srednyaya.tip == "net", f"{d}: vyhod.srednyaya.tip только net")
    v(y.max_bar is None and y.stop_atr is None and y.cel_atr is None and y.chastichnyj is None and y.pauza == 0,
      f"{d}: max_bar, stop_atr, cel_atr, chastichnyj, pauza не определены")
    v(p.otbor.n_sil is None and p.otbor.pribylnost is None and p.otbor.sila == "z", f"{d}: otbor.* не определён")
    v(p.ansambl is None, f"{d}: ansambl не определён")
    v(p.parametry.rezhim == "postoyannye", f"{d}: parametry.rezhim только postoyannye")
    v(all(getattr(p, b) is None for b in BLOKI if b != svoj), f"{d}: блоки {', '.join(BLOKI)} взаимно исключают друг друга")
    v(p.dop == type(p.dop)() and p.obem == type(p.obem)(), f"{d}: dop.* и obem.* не определены")


def proverit_den(variant, v):
    """`den = osnovnaya` обязателен при любом из двух блоков (поле `den` — у карточки, не у набора правил)."""
    est = any(getattr(s, b) is not None for s in (variant.S1, variant.S2) for b in VNUTRIDNEVNYE)
    v(not est or variant.den == "osnovnaya", f"{' / '.join(VNUTRIDNEVNYE)}: den только osnovnaya")


class Dni:
    """Дни ряда `vh`: nach[k], kon[k] — первый и последний бар дня k, cl[k] — закрытие дня, minuty[i] — минуты суток начала бара i."""

    def __init__(self, vh):
        if vh.n == 0:
            self.nach = self.kon = np.zeros(0, dtype=np.int64)
        else:
            self.nach = np.r_[0, np.flatnonzero(np.diff(vh.t // SUTKI)) + 1].astype(np.int64)
            self.kon = np.r_[self.nach[1:] - 1, vh.n - 1].astype(np.int64)
        self.minuty = (vh.t % SUTKI) // MINUTA
        self.cl = vh.c[self.kon]
        self.n = len(self.nach)
        self.baru = self.kon - self.nach + 1


def okna(x, m):
    """Строка k — x[k−m:k] (день k в окно не входит); k < m — NaN."""
    out = np.full((len(x), m), np.nan)
    if len(x) > m:
        out[m:] = sliding_window_view(x, m)[:len(x) - m]
    return out


def sigma_dnej(cl, okno):
    """σ (ddof = 1) ln(C(d) / C(d−1)) за `okno` дней d ≤ D−1 для каждого дня D; NaN — нет окна или σ = 0 (размах окна 0)."""
    w = okna(np.r_[np.nan, np.diff(np.log(cl))], okno)
    return np.where(np.ptp(w, axis=1) == 0.0, np.nan, np.std(w, axis=1, ddof=1))


def polosa(cl, m, dop=None):
    """(SMA, σ_C ddof = 1) по m закрытиям дней ≤ D−1 и, если задан, ещё по `dop` (цена решения каждого дня); NaN σ_C — нет окна или σ_C = 0."""
    w = okna(cl, m)
    if dop is not None:
        w = np.c_[w, dop]
    return w.mean(axis=1), np.where(np.ptp(w, axis=1) == 0.0, np.nan, np.std(w, axis=1, ddof=1))


def bar_vremeni(d, k, vv):
    """Бар дня k для выхода по времени vv (минуты суток): бар с началом vv, иначе последний бар с началом раньше; None — такого нет."""
    mn = d.minuty[d.nach[k]:d.kon[k] + 1]
    i = np.flatnonzero(mn == vv)
    if len(i):
        return int(d.nach[k] + i[0])
    i = np.flatnonzero(mn < vv)
    return int(d.nach[k] + i[-1]) if len(i) else None


def dopusk(ist, vh, tiker, p, div, den):
    """(длинная, короткая) по барам: `trend` и `rynok` теми же функциями дневного сигнала; дневной ряд виден барам дня D по дню D−1 (K14)."""
    ok_l, ok_s = signaly._fil_trend(ist, vh, tiker, p, div, den)
    rn = signaly._fil_rynok(ist, vh, p, den)
    if p.otbor.oborot is not None:                                   # K38: `otbor.oborot` — допуск по рангу оборота (только razryv_otkr, `oborot.proverit`)
        rn = rn & oborot.maska(ist, p, tiker, vh.t, den)
    if p.razryv_otkr is not None and p.razryv_otkr.filtr_dlinnyh is not None:       # K48: `filtr_dlinnyh` — только покупки (`storony.filtr`)
        ok_l = ok_l & storony.filtr(ist, vh, p, den)
    r = p.razryv_otkr
    if r is not None and (r.oborot_rang is not None or r.mediana_maks is not None):          # K51: отбор бумаг по рангу оборота и фильтр общего разрыва рынка (допуск баров, после maks_signalov)
        from . import mediana_razryva, oborot_rang                                          # локально: модули импортируют этот
        if r.oborot_rang is not None:
            rn = rn & oborot_rang.maska(ist, vh, tiker, p, div, den)
        if r.mediana_maks is not None:
            rn = rn & mediana_razryva.maska(ist, vh, p, div, den)
    if r is not None and r.dolya_oborota is not None:                                       # K53: оборот первого бара известен только здесь (тикер) — в кэш ряда для `dolya_oborota.s_vesom`
        from . import dolya_oborota
        dolya_oborota.zapomnit(vh, tiker)
    if r is not None and r.porog_likvid is not None:                                        # K54: ранг оборота бумаги (тикер известен только здесь) — в кэш ряда для `porog_likvid.signal`
        from . import porog_likvid
        porog_likvid.zapomnit(ist, vh, tiker, p, div, den)
    if r is not None and (r.rynok_bar1 is not None or r.pered is not None):                 # K55: отбор по первому бару рынка и по движению перед разрывом (допуск баров, после maks_signalov)
        from . import pered, rynok_bar1                                                     # локально: модули импортируют этот
        if r.rynok_bar1 is not None:
            rn = rn & rynok_bar1.maska(ist, vh, tiker, p, div, den)
        if r.pered is not None:
            rn = rn & pered.maska_bar(vh, r.pered)
    if r is not None and (r.porog_sigma is not None or r.cel_sigma is not None):            # K58: класс σ бумаги (тикер известен только здесь) — в кэш ряда для `porog_sigma.signal` и `cel_sigma.dlya_dnya`
        from . import klass_sigma
        klass_sigma.zapomnit(ist, vh, tiker, p, div, den)
    if r is not None and r.otrasl_odin is not None:                                         # K59: z соседей бумаги по группе (тикер известен только здесь) — в кэш ряда для `otrasl_odin.maska`
        from . import otrasl_odin
        otrasl_odin.zapomnit(ist, vh, tiker, p, div, den)
    if r is not None and (r.sklonnost is not None or r.bez_bumag is not None or r.filtr_korotkih is not None):       # K60: `sklonnost`, `bez_bumag`, `filtr_korotkih` (допуск баров, после maks_signalov)
        from . import dopusk_k60
        return dopusk_k60.primenit(ist, vh, tiker, p, den, ok_l & rn, ok_s & rn)
    return ok_l & rn, ok_s & rn


def raschet(vh, sdelki, comm):
    """(pos, gross, kom, сделки (k, 4)) по барам ряда из списка сделок [(бар входа, цена входа, бар выхода | None, цена выхода, сторона ±1)].

    Цены — ряда варианта. Бар b сделки: доход s·ln(конец / начало), начало — цена входа (бар входа) или закрытие b−1, конец — цена выхода (бар выхода) или закрытие b;
    дивиденд `dv[b]` (K16) получает позиция, стоявшая на начало бара (b > бара входа). pos[b] — позиция на конец бара b. Комиссия comm на вход и на выход.
    Сделка = (бар входа, сторона, gross, комиссия); не закрытая к концу ряда — только с комиссией входа."""
    n = vh.n
    pos, gro, kom, tr = np.zeros(n), np.zeros(n), np.zeros(n), []
    dv = np.zeros(n) if vh.dv is None else vh.dv
    for ie, pe, ix, px, s, *vv in sdelki:
        w = vv[0] if vv else 1.0                                     # K49: размер сделки `ves.po_sile` (шестой элемент); без него — 1
        prod = len(vv) > 1 and vv[1]                                 # K56: седьмой элемент True — вторая часть сделки `cel2` (тот же вход; строка сделки — прежняя, доход и комиссия складываются)
        kon = n - 1 if ix is None else ix
        g = 0.0
        for b in range(ie, kon + 1):
            nach = pe if b == ie else vh.c[b - 1]
            konec = px if b == ix else vh.c[b]
            x = s * np.log(konec / nach) + (s * dv[b] if b > ie else 0.0)
            gro[b] += w * x
            g += w * x
        if prod:
            pos[ie:(n if ix is None else ix)] += w * s
        else:
            pos[ie:(n if ix is None else ix)] = w * s
        kom[ie] += w * comm
        if ix is not None:
            kom[ix] += w * comm
        kk = w * comm * (1 if ix is None else 2)
        if prod:
            tr[-1] = (tr[-1][0], float(s), tr[-1][2] + g, tr[-1][3] + kk)      # K61: бар входа — сделки (у `cel2` тот же; у добора часть входит позже)
        else:
            tr.append((ie, float(s), g, kk))
    return pos, gro, kom, np.array(tr, dtype=np.float64).reshape(-1, 4)


def baru(ist, p, es, bumagi, comm, razgon, div, den, pa_pb, schet):
    """(pos, gro, kom, sdel) как у `pokazateli_schet._baru`: каждый — {e: {тикер}}; сделки — со входом в [pa, pb) периода показателей.
    schet(vh, d, dop, e, razgon) → список сделок для `raschet`."""
    pos, gro, kom, sdel = ({e: {} for e in es} for _ in range(4))
    for t in bumagi:
        vh = ist.ryad(p.tf_vhoda, p.sessii, t, div, den)
        d, dop = Dni(vh), dopusk(ist, vh, t, p, div, den)
        a, b = pa_pb[t]
        for e in es:
            x = raschet(vh, schet(vh, d, dop, e, razgon), comm)
            pos[e][t], gro[e][t], kom[e][t] = x[0], x[1], x[2]
            sdel[e][t] = [x[3][(x[3][:, 0] >= a) & (x[3][:, 0] < b)] if len(x[3]) else x[3]]
    return pos, gro, kom, sdel
