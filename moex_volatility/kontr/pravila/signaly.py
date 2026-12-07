"""K13: сигналы S1/S2 на любом таймфрейме. Источник баров `Istochnik`, подготовка массивов для автомата `gotovit`.

Все условия считаются на закрытии бара; старший ТФ виден барам входа только после своего закрытия (`indikatory.izvestnyj`).
Результат `Nabor` — массивы по барам входа: sig (+1/−1/0: вход на закрытии бара), sila (сила сигнала для отбора N),
vyh (выход «к средней» по закрытому бару), zz (z-оценка известного старшего бара), atr (ATR для стопов).
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from . import dannye_tf, dividendy, ibs, indikatory as ik, nedelya, novye_bazy, obem_z, shirota, sobytie


class Ryad:
    """Бары одного инструмента на одном ТФ как массивы + кэш производных величин."""

    def __init__(self, df, tf=None, sobytiya=None):
        """sobytiya (K16) — [(последний день с дивидендом, дивиденд в ценах данных)]: цены open/high/low/close скорректированы назад на дивиденды
        (`dividendy.korrektirovka`), `craw` — закрытие без поправки, `dv` — поправка дохода бара отсечки для автомата (None — выплат нет)."""
        self.tf = tf
        d = df.sort_values("datetime").reset_index(drop=True)
        self.t = ik.starty(d)
        self.o, self.h, self.l, self.c, self.v = (d[k].values.astype(np.float64) for k in ("open", "high", "low", "close", "volume"))
        self.n = len(d)
        self._k = {}
        self.craw, self.dv = self.c, None
        if sobytiya:
            F, self.dv = dividendy.korrektirovka(self.t.astype("datetime64[ns]").astype("datetime64[D]"), self.c, sobytiya)
            if F is not None:
                self.o, self.h, self.l, self.c = self.o * F, self.h * F, self.l * F, self.c * F

    def kesh(self, key, fn):
        if key not in self._k:
            self._k[key] = fn()
        return self._k[key]

    def sma(self, x, w):
        return self.kesh(("sma", x, w), lambda: ik.sma(self.c if x == "c" else self.v if x == "v" else self.craw * self.v, w))

    def std(self, w):
        return self.kesh(("std", w), lambda: ik.std(self.c, w))


class Istochnik:
    """Бары по ТФ: zagruzit_bary(tf) → {ticker: DataFrame}, zagruzit_indeks(tf) → DataFrame. Фильтр сессий и кэш."""

    def __init__(self, zagruzit_bary, zagruzit_indeks, dividendy=None):
        """dividendy (K16) — словарь {тикер: [(последний день с дивидендом, дивиденд)]} или функция тикер → такой список; None — выплат нет."""
        self._zb, self._zi, self._dv = zagruzit_bary, zagruzit_indeks, dividendy
        self._bary, self._ryady, self._indeksy = {}, {}, {}

    def sobytiya(self, ticker):
        if self._dv is None:
            raise ValueError("вариант с dividendy=true, а источник создан без таблицы дивидендов")
        return list(self._dv(ticker) if callable(self._dv) else self._dv.get(ticker, []))

    @staticmethod
    def _filtr(df, tf, sessii):
        if tf != "1d" and sessii == "osnovnaya" and "sessiya" in df.columns:
            df = df[df["sessiya"] == "osnovnaya"]
        return df

    def _bary_tf(self, tf):
        if tf not in self._bary:
            self._bary[tf] = self._zb(tf)
        return self._bary[tf]

    def _indeks_tf(self, tf):
        if ("df", tf) not in self._indeksy:
            self._indeksy[("df", tf)] = self._zi(tf)
        return self._indeksy[("df", tf)]

    def den_bumagi(self, ticker):
        """K17: дневные бары бумаги из 10-минуток основной сессии (`dannye_tf.den_osnovnoj`)."""
        return dannye_tf.den_osnovnoj(self._bary_tf("10m")[ticker])

    def den_indeksa(self):
        """K17: дневные бары индекса из 10-минуток основной сессии — тем же правилом, что у бумаги."""
        return dannye_tf.den_osnovnoj(self._indeks_tf("10m"))

    def tikery(self, tf, den="fajl"):
        """K36: тикеры источника (для `dop.shirota`): при `den = osnovnaya` и tf = 1d — как у `den_bumagi` (из 10-минуток)."""
        return list(self._bary_tf("10m" if den == "osnovnaya" and tf == "1d" else tf))

    def ryad(self, tf, sessii, ticker, div=False, den="fajl"):
        """Ряд бумаги; div=True (K16) — цены скорректированы назад на дивиденды (отдельный ряд, исходный не меняется).
        den="osnovnaya" (K17) при tf="1d" — дневной бар из 10-минуток основной сессии вместо дневного файла (на другие ТФ не действует)."""
        osn = den == "osnovnaya" and tf == "1d"
        k = (tf, sessii, ticker) + (("div",) if div else ()) + (("osn",) if osn else ())
        if k not in self._ryady:
            df = self.den_bumagi(ticker) if osn else self._filtr(self._bary_tf(tf)[ticker], tf, sessii)
            self._ryady[k] = Ryad(df, tf, self.sobytiya(ticker) if div else None)
        return self._ryady[k]

    def indeks(self, tf, sessii, den="fajl"):
        osn = den == "osnovnaya" and tf == "1d"
        k = (tf, sessii) + (("osn",) if osn else ())
        if k not in self._indeksy:
            df = self.den_indeksa() if osn else self._filtr(self._indeks_tf(tf), tf, sessii)
            self._indeksy[k] = Ryad(df, tf)
        return self._indeksy[k]


@dataclass
class Nabor:
    t: np.ndarray
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    atr: np.ndarray
    sig: np.ndarray
    sila: np.ndarray
    vyh: np.ndarray
    zz: np.ndarray
    dv: Optional[np.ndarray] = None       # K16: поправка дохода бара отсечки (None — дивидендов нет); см. dividendy.korrektirovka


def _otobrazhenie(vh, drugoj):
    """(idx, zav) для старшего ряда; для того же ряда — тождество. Дневной ряд при входе младше дня — с первого бара следующего дня (K14, T2)."""
    if drugoj is vh:
        return np.arange(vh.n, dtype=np.int64), np.ones(vh.n, dtype=bool)
    if drugoj.tf == "1d" and vh.tf != "1d":
        return ik.izvestnyj_den(vh.t, drugoj.t)
    return ik.izvestnyj(vh.t, drugoj.t)


def _x_otnositelno(ist, sg, p, den="fajl"):
    """K16, `vhod.baza = otnositelno_indeksa`: x = ln C бумаги − ln C индекса на барах `tf_signala`, совмещение по началу бара; нет бара индекса
    (или нет цены) — NaN: окна с таким баром не дают ни средней, ни сигнала, ни выхода «к средней»."""
    ind = ist.indeks(p.tf_signala, p.sessii, den)

    def schet():
        x = np.full(sg.n, np.nan)
        if ind.n == 0:
            return x
        i = np.minimum(np.searchsorted(ind.t, sg.t), ind.n - 1)
        ok = (ind.t[i] == sg.t) & (ind.c[i] > 0) & (sg.c > 0)
        x[ok] = np.log(sg.c[ok]) - np.log(ind.c[i[ok]])
        return x
    return sg.kesh(("x_indeks",), schet)


def _usloviya_signala(sg, sid, p, x=None):
    """На старшем ряду: (длинный вход, короткий вход, z, σ-порог-сила, выход-z, выход-пересечение). x — ряд, по которому считаются z и
    полоса (K16: отношение к индексу); None — цена закрытия бумаги."""
    w, por = p.vhod.okno, p.vhod.porog
    if x is None:
        r, m, s = sg.c, sg.sma("c", w), sg.std(w)
    else:
        r, m, s = x, ik.sma(x, w), ik.std(x, w)      # K22: средняя и σ x не кэшируются на общем ряде (x зависит от базы; ключ по окну давал чужие статистики)
    z = (r - m) / s
    valid = ~np.isnan(m)
    if sid == "S1":
        cl, cs = valid & (z < -por), valid & (z > por)
    else:
        cl, cs = valid & (r <= m - por * s), valid & (r >= m + por * s)
    pc, pm = np.r_[r[0], r[:-1]], np.r_[m[0], m[:-1]]
    per = np.zeros(sg.n, dtype=bool)
    per[1:] = (((pc[1:] < pm[1:]) & (r[1:] >= m[1:])) | ((pc[1:] > pm[1:]) & (r[1:] <= m[1:])))
    return cl, cs, z, valid, per


def _fil_dop(sg, p, cl, cs):
    d = p.dop
    if d.rezhim_vol_max is not None or d.rezhim_vol_min is not None:
        a14 = ik.atr(sg.h, sg.l, sg.c, 14)
        a50 = ik.sma(a14, 50)
        vr = a14 / np.where(np.isnan(a50) | (a50 < 1e-12), 1e-12, a50)
        if d.rezhim_vol_max is not None:
            f = ~np.isnan(vr) & (vr < d.rezhim_vol_max)
            cl, cs = cl & f, cs & f
        if d.rezhim_vol_min is not None:          # K16: зеркало; нет SMA50 от ATR14 — вход закрыт (а не «отношение огромно»)
            f = ~np.isnan(vr) & ~np.isnan(a50) & (vr > d.rezhim_vol_min)
            cl, cs = cl & f, cs & f
    if d.serija is not None:
        n, k = d.serija.n, d.serija.k
        red = pd.Series((sg.c < sg.o).astype(float)).rolling(n).sum().values
        grn = pd.Series((sg.c > sg.o).astype(float)).rolling(n).sum().values
        cl, cs = cl & ~np.isnan(red) & (red >= k), cs & ~np.isnan(grn) & (grn >= k)
    if d.cena_z is not None:                  # K21: z цены самой бумаги (с бара t), длинная при z < −porog, короткая при z > porog; нет SMA — вход закрыт
        w = d.cena_z.okno
        zc = (sg.c - sg.sma("c", w)) / sg.std(w)
        cl, cs = cl & (zc < -d.cena_z.porog), cs & (zc > d.cena_z.porog)
    if d.obem_z is not None:                  # K35: z ln объёма бара по `okno` прошлым барам (`obem_z.py`); нет окна, объём 0 или σ = 0 — вход закрыт
        ok = obem_z.uslovie(sg.v, d.obem_z)
        cl, cs = cl & ok, cs & ok
    if d.ibs is not None:                     # K36: положение закрытия в диапазоне бара t (`ibs.py`); H = L — вход закрыт
        il, ic = ibs.uslovie(sg, d.ibs)
        cl, cs = cl & il, cs & ic
    return cl, cs


def _fil_shirota(ist, sg, p, cl, cs, div=False, den="fajl"):
    """K36: `dop.shirota` — доля из 17 бумаг с крайним z цены на том же баре (`shirota.py`); бары чужих бумаг — только с началом t. Нужен источник `ist` всех бумаг, поэтому отдельно от `_fil_dop`."""
    if p.dop.shirota is None:
        return cl, cs
    sl, ss = shirota.uslovie(ist, sg, p, p.dop.shirota, div, den)
    return cl & sl, cs & ss


def _fil_sobytie(ist, sg, tiker, p, cl, cs):
    """K37: `dop.sobytie` — вход закрыт в окне дивидендной отсечки бумаги (`sobytie.py`); даты — из таблицы дивидендов источника. Нужен `ist` и тикер, поэтому отдельно от `_fil_dop`."""
    if p.dop.sobytie is None:
        return cl, cs
    sl, ss = sobytie.uslovie(ist, sg, tiker, p.dop.sobytie)
    return cl & sl, cs & ss


def _fil_obem(sg, p, cl, cs):
    o = p.obem
    if o.min_obem is not None:
        vs = sg.sma("v", o.min_obem.okno)
        plokho = ~np.isnan(vs) & (vs > 0) & (sg.v < o.min_obem.doli * vs)
        cl, cs = cl & ~plokho, cs & ~plokho
    if o.max_obem is not None:
        vs = sg.sma("v", o.max_obem.okno)
        plokho = ~np.isnan(vs) & (vs > 0) & (sg.v >= o.max_obem.doli * vs)
        cl, cs = cl & ~plokho, cs & ~plokho
    if o.oborot is not None:
        mo = sg.sma("cv", o.oborot.okno)
        ok = ~np.isnan(mo) & (mo >= o.oborot.min_rub)
        cl, cs = cl & ok, cs & ok
    return cl, cs


def _fil_trend(ist, vh, ticker, p, div=False, den="fajl"):
    """(okL, okS) на барах входа по фильтру долгого тренда."""
    t = p.trend
    ok = np.ones(vh.n, dtype=bool)
    if t.rezhim == "net":
        return ok, ok
    tr = vh if t.tf == p.tf_vhoda else ist.ryad(t.tf, p.sessii, ticker, div, den)
    idx, _ = _otobrazhenie(vh, tr)
    if t.rezhim == "po_trendu":
        m = tr.sma("c", t.okno)
        napr = np.sign(tr.c - m)
        napr = np.where(np.isnan(m), 0.0, napr)
        if t.naklon:
            nakl = np.sign(np.r_[np.nan, np.diff(m)])
            napr = np.where(nakl == napr, napr, 0.0)
        d = ik.vzyat(napr, idx, 0.0)
        return d > 0, d < 0
    a = ik.adx(tr.h, tr.l, tr.c, t.adx_okno)
    ok = ik.vzyat(~np.isnan(a) & (a < t.adx_porog), idx, False).astype(bool)
    return ok, ok


def _fil_rynok(ist, vh, p, den="fajl"):
    r = p.rynok
    if r.rezhim == "net":
        return np.ones(vh.n, dtype=bool)
    ind = ist.indeks(r.tf, p.sessii, den)
    idx, _ = _otobrazhenie(vh, ind)
    m = ind.sma("c", r.okno)
    usl = (ind.c > m) if r.rezhim == "vyshe" else (ind.c < m)
    return ik.vzyat(usl & ~np.isnan(m), idx, False).astype(bool)


def _nedelya(ist, vh, p, den):
    """K24: (недельный ряд, idx, zav) для дневного ряда бумаги `vh`. Ряд зависит от дневного ряда бумаги (ключ `vh`: ТФ, сессии, тикер, `div`, `den`) и от
    календаря индекса того же `den`; ключ кэша на `vh` — `("ned", den)`, поэтому ряд не делят варианты с разными `den` и дивидендами."""
    def schet():
        df, cr, kp = nedelya.postroit(vh, ist.indeks("1d", p.sessii, den))
        r = Ryad(df, "1w")
        r.craw = cr
        return r, kp
    r, kp = vh.kesh(("ned", den), schet)
    return (r, *nedelya.otobrazhenie(vh.n, kp))


def gotovit(ist, ticker, sid, p, div=False, den="fajl"):
    """Массивы автомата для одной бумаги и одного набора правил p (Pravila) стратегии sid ('S1' | 'S2').
    div=True (K16, `dividendy`): ряды бумаги — скорректированные назад на дивиденды; Nabor.dv — поправка дохода бара отсечки.
    den="osnovnaya" (K17): все дневные ряды (бумага, индекс) — из 10-минуток основной сессии.
    tf_signala="1w" (K24): сигнал по недельным барам, решение — только в день известности недельного бара (`nedelya.py`)."""
    vh = ist.ryad(p.tf_vhoda, p.sessii, ticker, div, den)
    ned = p.tf_signala == "1w"
    if ned:
        sg, idx, zav = _nedelya(ist, vh, p, den)
    else:
        sg = vh if p.tf_signala == p.tf_vhoda else ist.ryad(p.tf_signala, p.sessii, ticker, div, den)
        idx, zav = _otobrazhenie(vh, sg)
    x = None
    if p.vhod.baza == "otnositelno_indeksa":
        x = _x_otnositelno(ist, sg, p, den)
    elif p.vhod.baza != "cena":
        x = novye_bazy.x_baza(ist, sg, ticker, p, den, div)        # K21
    cl, cs, z, valid, per = _usloviya_signala(sg, sid, p, x)
    cl, cs = _fil_dop(sg, p, cl, cs)
    cl, cs = _fil_shirota(ist, sg, p, cl, cs, div, den)
    cl, cs = _fil_sobytie(ist, sg, ticker, p, cl, cs)
    cl, cs = _fil_obem(sg, p, cl, cs)
    st_l, st_s = ik.vzyat(cl, idx, False).astype(bool), ik.vzyat(cs, idx, False).astype(bool)
    sila_j = np.abs(z) - (p.vhod.porog if p.otbor.sila == "vyhod" else 0.0)
    sila = ik.vzyat(np.where(np.isnan(sila_j), 0.0, sila_j), idx, 0.0)
    if ned:         # K24: решение о входе — один раз, в день известности недельного бара; сигнал недели на следующие дни не переносится
        st_l, st_s, sila = st_l & zav, st_s & zav, np.where(zav, sila, 0.0)
    if p.vhod.razvorot:
        st_l = ik.sdvig(st_l, 1, False) & (vh.c > ik.sdvig(vh.c, 1, np.nan))
        st_s = ik.sdvig(st_s, 1, False) & (vh.c < ik.sdvig(vh.c, 1, np.nan))
        sila = ik.sdvig(sila, 1, 0.0)
    ok_l, ok_s = _fil_trend(ist, vh, ticker, p, div, den)
    ok_m = _fil_rynok(ist, vh, p, den)
    lon = st_l & ok_l & ok_m
    sht = st_s & ok_s & ok_m & (p.napravleniya == "obe")
    sig = np.where(lon, 1, np.where(sht, -1, 0)).astype(np.int8)
    tip = p.vyhod.srednyaya.tip
    if tip == "z":
        vyh = ik.vzyat(valid & (np.abs(z) < p.vyhod.srednyaya.z), idx, False).astype(bool)
    elif tip == "peresechenie":
        vyh = ik.sobytie(per, idx, zav)
    else:
        vyh = np.zeros(vh.n, dtype=bool)
    zz = ik.vzyat(z, idx, np.nan).astype(np.float64)
    a = vh.kesh(("atr", p.vyhod.atr_okno), lambda: ik.atr(vh.h, vh.l, vh.c, p.vyhod.atr_okno))
    return Nabor(vh.t, vh.o, vh.h, vh.l, vh.c, a, sig, sila.astype(np.float64), vyh, zz, vh.dv)
