"""K13: сигналы S1/S2 на любом таймфрейме. Источник баров `Istochnik`, подготовка массивов для автомата `gotovit`.

Все условия считаются на закрытии бара; старший ТФ виден барам входа только после своего закрытия (`indikatory.izvestnyj`).
Результат `Nabor` — массивы по барам входа: sig (+1/−1/0: вход на закрытии бара), sila (сила сигнала для отбора N),
vyh (выход «к средней» по закрытому бару), zz (z-оценка известного старшего бара), atr (ATR для стопов).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import indikatory as ik


class Ryad:
    """Бары одного инструмента на одном ТФ как массивы + кэш производных величин."""

    def __init__(self, df, tf=None):
        self.tf = tf
        d = df.sort_values("datetime").reset_index(drop=True)
        self.t = ik.starty(d)
        self.o, self.h, self.l, self.c, self.v = (d[k].values.astype(np.float64) for k in ("open", "high", "low", "close", "volume"))
        self.n = len(d)
        self._k = {}

    def kesh(self, key, fn):
        if key not in self._k:
            self._k[key] = fn()
        return self._k[key]

    def sma(self, x, w):
        return self.kesh(("sma", x, w), lambda: ik.sma(self.c if x == "c" else self.v if x == "v" else self.c * self.v, w))

    def std(self, w):
        return self.kesh(("std", w), lambda: ik.std(self.c, w))


class Istochnik:
    """Бары по ТФ: zagruzit_bary(tf) → {ticker: DataFrame}, zagruzit_indeks(tf) → DataFrame. Фильтр сессий и кэш."""

    def __init__(self, zagruzit_bary, zagruzit_indeks):
        self._zb, self._zi = zagruzit_bary, zagruzit_indeks
        self._bary, self._ryady, self._indeksy = {}, {}, {}

    @staticmethod
    def _filtr(df, tf, sessii):
        if tf != "1d" and sessii == "osnovnaya" and "sessiya" in df.columns:
            df = df[df["sessiya"] == "osnovnaya"]
        return df

    def ryad(self, tf, sessii, ticker):
        k = (tf, sessii, ticker)
        if k not in self._ryady:
            if tf not in self._bary:
                self._bary[tf] = self._zb(tf)
            self._ryady[k] = Ryad(self._filtr(self._bary[tf][ticker], tf, sessii), tf)
        return self._ryady[k]

    def indeks(self, tf, sessii):
        k = (tf, sessii)
        if k not in self._indeksy:
            if ("df", tf) not in self._indeksy:
                self._indeksy[("df", tf)] = self._zi(tf)
            self._indeksy[k] = Ryad(self._filtr(self._indeksy[("df", tf)], tf, sessii), tf)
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


def _otobrazhenie(vh, drugoj):
    """(idx, zav) для старшего ряда; для того же ряда — тождество. Дневной ряд при входе младше дня — с первого бара следующего дня (K14, T2)."""
    if drugoj is vh:
        return np.arange(vh.n, dtype=np.int64), np.ones(vh.n, dtype=bool)
    if drugoj.tf == "1d" and vh.tf != "1d":
        return ik.izvestnyj_den(vh.t, drugoj.t)
    return ik.izvestnyj(vh.t, drugoj.t)


def _usloviya_signala(sg, sid, p):
    """На старшем ряду: (длинный вход, короткий вход, z, σ-порог-сила, выход-z, выход-пересечение)."""
    w, por = p.vhod.okno, p.vhod.porog
    m, s = sg.sma("c", w), sg.std(w)
    z = (sg.c - m) / s
    valid = ~np.isnan(m)
    if sid == "S1":
        cl, cs = valid & (z < -por), valid & (z > por)
    else:
        cl, cs = valid & (sg.c <= m - por * s), valid & (sg.c >= m + por * s)
    pc, pm = np.r_[sg.c[0], sg.c[:-1]], np.r_[m[0], m[:-1]]
    per = np.zeros(sg.n, dtype=bool)
    per[1:] = (((pc[1:] < pm[1:]) & (sg.c[1:] >= m[1:])) | ((pc[1:] > pm[1:]) & (sg.c[1:] <= m[1:])))
    return cl, cs, z, valid, per


def _fil_dop(sg, p, cl, cs):
    d = p.dop
    if d.rezhim_vol_max is not None:
        a14 = ik.atr(sg.h, sg.l, sg.c, 14)
        a50 = ik.sma(a14, 50)
        vr = a14 / np.where(np.isnan(a50) | (a50 < 1e-12), 1e-12, a50)
        f = ~np.isnan(vr) & (vr < d.rezhim_vol_max)
        cl, cs = cl & f, cs & f
    if d.serija is not None:
        n, k = d.serija.n, d.serija.k
        red = pd.Series((sg.c < sg.o).astype(float)).rolling(n).sum().values
        grn = pd.Series((sg.c > sg.o).astype(float)).rolling(n).sum().values
        cl, cs = cl & ~np.isnan(red) & (red >= k), cs & ~np.isnan(grn) & (grn >= k)
    return cl, cs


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


def _fil_trend(ist, vh, ticker, p):
    """(okL, okS) на барах входа по фильтру долгого тренда."""
    t = p.trend
    ok = np.ones(vh.n, dtype=bool)
    if t.rezhim == "net":
        return ok, ok
    tr = vh if t.tf == p.tf_vhoda else ist.ryad(t.tf, p.sessii, ticker)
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


def _fil_rynok(ist, vh, p):
    r = p.rynok
    if r.rezhim == "net":
        return np.ones(vh.n, dtype=bool)
    ind = ist.indeks(r.tf, p.sessii)
    idx, _ = _otobrazhenie(vh, ind)
    m = ind.sma("c", r.okno)
    usl = (ind.c > m) if r.rezhim == "vyshe" else (ind.c < m)
    return ik.vzyat(usl & ~np.isnan(m), idx, False).astype(bool)


def gotovit(ist, ticker, sid, p):
    """Массивы автомата для одной бумаги и одного набора правил p (Pravila) стратегии sid ('S1' | 'S2')."""
    vh = ist.ryad(p.tf_vhoda, p.sessii, ticker)
    sg = vh if p.tf_signala == p.tf_vhoda else ist.ryad(p.tf_signala, p.sessii, ticker)
    idx, zav = _otobrazhenie(vh, sg)
    cl, cs, z, valid, per = _usloviya_signala(sg, sid, p)
    cl, cs = _fil_dop(sg, p, cl, cs)
    cl, cs = _fil_obem(sg, p, cl, cs)
    st_l, st_s = ik.vzyat(cl, idx, False).astype(bool), ik.vzyat(cs, idx, False).astype(bool)
    sila_j = np.abs(z) - (p.vhod.porog if p.otbor.sila == "vyhod" else 0.0)
    sila = ik.vzyat(np.where(np.isnan(sila_j), 0.0, sila_j), idx, 0.0)
    if p.vhod.razvorot:
        st_l = ik.sdvig(st_l, 1, False) & (vh.c > ik.sdvig(vh.c, 1, np.nan))
        st_s = ik.sdvig(st_s, 1, False) & (vh.c < ik.sdvig(vh.c, 1, np.nan))
        sila = ik.sdvig(sila, 1, 0.0)
    ok_l, ok_s = _fil_trend(ist, vh, ticker, p)
    ok_m = _fil_rynok(ist, vh, p)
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
    return Nabor(vh.t, vh.o, vh.h, vh.l, vh.c, a, sig, sila.astype(np.float64), vyh, zz)
