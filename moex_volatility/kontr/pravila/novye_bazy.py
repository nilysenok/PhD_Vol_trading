"""K21: новые базы сигнала `vhod.baza` — `ostatok_beta`, `otnositelno_gruppy`, `dohodnost`, `dohodnost_otn` (контракт — `KARTOCHKA_8.md`, «Определения новых
полей»; формулы и толкования — `DVIZHOK.md`, «Дополнение K21»). Каждая функция возвращает ряд x по барам `tf_signala` (его z и полоса считает `signaly`).

Всё причинно: бар t использует бары не позже t. Доходность бара r_t = ln(C_t / C_{t−1}) по соседним барам того же ряда (NaN у первого бара и там, где
нет цены или предыдущего бара). Бар индекса или соседа совмещается с баром бумаги по началу бара; нет бара — NaN (окно с NaN сигнала не даёт).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

PAPKA = Path(__file__).parent / "gruppy"            # `<имя>.csv`, столбцы ticker,gruppa
BAZY = ("ostatok_beta", "otnositelno_gruppy", "dohodnost", "dohodnost_otn")
BEZ_SREDNEJ = ("dohodnost", "dohodnost_otn")        # выход «к средней» для этих баз не определён
_IMYA = re.compile(r"[A-Za-z0-9_]+")
_KESH = {}


def gruppirovka(imya):
    """{тикер: группа} из файла `gruppy/<имя>.csv`; нет файла или неверный формат — ValueError (для загрузки варианта)."""
    if not isinstance(imya, str) or not _IMYA.fullmatch(imya):
        raise ValueError(f"vhod.gruppy: {imya!r} — нужно имя файла из букв, цифр и _")
    put = PAPKA / f"{imya}.csv"
    k = (str(put), put.stat().st_mtime_ns if put.exists() else None)
    if k not in _KESH:
        if not put.exists():
            raise ValueError(f"vhod.gruppy: неизвестная группировка {imya!r} (нет файла {put.name})")
        df = pd.read_csv(put, dtype=str)
        if list(df.columns) != ["ticker", "gruppa"] or df["ticker"].duplicated().any() or df.isna().any().any():
            raise ValueError(f"{put.name}: ожидаются столбцы ticker,gruppa и по одной строке на бумагу")
        _KESH[k] = dict(zip(df["ticker"], df["gruppa"]))
    return _KESH[k]


def sosedi(imya, ticker):
    """Остальные бумаги группы тикера в порядке файла; бумага без группы или единственная в группе — пустой список."""
    g = gruppirovka(imya)
    return [t for t, gr in g.items() if t != ticker and ticker in g and gr == g[ticker]]


def dohodnosti(c):
    """r_t = ln(C_t / C_{t−1}); NaN у первого бара и при нулевой цене."""
    c = np.asarray(c, dtype=np.float64)
    r = np.full(len(c), np.nan)
    if len(c) > 1:
        ok = (c[1:] > 0) & (c[:-1] > 0)
        r[1:][ok] = np.log(c[1:][ok] / c[:-1][ok])
    return r


def na_setke(sg, drugoj, znach):
    """Значения ряда `drugoj` (массив по его барам) на барах `sg` по совпадению начала бара; нет бара — NaN."""
    out = np.full(sg.n, np.nan)
    if drugoj.n == 0:
        return out
    i = np.minimum(np.searchsorted(drugoj.t, sg.t), drugoj.n - 1)
    ok = drugoj.t[i] == sg.t
    out[ok] = np.asarray(znach)[i[ok]]
    return out


def _dohodnost_indeksa(ist, sg, p, den):
    """r^инд на сетке баров бумаги: ln индекса на барах бумаги, разность с предыдущим баром бумаги (нет любого из двух баров индекса — NaN)."""
    ind = ist.indeks(p.tf_signala, p.sessii, den)
    return sg.kesh(("r_indeksa", p.tf_signala, p.sessii), lambda: dohodnosti(na_setke(sg, ind, ind.c)))


def nakopit(e):
    """x_t = Σ e с первого определённого бара; на баре с неопределённым e — NaN (в сумму такой бар не входит)."""
    x = np.cumsum(np.where(np.isnan(e), 0.0, e))
    x[np.isnan(e)] = np.nan
    return x


def beta(r, ri, w):
    """β_t — наклон МНК (со свободным членом) r на ri по w барам, оканчивающимся баром t−1; все w пар должны быть определены, иначе NaN."""
    s, si = pd.Series(r), pd.Series(ri)
    b = (s.rolling(w).cov(si) / si.rolling(w).var()).values
    b = np.where(np.isfinite(b), b, np.nan)
    return np.r_[np.nan, b[:-1]]


def _ostatok(ist, sg, p, den):
    def schet():
        r, ri = dohodnosti(sg.c), _dohodnost_indeksa(ist, sg, p, den)
        return nakopit(r - beta(r, ri, p.vhod.beta_okno) * ri)
    return sg.kesh(("x_beta", p.vhod.beta_okno, p.tf_signala, p.sessii), schet)


def _gruppa(ist, sg, ticker, p, den, div):
    def schet():
        r = dohodnosti(sg.c)
        rs = [na_setke(sg, q, dohodnosti(q.c)) for q in (ist.ryad(p.tf_signala, p.sessii, t, div, den) for t in sosedi(p.vhod.gruppy, ticker))]
        if not rs:
            return np.full(sg.n, np.nan)
        m = np.vstack(rs)
        k = (~np.isnan(m)).sum(axis=0)
        sr = np.where(k > 0, np.nansum(m, axis=0) / np.maximum(k, 1), np.nan)
        return nakopit(r - sr)
    return sg.kesh(("x_gruppy", p.vhod.gruppy, p.tf_signala, p.sessii), schet)


def x_baza(ist, sg, ticker, p, den="fajl", div=False):
    """Ряд x по барам `sg` для одной из `BAZY` (`p.vhod.baza`)."""
    b = p.vhod.baza
    if b == "ostatok_beta":
        return _ostatok(ist, sg, p, den)
    if b == "otnositelno_gruppy":
        return _gruppa(ist, sg, ticker, p, den, div)
    if b == "dohodnost":
        return dohodnosti(sg.c)
    if b == "dohodnost_otn":
        return dohodnosti(sg.c) - _dohodnost_indeksa(ist, sg, p, den)
    raise ValueError(f"vhod.baza: {b!r} не из новых баз {BAZY}")
