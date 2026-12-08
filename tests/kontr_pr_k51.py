"""K51: общее для тестов `test_kontr_pr_k51_*` — синтетика `ves.storony`, `razryv_otkr.cel_posle`, `oborot_rang`, `mediana_maks` (10-минутные бары руками, помощники K28, K48, K49, K50). Сети и настоящих данных нет.

Один тикер: дни `T50.dd_(день D)` (история `K.ISTORIYA`, D = 6, бары 72…83, окно 5, порог 1,5, цель 0,5); бар i дня — начало 09:50 + 10·i минут (бар 6 — 10:50).
17 бумаг (`oborot_rang`, `mediana_maks`): история `T49.HIST20` (24 дня, закрытия 100 / 101, C(D−1) = 101), день D = 24 (бары 288…299), σ20 = `T49.SIGMA20`, окно сигнала 20: бумага с `z` = −s открывается в `T49.otkr(s)`.
`dni17(z, bumagi)` — дни по бумагам; `istochnik(dni, obem)` — источник (obem(тикер, день, бар) → объём, по умолчанию 1e6); `baru17` — (pos, gro, kom, sdel) `razryv_otkr.baru` по бумагам.
"""
import numpy as np

import kontr_pr_k28 as K
import kontr_pr_k48 as T48
import kontr_pr_k49 as T49
import kontr_pr_k50 as T50
from moex_volatility.kontr.pravila import razryv_otkr, shirota, signaly

BUMAGI = shirota.BUMAGI
NB = K.NB
BAR_D = 24 * NB


def blok20(**kw):
    """Поля блока S1: `z`, окно 20, порог 1,5, цель 0,5, `maks_signalov` 17 (не ограничивает); kw — замены."""
    return {**T49.blok(okno=20, maks_signalov=17), **kw}


def dni17(z=None, pervyj=None, bez_d=(), ploskie=()):
    """{тикер: дни} 17 бумаг: история `HIST20` + день D. z — {тикер: z разрыва (знак — сторона: −3 — вниз, длинная)}, остальные — без разрыва (открытие 101);
    pervyj — {тикер: закрытие первого бара дня D} (иначе весь день D на открытии); bez_d — тикеры без дня D; ploskie — тикеры с плоской историей (σ не определена)."""
    out = {}
    for t in BUMAGI:
        s = (z or {}).get(t, 0.0)
        o = T49.otkr(abs(s), -1 if s < 0 else 1)
        hist = [K.pl(100.0)] * 24 if t in ploskie else [K.pl(c) for c in T49.HIST20]
        den = T48.den(o if (pervyj or {}).get(t) is None else pervyj[t], o)
        out[t] = hist + ([] if t in bez_d else [den])
    return out


def istochnik(dni, obem=None):
    """Источник бумаг dni = {тикер: дни}; obem(тикер, номер дня, номер бара) → объём бара (по умолчанию 1e6)."""
    dfs = {}
    for t, dd in dni.items():
        df = K.df_iz(dd)
        if obem is not None:
            df["volume"] = [float(obem(t, i // NB, i % NB)) for i in range(len(df))]
        dfs[t] = df
    idf = K.indeks_df(max(len(dd) for dd in dni.values()))
    return signaly.Istochnik(lambda tf: dfs, lambda tf: idf, None)


def baru17(ist, p, modul=None, bumagi=BUMAGI, es=(0, 1)):
    """(pos, gro, kom, sdel) блока `razryv_otkr` набора правил p по бумагам: sdel — {e: {тикер: [массив сделок (k, 4)]}}."""
    n = max(ist.ryad("10m", "osnovnaya", t, False, "osnovnaya").n for t in bumagi)
    return (modul or razryv_otkr).baru(ist, "S1", p, es, tuple(bumagi), K.COMM, 0, False, "osnovnaya", {t: (0, n) for t in bumagi})


def torg17(x, e=0):
    """{тикер: сторона первой сделки} по исполнению e."""
    return {t: float(a[0][0, 1]) for t, a in x[3][e].items() if len(a[0])}


def sd17(dni, p, obem=None, modul=None, e=0):
    """{тикер: сторона} сделок S1 (набор правил p) по бумагам dni (источник строится заново: кэши рядов не делятся между прогонами)."""
    return torg17(baru17(istochnik(dni, obem), p, modul, tuple(dni)), e)


def pravila(pr_kw=None, **kw):
    """Набор правил S1 (`z`, окно 20, порог 1,5, цель 0,5, `maks_signalov` 17); kw — замены полей блока (S2 — `polosa_doh`; в оба блока), pr_kw — поля набора правил (`ves`)."""
    return T49.pravila(pr_kw=pr_kw, **{**blok20(), **kw})


def mera_ruchnaya(t, obem, okno, do_dnya=24):
    """Среднее оборота бумаги за `okno` дней до дня `do_dnya` (день не входит) — независимая формула: Σ закрытие·объём по барам дня (VTBR до консолидации — / 5000)."""
    cl = list(T49.HIST20)
    dn = [sum(cl[d] * obem(t, d, b) for b in range(NB)) / (5000.0 if t == "VTBR" else 1.0) for d in range(do_dnya)]
    return float(np.mean(dn[do_dnya - okno:do_dnya]))


def top(obem, okno, n, naibolshie=True, bumagi=BUMAGI):
    """Множество тикеров с рангом среди n наибольших (наименьших) по `mera_ruchnaya`; ничья — по тикеру."""
    m = sorted(bumagi, key=lambda t: ((-1 if naibolshie else 1) * mera_ruchnaya(t, obem, okno), t))
    return set(m[:n])
