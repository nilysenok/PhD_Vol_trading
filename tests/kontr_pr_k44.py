"""K44: общее для тестов `test_kontr_pr_k44_*` — синтетика `razryv_otkr.obem_otkr`, `vchera`, `vchera_sigma` (10-минутные бары руками, помощник K28/K42). Сети и настоящих данных нет.

Объём: история `ISTORIYA` (6 дней, закрытия 100, 101, 100, 101, 100, 101), день D = 6 — `DL` (длинная, открытие 95, U = 98) либо `KR` (короткая, открытие 107, U = 104); 12 баров в дне, индекс первого бара дня D — 72.
Объём первого бара дней 0…5 — `VIST` = (1, 10, 20, 30, 40, 50), объём первого бара дня D — vD; остальные бары — 1e6. `okno` = 5: M(D) — медиана дней 1…5 = 30 (день 0 и день D в окно не входят).
Вчера: r(D−1) = 101 / 100 − 1 = +1 %; DL — разрыв вниз (знаки разные), KR — вверх (знаки одинаковые).
"""
import statistics

import numpy as np

import kontr_pr_k28 as K
import kontr_pr_k42 as T
from moex_volatility.kontr.pravila import razryv_otkr, signaly, variant, vnutridnevnye as vn

DL, KR = T.DL, T.KR
VIST = (1.0, 10.0, 20.0, 30.0, 40.0, 50.0)
D0 = 72


def blok(obem=None, vchera=None, sigma=None, **kw):
    """Блок `razryv_otkr` S1 (`z`, окно 5, порог 1,5, цель 0,5) с полями K44."""
    return {**K.ro("z", 5, 1.5, 0.5), "obem_otkr": obem, "vchera": vchera, "vchera_sigma": sigma, **kw}


def pravila(**kw):
    """Набор правил S1 с блоком `blok(**kw)`."""
    return K.pravila("razryv_otkr", blok(**kw), "S1")


def df_ob(dni, vol_per=None, vol_all=1e6):
    """DataFrame дней: объём каждого бара `vol_all`, первого бара дня k — vol_per[k] (если задан)."""
    df = K.df_iz(dni)
    v = np.full(len(df), float(vol_all))
    for k, x in enumerate(vol_per or ()):
        v[12 * k] = x
    df["volume"] = v
    return df


def ist_iz(df, df2=None):
    d = {"AFLT": df} if df2 is None else {"AFLT": df, "ALRS": df2}
    return signaly.Istochnik(lambda tf: d, lambda tf: K.indeks_df(len(df) // 12), None)


def ist_ob(den, vD, vist=VIST):
    """Источник: история `ISTORIYA`, день D — `den`, объём первого бара дня k — vist[k], дня D — vD."""
    return ist_iz(df_ob(T.dni(den), tuple(vist) + (vD,)))


def sdelki(ist, p, e=0, chislo=None, tiker="AFLT"):
    """Сделки `razryv_otkr.sdelki` по бумаге: [(бар входа, цена входа, бар выхода, цена выхода, сторона)]; фильтры дня не мешают."""
    vh = ist.ryad("10m", "osnovnaya", tiker, False, "osnovnaya")
    return razryv_otkr.sdelki(vh, vn.Dni(vh), (np.ones(vh.n, dtype=bool),) * 2, p, e, 0, None, chislo)


def sdelki_ob(den, vD, e=0, vist=VIST, **kw):
    return sdelki(ist_ob(den, vD, vist), pravila(**kw), e)


def dni_zakr(zakr, den):
    """Плоские дни по закрытиям zakr и день D — den."""
    return [K.pl(c) for c in zakr] + [den]


def maska_vchera(dni, vchera=None, sigma=None, modul=None):
    """Допуск `vchera.maska` по дням (массив bool по дням ряда)."""
    from moex_volatility.kontr.pravila import vchera as vc
    vh = K.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    r = razryv_otkr.RazryvOtkr(vchera=vchera, vchera_sigma=None if sigma is None else vc.VcheraSigma(**sigma))
    return (modul or vc).maska(vh, vn.Dni(vh), r)


def zakr_22(x):
    """22 закрытия дней 0…21: чередуются 100 и 101 (дни 0…20), закрытие дня 21 (вчера для D = 22) — x."""
    return [100.0 if i % 2 == 0 else 101.0 for i in range(21)] + [x]


def ruchnoj_sigma(zakr, k):
    """Независимая формула: σ (ddof = 1) простых доходностей r(d) = C(d) / C(d−1) − 1, d = k−21 … k−2 (20 значений)."""
    return statistics.stdev([zakr[d] / zakr[d - 1] - 1.0 for d in range(k - 21, k - 1)])
