"""K54b: общее для тестов `test_kontr_pr_k54b_*` — блоки `polosa_chas`, `polosa_den` через общий счёт (`pokazateli_schet.schitat_variant`, круг, ворота). Синтетика, сети и настоящих данных нет.

Известные ответы — сценарии K54 (`kontr_pr_k54`, `test_kontr_pr_k54_chas`, `test_kontr_pr_k54_den`), но через общий счёт: Period без отбора по прошлому, одна бумага AFLT, комиссия `K.COMM`.
`bary55` — случайное блуждание по 55 бар в день (09:50…18:50) для круга и ворот на 17 бумагах."""
import numpy as np
import pandas as pd

import kontr_pr_k28 as K
import kontr_pr_k54 as T
import kontr_pr_sint as S
from moex_volatility.kontr.pravila import pokazateli_schet as ps, variant

PER = ps.Period(pd.Timestamp("2015-01-05"), pd.Timestamp("2015-12-31"), None, 0, pd.Timestamp("2015-01-05"), pd.Timestamp("2015-12-31"))
ES = (0, 1)


def schet(v, ist, per=PER, bumagi=("AFLT",), shkala="252", schitat=None):
    """{e: Rezultat} общего счёта (`schitat` — подменный модуль `pokazateli_schet`, мутант)."""
    return (schitat or ps).schitat_variant(ist, v, per, S.stavka_const, es=ES, bumagi=bumagi, comm=K.COMM, shkala=shkala)


def var_den(**kw):
    return T.variant_("polosa_den", T.blok_den(okno=5, kd=2.0, dnej=5), **kw)


def var_chas(**kw):
    return T.variant_("polosa_chas", T.blok_chas(okno=5, kd=2.0), **kw)


def bary55(seed, start, ndays, shag=0.004):
    """10-минутные бары основной сессии: ndays рабочих дней с start, 55 баров (09:50…18:50), закрытие = открытие следующего бара."""
    dni = pd.bdate_range(start, periods=ndays)
    rng = np.random.default_rng(seed)
    c = 100.0 * np.exp(np.cumsum(rng.normal(0.0, shag, (ndays, 55)).ravel()))
    o = np.r_[100.0, c[:-1]]
    h, l = np.maximum(o, c) * 1.0005, np.minimum(o, c) * 0.9995
    t = (dni.values[:, None] + (590 + 10 * np.arange(55)).astype("timedelta64[m]")).ravel()
    return pd.DataFrame({"datetime": t, "open": o, "high": h, "low": l, "close": c, "volume": 1e6, "sessiya": "osnovnaya"})


def ist55(start, ndays, sob=None):
    """Источник из 17 бумаг (каждая — своё блуждание) и индекса."""
    b = {t: bary55(i, start, ndays) for i, t in enumerate(variant.BUMAGI)}
    ind = bary55(99, start, ndays, 0.002)
    from moex_volatility.kontr.pravila import signaly
    return signaly.Istochnik(lambda tf: b, lambda tf: ind, sob)


def json_varianta(imya, vid, **kw):
    """JSON варианта с блоком `imya` у обеих стратегий (S1 — z, S2 — polosa; пороги 1,0 — сигналов много)."""
    blok = T.blok_chas(okno=5, kd=1.0) if imya == "polosa_chas" else T.blok_den(okno=5, kd=1.0, dnej=3)
    if imya == "polosa_den":
        s1, s2 = {**blok, "sila": "z", "cel": 0.5}, {**blok, "sila": "polosa", "cel": None}
    else:
        s1, s2 = {**blok, "sila": "z"}, {**blok, "sila": "polosa"}
    d = lambda b: K.pravila_d(imya, b, "obe")
    return {"id": vid, "S1": d(s1), "S2": d(s2), "den": "osnovnaya", **kw}
