"""Синтетические данные для тестов K13 (`test_kontr_pr_*`): бары 10 мин / 1 ч / 4 ч / день, индекс, ставка, источник. Только numpy/pandas, без сети."""
import numpy as np
import pandas as pd

from moex_volatility.kontr import stavka as stavka_mod
from moex_volatility.kontr.pravila import dannye_tf, signaly, variant

BUMAGI = variant.BUMAGI


def _ohlcv(rng, n, start_price, sigma):
    """Случайное блуждание с возвратом к средней: массивы open/high/low/close/volume длины n."""
    c = np.empty(n)
    c[0] = start_price
    mu = np.log(start_price)
    x = mu
    for i in range(1, n):
        x += -0.05 * (x - mu) + sigma * rng.standard_normal()
        c[i] = np.exp(x)
    o = np.r_[c[0], c[:-1]] * np.exp(0.2 * sigma * rng.standard_normal(n))
    h = np.maximum(o, c) * np.exp(np.abs(0.5 * sigma * rng.standard_normal(n)))
    l = np.minimum(o, c) * np.exp(-np.abs(0.5 * sigma * rng.standard_normal(n)))
    v = np.exp(10 + 0.3 * rng.standard_normal(n)) * 1000
    return o, h, l, c, v


def bary_1d(n=900, seed=0, start="2014-06-02", bumagi=BUMAGI, sigma=0.015):
    daty = pd.bdate_range(start, periods=n)
    out = {}
    for i, t in enumerate(bumagi):
        o, h, l, c, v = _ohlcv(np.random.default_rng(seed * 1000 + i), n, 100.0 + i, sigma)
        out[t] = pd.DataFrame({"datetime": daty, "open": o, "high": h, "low": l, "close": c, "volume": v, "sessiya": "den"})
    return out


def indeks_1d(n=900, seed=77, start="2014-06-02", sigma=0.01):
    daty = pd.bdate_range(start, periods=n)
    o, h, l, c, v = _ohlcv(np.random.default_rng(seed), n, 1500.0, sigma)
    return pd.DataFrame({"datetime": daty, "open": o, "high": h, "low": l, "close": c, "volume": 0.0, "sessiya": "den"})


def bary_10m(dney=60, seed=0, start="2019-03-04", bumagi=BUMAGI, sigma=0.002, utro_vecher=True):
    """10-минутные бары: утро 06:50–09:40, основная 09:50–18:50, вечер 19:00–23:40; без выходных."""
    dni = pd.bdate_range(start, periods=dney)
    vremena = []
    for d in dni:
        minuty = list(range(6 * 60 + 50, 9 * 60 + 50, 10)) * utro_vecher + list(range(9 * 60 + 50, 19 * 60, 10)) \
            + list(range(19 * 60, 24 * 60, 10)) * utro_vecher
        vremena += [d + pd.Timedelta(minutes=m) for m in minuty]
    vremena = pd.DatetimeIndex(vremena)
    out = {}
    for i, t in enumerate(bumagi):
        o, h, l, c, v = _ohlcv(np.random.default_rng(seed * 1000 + i), len(vremena), 100.0 + i, sigma)
        df = pd.DataFrame({"datetime": vremena, "open": o, "high": h, "low": l, "close": c, "volume": v})
        out[t] = df
    return out


def vse_tf(b10):
    """{tf: {тикер: DataFrame}} из 10-минуток теми же функциями, что у сборки K12; день — по дате основной сессии."""
    res = {"10m": {}, "1h": {}, "4h": {}, "1d": {}}
    for t, df in b10.items():
        res["10m"][t] = dannye_tf.agregirovat(df, "10m")
        res["1h"][t] = dannye_tf.agregirovat(df, "1h")
        res["4h"][t] = dannye_tf.agregirovat(df, "4h")
        d = df.assign(den=df["datetime"].dt.normalize()).groupby("den")
        dn = d.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum"))
        dn = dn.reset_index().rename(columns={"den": "datetime"})
        dn["sessiya"] = "den"
        res["1d"][t] = dn
    return res


def istochnik_iz(tfd, indeksy):
    """Istochnik из {tf: {тикер: df}} и {tf: df индекса}."""
    return signaly.Istochnik(lambda tf: tfd[tf], lambda tf: indeksy[tf])


def istochnik_1d(n=900, seed=0, bumagi=BUMAGI):
    b = bary_1d(n, seed, bumagi=bumagi)
    return signaly.Istochnik(lambda tf: b, lambda tf: indeks_1d(n))


def stavka_const(daty, godovaya=0.10):
    d = pd.DatetimeIndex(daty)
    return godovaya / 365.0 * stavka_mod.kalendarnye_dni(d), np.full(len(d), godovaya)


def indeks_iz_10m(b10):
    """Индекс как среднее нормированных цен бумаг (для тестов фильтра рынка), 10m + агрегаты."""
    t0 = next(iter(b10))
    base = b10[t0][["datetime"]].copy()
    cl = np.mean([b10[t]["close"].values / b10[t]["close"].values[0] for t in b10], axis=0) * 1000
    df = base.assign(open=cl, high=cl * 1.001, low=cl * 0.999, close=cl, volume=0.0)
    return {"10m": dannye_tf.agregirovat(df, "10m"), "1h": dannye_tf.agregirovat(df, "1h"), "4h": dannye_tf.agregirovat(df, "4h"),
            "1d": df.assign(den=df["datetime"].dt.normalize()).groupby("den").agg(
                open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum")
            ).reset_index().rename(columns={"den": "datetime"}).assign(sessiya="den")}
