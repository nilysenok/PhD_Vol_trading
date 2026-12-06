"""K24: общее для тестов `test_kontr_pr_k24_*` — синтетические дневные ряды с заданным календарём, карточка `1w`, независимый недельный расчёт pandas
(не `nedelya.py`), мутанты. Сети и настоящих данных нет."""
import numpy as np
import pandas as pd

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import nedelya, signaly, variant

T = "SBER"
ZAKR = {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 10}
SUTKI = nedelya.SUTKI
IZVESTNOST = nedelya.dni_izvestnosti        # настоящая функция (мутанты подменяют `nedelya.dni_izvestnosti`, а вызывают её же)


def dni(*strok):
    """Дни от эпохи (int64) по строкам дат."""
    return np.array([pd.Timestamp(s).value // SUTKI for s in strok], dtype=np.int64)


def bdays(n, start="2015-01-05"):
    return pd.bdate_range(start, periods=n)


def ryad_df(daty, seed=1, start=100.0, sigma=0.03):
    o, h, l, c, v = S._ohlcv(np.random.default_rng(seed), len(daty), start, sigma)
    return pd.DataFrame({"datetime": pd.DatetimeIndex(daty), "open": o, "high": h, "low": l, "close": c, "volume": v, "sessiya": "den"})


def istochnik(df, ind, sobytiya=None):
    return signaly.Istochnik(lambda tf: {T: df}, lambda tf: ind, sobytiya)


def sintetika(n=400, seed=1, sigma=0.03):
    """(df бумаги, df индекса) на рабочих днях; n кратно 5 — данные кончаются пятницей."""
    d = bdays(n)
    return ryad_df(d, seed, 100.0, sigma), ryad_df(d, 77, 1500.0, 0.01)


def pravila(okno=8, porog=1.0, vyhod=None, **kw):
    """Набор правил S1 с tf_signala = 1w."""
    s = {"tf_signala": "1w", "tf_vhoda": "1d", "vhod": {"okno": okno, "porog": porog}, "vyhod": vyhod or ZAKR, **kw}
    return variant.iz_slovarya({"id": "n", "S1": s, "S2": s}).S1


def nedelnye_pandas(df, kalendar):
    """Независимый расчёт: недельные бары и день известности. Недели — pd.Grouper('W-SUN') (пн–вс); L(W) — последний день недели в `kalendar` (даты индекса);
    известность — первая дата бумаги >= L(W); в бар входят даты недели <= даты известности. Возвращает DataFrame: open, high, low, close, volume, izv (дата)."""
    dd = df.set_index("datetime")
    kal = pd.Series(1, index=pd.DatetimeIndex(kalendar))
    strok = []
    for konec_nedeli, g in dd.groupby(pd.Grouper(freq="W-SUN")):
        if g.empty:
            continue
        k = kal[(kal.index > konec_nedeli - pd.Timedelta(days=7)) & (kal.index <= konec_nedeli)]
        if k.empty:
            continue
        L = k.index.max()
        if L == kal.index.max():                                  # последняя неделя ряда индекса не закрыта (K24)
            continue
        posle = dd.index[dd.index >= L]
        if len(posle) == 0:
            continue
        izv = posle[0]
        g = g[g.index <= izv]
        strok.append(dict(open=g["open"].iloc[0], high=g["high"].max(), low=g["low"].min(), close=g["close"].iloc[-1], volume=g["volume"].sum(), izv=izv))
    return pd.DataFrame(strok)


def z_pandas(close, w):
    """z = (C − SMA)/σ (ddof=1) независимо: pandas rolling."""
    r = pd.Series(close)
    return ((r - r.rolling(w).mean()) / r.rolling(w).std(ddof=1)).values


# ---- мутанты ----------------------------------------------------------------------------------------------------------------------------------------------

def mutant_sled_nedelya(dni_bumagi, dni_indeksa):
    """«в недельный бар входят дни следующей недели»: правая граница сдвинута на число дней следующей недели."""
    sp = IZVESTNOST(dni_bumagi, dni_indeksa)
    return [(a, min(b + 5, len(dni_bumagi)), k, w) for a, b, k, w in sp]


def mutant_sreda(dni_bumagi, dni_indeksa):
    """«сигнал по незакрытой неделе»: бар известен в среду (позиция первого бара бумаги недели с днём недели >= среда), в бар входят дни до среды."""
    pw = nedelya.nedelya_dnya(dni_bumagi)
    wd = (dni_bumagi + nedelya.MONDAY) % 7
    out = []
    for a, b, k, w in IZVESTNOST(dni_bumagi, dni_indeksa):
        sreda = [i for i in range(a, b) if pw[i] == w and wd[i] >= 2]
        if sreda:
            out.append((a, sreda[0] + 1, sreda[0], w))
    return out


def mutant_kalendarnaya_pyatnitsa(dni_bumagi, dni_indeksa):
    """«неделя известна в календарную пятницу, календарь торгов не учитывается»: L(W) = пятница недели (понедельник + 4)."""
    pw = nedelya.nedelya_dnya(dni_bumagi)
    out, n = [], len(dni_bumagi)
    nach = np.flatnonzero(np.r_[True, pw[1:] != pw[:-1]])
    kon = np.r_[nach[1:], n]
    for a, b in zip(nach.tolist(), kon.tolist()):
        w = int(pw[a])
        pyat = w * 7 - nedelya.MONDAY + 4
        k = int(np.searchsorted(dni_bumagi, pyat, side="left"))
        if k < n:
            out.append((a, min(b, k + 1), k, w))
    return out
