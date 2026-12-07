"""K38, семейство `i06_chas`: база `otnositelno_indeksa` на `tf_signala` 1h и 4h с `trend.tf = 1d`, `rynok.tf = 1d`, `den = osnovnaya` допустима движку, а дневные фильтры на часовом баре берут последнее
ЗАКРЫТОЕ дневное значение (без текущего дня): порча дневного бара текущего дня D не меняет фильтры и сигнал часовых баров дня D, баров дня D + 1 — меняет (контроль значимости)."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import signaly, variant

N, D = 30, 20                                                      # дней; день, дневной бар которого портим


def pravilo(tf, okno_vh, porog, max_bar):
    s = {"tf_signala": tf, "tf_vhoda": tf, "sessii": "osnovnaya", "napravleniya": "dlinnye", "vhod": {"okno": okno_vh, "porog": porog, "razvorot": False, "baza": "otnositelno_indeksa"},
         "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 5, "naklon": False}, "rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 5},
         "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "atr_okno": 14, "pauza": 0, "max_bar": max_bar}, "parametry": {"rezhim": "postoyannye"}}
    return variant.iz_slovarya({"id": "k38_chas", "S1": s, "S2": {**s, "vyhod": {**s["vyhod"], "srednyaya": {"tip": "peresechenie"}}}, "den": "osnovnaya", "dividendy": False})


@pytest.mark.parametrize("tf,okno_vh,porog,max_bar", [("1h", 50, 2.0, 9), ("1h", 100, 2.5, 18), ("4h", 50, 2.0, 6), ("4h", 30, 2.5, 6)])
def test_varianty_i06_chas_dopustimy_dvizhku(tf, okno_vh, porog, max_bar):
    v = pravilo(tf, okno_vh, porog, max_bar)
    assert v.S1.tf_signala == tf and v.S1.trend.tf == "1d" and v.S1.rynok.tf == "1d" and v.S1.vhod.baza == "otnositelno_indeksa" and v.den == "osnovnaya"


def bary_chas(c, zdvig=0.0):
    """1-часовые бары (10:00, 11:00, 12:00) по закрытиям дней c: цены дня чуть колеблются (σ > 0)."""
    rows = []
    for d, x in zip(K.daty(len(c)), c):
        for k, h in enumerate((10, 11, 12)):
            p = x * (1.0 + 0.001 * ((k + int(d.day)) % 3) + zdvig)
            rows.append((d + pd.Timedelta(hours=h), p, p, p, p, 1e6, "osnovnaya"))
    return pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume", "sessiya"])


def istochnik(portit_den=None):
    """Бумага и индекс растут (выше средней: тренд и рынок открыты); 10-минутки — основа дневных баров (`den = osnovnaya`); portit_den — номер дня, 10-минутки которого портятся (цены ×0,1)."""
    c = 100.0 + np.arange(N)
    i = 1000.0 + 10.0 * np.arange(N)
    db = K.df_iz([K.pl(x) for x in c])
    di = K.df_iz([K.pl(x) for x in i])
    if portit_den is not None:
        for df in (db, di):
            m = df["datetime"].dt.date == K.daty(portit_den + 1)[portit_den].date()
            df.loc[m, ["open", "high", "low", "close"]] *= 0.1
    hb, hi = bary_chas(c), bary_chas(i)
    return signaly.Istochnik(lambda tf: {"AFLT": hb if tf == "1h" else db}, lambda tf: hi if tf == "1h" else di, None)


def filtry(ist, p):
    vh = ist.ryad("1h", "osnovnaya", "AFLT", False, "osnovnaya")
    ol, os_ = signaly._fil_trend(ist, vh, "AFLT", p, False, "osnovnaya")
    return vh, ol, os_, signaly._fil_rynok(ist, vh, p, "osnovnaya")


def test_dnevnye_filtry_berut_poslednee_zakrytoe_znachenie():
    p = pravilo("1h", 50, 2.0, 9).S1
    vh, ol0, os0, rn0 = filtry(istochnik(), p)
    vh1, ol1, os1, rn1 = filtry(istochnik(D), p)
    daty = K.daty(N)
    iD = np.flatnonzero(vh.t == np.datetime64(daty[D] + pd.Timedelta(hours=10), "ns").astype(np.int64))[0]
    dnD = slice(iD, iD + 3)                                       # три часовых бара дня D
    dnD1 = slice(iD + 3, iD + 6)                                  # бары следующего дня
    assert ol0[dnD].all() and rn0[dnD].all() and ol0[dnD1].all() and rn0[dnD1].all()          # у растущих рядов фильтры открыты
    assert (ol1[dnD] == ol0[dnD]).all() and (rn1[dnD] == rn0[dnD]).all() and (os1[dnD] == os0[dnD]).all()        # порча дневного бара D: фильтры баров дня D те же
    assert not ol1[dnD1].any() and not rn1[dnD1].any()                                              # со следующего дня дневной бар D известен: фильтры закрыты (контроль значимости)


def test_signal_chasovyh_barov_dnya_D_ne_zavisit_ot_dnevnogo_bara_D():
    p = pravilo("1h", 50, 2.0, 9).S1
    a = signaly.gotovit(istochnik(), "AFLT", "S1", p, False, "osnovnaya")
    b = signaly.gotovit(istochnik(D), "AFLT", "S1", p, False, "osnovnaya")
    gr = np.datetime64(K.daty(N)[D + 1], "ns").astype(np.int64)                                      # начало дня D + 1
    k = np.searchsorted(a.t, gr)
    assert (a.sig[:k] == b.sig[:k]).all() and (a.sila[:k][np.isfinite(a.sila[:k])] == b.sila[:k][np.isfinite(b.sila[:k])]).all()
