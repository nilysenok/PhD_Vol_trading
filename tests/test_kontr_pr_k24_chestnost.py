"""K24, G4: честность `1w` по построению — порча дневных баров бумаги и индекса строго после дня решения D не меняет ни сигнала, ни силы, ни z, ни выхода «к
средней» до D включительно (D — день известности, середина недели, понедельник). Контроль значимости: порча баров до D решения меняет. Мутанты «в бар входят дни
следующей недели» и «неделя известна в календарную пятницу» ловятся тестом честности (первый — порчей будущего, второй — контрольным тестом дня известности)."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k24 as K
from moex_volatility.kontr.pravila import nedelya, signaly

FILTRY = {"rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 10}, "trend": {"rezhim": "bez_trenda", "tf": "1d", "adx_okno": 5, "adx_porog": 40.0},
          "obem": {"min_obem": {"okno": 4, "doli": 0.3}}}
N = 400
SOB = {K.T: [(np.datetime64(d, "D"), 3.0) for d in ("2015-09-18", "2016-02-12", "2016-06-17")]}


def nabor(df, ind, div=False, filtry=True):
    p = K.pravila(okno=6, porog=0.8, **(FILTRY if filtry else {}))
    return signaly.gotovit(K.istochnik(df, ind, SOB), K.T, "S1", p, div)


def isporchen(df, ind, D, seed=0):
    """Копии рядов, в которых все бары с позицией > D заменены случайными (цены, объём) — у бумаги и у индекса."""
    r = np.random.default_rng(seed)
    out = []
    for x in (df, ind):
        x = x.copy()
        m = np.asarray(x.index > D)
        for k in ("open", "high", "low", "close"):
            x.loc[m, k] = x.loc[m, k].values * r.uniform(0.4, 2.5, m.sum())
        x.loc[m, "volume"] = x.loc[m, "volume"].values * r.uniform(0.1, 5, m.sum())
        out.append(x)
    return out


def ravny_do(a, b, D):
    return (np.array_equal(a.sig[:D + 1], b.sig[:D + 1]) and np.allclose(a.zz[:D + 1], b.zz[:D + 1], equal_nan=True)
            and np.allclose(a.sila[:D + 1], b.sila[:D + 1]) and np.array_equal(a.vyh[:D + 1], b.vyh[:D + 1]))


def tochki(df):
    """Дни решения: понедельник, среда, пятница одних и тех же недель, плюс дни известности (пятницы)."""
    wd = df["datetime"].dt.weekday.values
    return [i for i in range(120, 300) if wd[i] in (0, 2, 4) and (i // 5) % 4 == 0]


@pytest.mark.parametrize("div", [False, True])
def test_porcha_budushchego_ne_menyaet_resheniya_do_D(div):
    df, ind = K.sintetika(N, seed=2)
    baza = nabor(df, ind, div)
    D = tochki(df)
    assert len(D) >= 10 and (baza.sig != 0).sum() >= 10 and (baza.vyh).sum() >= 10
    for d in D:
        a, b = isporchen(df, ind, d)
        assert ravny_do(baza, nabor(a, b, div), d), d


def test_kontrol_znachimosti_porcha_proshlogo_menyaet():
    """Контроль: порча баров не после D, а с D−6 меняет решения до D — тест умеет видеть изменение."""
    df, ind = K.sintetika(N, seed=2)
    baza = nabor(df, ind)
    izm = 0
    for d in tochki(df):
        a, b = isporchen(df, ind, d - 6)
        izm += not ravny_do(baza, nabor(a, b), d)
    assert izm >= len(tochki(df)) // 2


def test_mutant_dni_sleduyushchej_nedeli_lovitsya_chestnostyu(monkeypatch):
    monkeypatch.setattr(nedelya, "dni_izvestnosti", K.mutant_sled_nedelya)
    df, ind = K.sintetika(N, seed=2)
    baza = nabor(df, ind)
    narusheno = 0
    for d in tochki(df):
        a, b = isporchen(df, ind, d)
        narusheno += not ravny_do(baza, nabor(a, b), d)
    assert narusheno >= 3


def test_nezakrytaya_nedelya_ne_vlijaet_do_dnya_izvestnosti():
    """В середине недели (среда) решения до среды не знают ни о четверге, ни о пятнице: порча только этих двух дней не меняет z и сигналов до среды включительно."""
    df, ind = K.sintetika(N, seed=2)
    baza = nabor(df, ind, filtry=False)
    wd = df["datetime"].dt.weekday.values
    for sreda in [i for i in range(100, 300) if wd[i] == 2][:15]:
        d, i2 = df.copy(), ind.copy()
        for x in (d, i2):
            for k in ("open", "high", "low", "close"):
                x.loc[sreda + 1:sreda + 2, k] *= 3.0
        assert ravny_do(baza, nabor(d, i2, filtry=False), sreda)
