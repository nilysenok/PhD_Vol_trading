"""K38, честность: порча будущих баров не меняет сигнал (`otn_10`: бары бумаги и индекса после 10:00 дня D и дни после; `oborot`: объём текущего дня и дней после), порча прошлого — меняет (контроль значимости)."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k38 as T
from moex_volatility.kontr.pravila import signaly


def porcha_posle(nomer):
    """Все бары с номера `nomer` и дальше — цены ×3 (по номеру строки; у бумаги и индекса бары синхронны)."""
    def f(df):
        df = df.copy()
        df.loc[df.index >= nomer, ["open", "high", "low", "close"]] *= 3.0
        return df
    return f


def porcha_stroki(nomer, kolonka, mnozh):
    def f(df):
        df = df.copy()
        df.loc[nomer, kolonka] *= mnozh
        return df
    return f


def sig(**kw):
    dl, kr = T.signal10(T.ist_otn(-0.03, 0.0, **kw)[0])
    return dl[:7].tolist(), kr[:7].tolist()


def test_otn_10_porcha_budushchego_ne_menyaet_signal():
    baza = sig()
    assert baza[0][6] is True                                                                    # сигнал дня D есть
    assert sig(df_b=porcha_posle(T.BAR_D + 2)) == baza                                           # бумага после 10:00 дня D и дальше
    assert sig(df_i=porcha_posle(T.BAR_D + 2)) == baza                                           # индекс после 10:00 дня D и дальше
    assert sig(df_b=porcha_posle(T.BAR_D + 2), df_i=porcha_posle(T.BAR_D + 2)) == baza
    assert sig(df_i=porcha_stroki(T.BAR_D, "open", 5.0)) == baza                                 # открытие первого бара индекса (09:50) в сигнал не входит


@pytest.mark.parametrize("portit", [
    dict(df_i=porcha_stroki(T.BAR_D + 1, "open", np.exp(-0.03))),                                # индекс на баре 10:00: g^инд = −3 % → g^отн = 0
    dict(df_b=porcha_stroki(T.BAR_D + 1, "open", np.exp(0.03))),                                 # бумага на баре 10:00: g = 0
    dict(df_i=porcha_stroki(T.BAR_D - 1, "close", np.exp(0.03))),                                # закрытие вчерашнего дня индекса: g^инд = −3 %
])
def test_otn_10_porcha_proshlogo_i_momenta_reshenij_menyaet(portit):
    assert sig(**portit) != sig() and sig(**portit)[0][6] is False


OB = {t: 1000.0 * (i + 2) for i, t in enumerate(T.BUMAGI)}          # объём растёт по порядку бумаг (цену VTBR не умножаем: его рублёвый оборот — наименьший)


def test_oborot_porcha_tekushchego_dnya_ne_menyaet_dopusk():
    """Объём дня D (текущего) в меру не входит: у части бумаг гигантский, у части нулевой — допуск `verh` и `niz` тот же."""
    ist, k = T.ist17(OB, {})
    baza_v, baza_n = T.torgovye(ist, k, T.ob_(60, 3, "verh")), T.torgovye(ist, k, T.ob_(60, 3, "niz"))
    assert baza_v == ["RTKM", "SBER", "TATN"] and baza_n == ["AFLT", "ALRS", "VTBR"]
    for porcha in ({t: {"den_vol": 1e12} for t in T.BUMAGI[:8]}, {t: {"den_vol": 0.0} for t in T.BUMAGI[8:]}, {t: {"den_vol": 1e12 * (i % 3)} for i, t in enumerate(T.BUMAGI)}):
        ist2, k2 = T.ist17(OB, {}, porcha=lambda t, p=porcha: p.get(t, {}))
        assert T.torgovye(ist2, k2, T.ob_(60, 3, "verh")) == baza_v
        assert T.torgovye(ist2, k2, T.ob_(60, 3, "niz")) == baza_n


def test_oborot_porcha_proshlogo_menyaet_dopusk():
    """Контроль значимости: тот же отбор, но объём истории AFLT (малая бумага) огромный — AFLT входит в `verh`."""
    ist, k = T.ist17(OB, {})
    assert "AFLT" not in T.torgovye(ist, k, T.ob_(60, 3, "verh"))
    ist2, k2 = T.ist17(OB, {}, porcha=lambda t: {"vol_hist": lambda d: 1e12} if t == "AFLT" else {})
    assert "AFLT" in T.torgovye(ist2, k2, T.ob_(60, 3, "verh"))
