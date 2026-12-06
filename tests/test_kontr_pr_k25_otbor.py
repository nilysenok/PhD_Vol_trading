"""K25, G2: отбор N — n худших, равенство (раньше в `BUMAGI`), допущенных меньше n, `porog`, фильтры `rynok` / `trend` / `obem`, закрытый фильтр рынка — пусто;
мутанты «берутся n лучших вместо худших», «фильтр рынка не применяется», «отбор каждый день» ловятся."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k25 as K
from moex_volatility.kontr.pravila import rang, rang_schet

POR = {t: i for i, t in enumerate(K.TIK)}
VSE = {t: True for t in K.TIK}


def test_n_hudshih_i_ravenstvo_po_poryadku():
    oc = {"AFLT": -1.0, "ALRS": -3.0, "HYDR": -1.0, "IRAO": 2.0, "LKOH": -3.0}
    assert rang.otbor(oc, VSE, 2, None, POR) == ["ALRS", "LKOH"]                 # равенство −3: ALRS раньше LKOH
    assert rang.otbor(oc, VSE, 3, None, POR) == ["ALRS", "LKOH", "AFLT"]         # равенство −1: AFLT раньше HYDR
    assert rang.otbor(oc, VSE, 4, None, POR) == ["ALRS", "LKOH", "AFLT", "HYDR"]


def test_dopushchennyh_menshe_n_berutsya_vse():
    oc = {"AFLT": -1.0, "ALRS": None, "HYDR": 0.5, "IRAO": float("nan"), "LKOH": -3.0}
    dop = {**VSE, "HYDR": False}
    assert rang.otbor(oc, dop, 5, None, POR) == ["LKOH", "AFLT"]                 # нет оценки, nan и не допущен — не берутся
    assert rang.otbor(oc, {t: False for t in K.TIK}, 3, None, POR) == []


def test_porog_strogo_menshe_minus_porog():
    oc = {"AFLT": -1.0, "ALRS": -1.5, "HYDR": -0.5, "IRAO": -2.0, "LKOH": 0.3}
    assert rang.otbor(oc, VSE, 5, 1.0, POR) == ["IRAO", "ALRS"]                  # −1,0 не меньше −1,0: не берётся
    assert rang.otbor(oc, VSE, 1, 1.0, POR) == ["IRAO"]
    assert rang.otbor(oc, VSE, 5, 3.0, POR) == []


def test_porog_v_sostave_po_tablice_M():
    """Известный ответ с порогом 7 (руками): ΣE = 0, σ(E) = √(1e-5 / 4) = 0,0015811, s = 0,005·M / (0,0015811·√5) = 1,4142·M; s < −7 ⇔ M < −4,95."""
    p = K.pravila("S1", rang=K.rang_d("S1", n=2, porog=7.0))
    sost = rang_schet.sostav(K.istochnik(), "S1", p, K.TIK, False, "fajl")
    vyb = {i + 1: sorted(v) for i, (_, _, v) in enumerate(sost)}
    # M·0,001·5/(0,0015811·2,2361) = M·1,4142 : s < −7 ⇔ M < −4,95 ⇒ недели 2 (IRAO −5), 5 (ALRS −6), 6 (AFLT −5), 7 (LKOH −6); остальные пусто
    assert vyb == {1: [], 2: ["IRAO"], 3: [], 4: [], 5: ["ALRS"], 6: ["AFLT"], 7: ["LKOH"]}


def test_zakrytyj_rynok_pusto_i_otkrytyj_net(monkeypatch):
    spad = K.df_iz(np.random.default_rng(5).normal(-0.003, 0.0005, K.N), 1500.0)
    rynok = {"rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 10}}
    p = K.pravila("S1", **rynok)
    sost = rang_schet.sostav(K.istochnik(ind=spad), "S1", p, K.TIK, False, "fajl")
    assert all(v == [] for _, _, v in sost)                                     # индекс ниже средней в день отбора — не берётся ни одна
    rost = K.df_iz(np.random.default_rng(5).normal(0.003, 0.0005, K.N), 1500.0)
    otkryt = rang_schet.sostav(K.istochnik(ind=rost), "S1", p, K.TIK, False, "fajl")
    assert [sorted(v) for _, _, v in otkryt][1:] == [sorted(v) for w, v in sorted(K.VYBOR.items())]
    rs, _ = K.s_mutantom("rynok_ne_primenyaetsya", monkeypatch)
    assert any(v for _, _, v in rs.sostav(K.istochnik(ind=spad), "S1", p, K.TIK, False, "fajl"))   # мутант отбирает при закрытом рынке


def test_filtr_obema_v_den_otbora_ispolzuet_tolko_bary_do_L_W():
    """LKOH — худший в неделе 7, но объём пятницы 34-го бара мал против средней 4 баров: min_obem не допускает его; берётся следующий худший (HYDR)."""
    bary = K.bary_zn()
    bary["LKOH"].loc[34, "volume"] = 1e3
    p = K.pravila("S1", obem={"min_obem": {"okno": 4, "doli": 0.5}})
    sost = rang_schet.sostav(K.istochnik(bary), "S1", p, K.TIK, False, "fajl")
    assert sorted(sost[6][2]) == ["AFLT", "HYDR"] and sorted(sost[5][2]) == ["AFLT", "IRAO"]
    assert sorted(rang_schet.sostav(K.istochnik(), "S1", p, K.TIK, False, "fajl")[6][2]) == ["AFLT", "LKOH"]


def test_filtr_trenda_po_nezavisimoj_formule():
    """trend po_trendu (SMA 3): длинная допущена, если закрытие выше SMA; состав = независимый расчёт с тем же допуском."""
    bary, ind = K.bary_zn(), K.indeks()
    for t in K.TIK:                                                 # шум, чтобы тренд менялся от недели к неделе
        r = np.random.default_rng(len(t) + ord(t[0])).normal(0, 0.01, K.N)
        c = bary[t]["close"].values * np.exp(np.cumsum(r))
        bary[t] = K.df_iz(np.r_[0.0, np.diff(np.log(c))], 100.0)
    p = K.pravila("S1", trend={"rezhim": "po_trendu", "tf": "1d", "okno": 3}, rang=K.rang_d("S1", n=3))
    sost = rang_schet.sostav(K.istochnik(bary, ind), "S1", p, K.TIK, False, "fajl")
    dop = {t: (lambda c: pd.Series(c.values > c.rolling(3).mean().values, index=pd.DatetimeIndex(bary[t]["datetime"])))(bary[t]["close"]) for t in K.TIK}
    ozh = K.sostav_pandas(bary, ind, n=3, dopusk=dop)
    assert {i + 1: sorted(v) for i, (_, _, v) in enumerate(sost)} == {i: sorted(v) for i, v in ozh.items()}
    bez = rang_schet.sostav(K.istochnik(bary, ind), "S1", K.pravila("S1", rang=K.rang_d("S1", n=3)), K.TIK, False, "fajl")
    assert [v for _, _, v in sost] != [v for _, _, v in bez]        # контроль: фильтр что-то отсёк


def test_mutant_luchshie_vmesto_hudshih(monkeypatch):
    rs, _ = K.s_mutantom("luchshie", monkeypatch)
    sost = rs.sostav(K.istochnik(), "S1", K.pravila("S1"), K.TIK, False, "fajl")
    assert [sorted(v) for _, _, v in sost][1:] != [sorted(v) for w, v in sorted(K.VYBOR.items())]
    assert sorted(sost[1][2]) == ["HYDR", "LKOH"]                   # неделя 2: лучшие — HYDR (+2), LKOH (0)


def test_mutant_otbor_kazhdyj_den(monkeypatch):
    rs, _ = K.s_mutantom("otbor_kazhdyj_den", monkeypatch)
    sost = rs.sostav(K.istochnik(), "S1", K.pravila("S1"), K.TIK, False, "fajl")
    assert len(sost) > 7 and len(rang_schet.sostav(K.istochnik(), "S1", K.pravila("S1"), K.TIK, False, "fajl")) == 7
