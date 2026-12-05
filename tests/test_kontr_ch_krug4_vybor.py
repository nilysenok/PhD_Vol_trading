"""K10: известный ответ на синтетике для каждого нового критерия круга 4 (размер набора N, 1 % сетки, общие по среднему Шарпу, допуск по экспозиции > 5 %)
и мутанты на главный критерий: N+1, N=50 вместо заданного, обратный порядок ничьих, округление 1 % вниз/вверх, ранги вместо среднего Шарпа, одна бумага вместо
17, допуск «≥ 5 %», допуск снят. Тест в сеть не ходит, куб не нужен: Шарп окна и экспозиция окна подменяются заданными векторами.
"""
from unittest import mock

import numpy as np
import pytest

from moex_volatility.kontr.chestnyj import krug2_vybor as kv2, krug4_varianty as kv, krug4_vybor as v4, krug_okno as ko

SH = np.array([0.5, 0.9, 0.9, 0.1, -0.2, 0.7, 0.9, 0.0, 0.3, 0.7, 0.2, 0.9])          # лучшие: 1, 2, 6, 11 (0,9), 5, 9 (0,7), 0 (0,5)
OBSH = {"A": [0.9, 0.1, 0.5, 0.0, 0.2, 0.3], "B": [0.1, 0.8, 0.5, 0.0, 0.2, 0.3], "C": [0.2, 0.2, 0.2, 0.0, 0.9, 0.3]}
SH10 = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, -0.3, 0.2])
EX10 = np.array([1.0, 2.0, 6.0, 5.0, 7.0, 9.0, 8.0, 10.0])                              # индекс 3 — ровно 5 %: НЕ допущен (строго больше)
KLYUCH = (("rash",), "top_n", "n5", 0, False)


def _sharpe(vec):
    return lambda kub, sid, t, god, okno, e, ic: np.asarray(vec, float)


def _sharpe_po_bumagam(kub, sid, t, god, okno, e, ic):
    return np.asarray(OBSH[t], float)


def top5():
    with mock.patch.object(ko, "sharpe_vektor", _sharpe(SH)):
        return v4.vybor(None, KLYUCH, "S1", "A", 2022, 0)


def obshchie(n="n3"):
    with mock.patch.object(ko, "sharpe_vektor", _sharpe_po_bumagam):
        return v4.vybor(None, (("rash",), "obshchie_n", n, 0, False), "S1", "A", 2022, 0, list(OBSH))


def eksp(n):
    with mock.patch.object(ko, "sharpe_vektor", _sharpe(SH10)), mock.patch.object(kv2, "ekspoziciya_okna", lambda *a, **k: EX10):
        return v4.vybor(None, (("rash",), "eksp_n", n, 0, False), "S1", "A", 2022, 0)


def razmery_verny():
    return (v4.razmer("dolya1", 69984), v4.razmer("dolya1", 23328), v4.razmer("n20", 100), v4.razmer("n500", 10)) == (700, 233, 20, 500)


def test_top_n_izvestnyj_otvet_nichi_po_menshemu_indeksu():
    r = top5()
    assert r["ks"].tolist() == [1, 2, 6, 11, 5] and np.allclose(r["ocenki"], SH[[1, 2, 6, 11, 5]]) and r["rezerv"] is None
    assert r["top10"] == [(1, 0.9), (2, 0.9), (6, 0.9), (11, 0.9), (5, 0.7)]


def test_razmer_n_i_odin_procent_setki_700_i_233():
    assert razmery_verny()
    assert v4.razmer("n20", 69984) == 20 and v4.razmer("n500", 23328) == 500
    with mock.patch.object(ko, "sharpe_vektor", _sharpe(np.linspace(1, -1, 69984))):
        assert len(v4.vybor(None, (("rash",), "top_n", "dolya1", 0, False), "S1", "A", 2022, 0)["ks"]) == 700
    with mock.patch.object(ko, "sharpe_vektor", _sharpe(np.linspace(1, -1, 23328))):
        assert len(v4.vybor(None, (("rash",), "top_n", "dolya1", 0, False), "S2", "A", 2022, 0)["ks"]) == 233
    with pytest.raises(ValueError):
        v4.razmer("n", 10)


def test_mutanty_razmera_pojmany():
    orig = v4.razmer
    plyus_odin = lambda k, K: orig(k, K) + 1
    vsegda_50 = lambda k, K: 50
    vniz = lambda k, K: int(K * 0.01) if k == "dolya1" else orig(k, K)
    vverh = lambda k, K: int(np.ceil(K * 0.01)) if k == "dolya1" else orig(k, K)
    for nazv, mutant in (("N+1", plyus_odin), ("N=50", vsegda_50), ("1 % вниз", vniz), ("1 % вверх", vverh)):
        with mock.patch.object(v4, "razmer", mutant):
            assert not razmery_verny(), nazv
    for mutant in (plyus_odin, vsegda_50):                                                  # и на уровне набора: N+1 и N=50 дают другой набор
        with mock.patch.object(v4, "razmer", mutant):
            assert top5()["ks"].tolist() != [1, 2, 6, 11, 5]


def test_mutant_nichej_v_obratnom_poryadke_pojman():
    obratno = lambda score, n: (len(score) - 1 - np.argsort(-score[::-1], kind="stable"))[:n]
    with mock.patch.object(v4, "luchshie", obratno):
        assert top5()["ks"].tolist() == [11, 6, 2, 1, 9]                                    # ничьи — больший индекс: набор другой, тест на меньший индекс падает


def test_obshchie_n_srednij_sharpe_odin_nabor_na_vse_bumagi():
    r = obshchie()
    assert r["ks"].tolist() == [4, 0, 2] and np.allclose(r["ocenki"], [0.433333333, 0.4, 0.4])
    with mock.patch.object(ko, "sharpe_vektor", _sharpe_po_bumagam):
        klyuch = (("rash",), "obshchie_n", "n3", 0, False)
        assert all(v4.vybor(None, klyuch, "S1", t, 2022, 0, list(OBSH))["ks"].tolist() == [4, 0, 2] for t in OBSH)
    assert v4.luchshie(np.array(OBSH["A"]), 3).tolist() == [0, 2, 5]                    # у одной бумаги набор другой — общий набор не равен её собственному


def test_mutanty_obshchih_pojmany_rangi_odna_bumaga():
    def rangi(kub, sid, bumagi, god, okno, e, ic):
        sh = np.stack([_sharpe_po_bumagam(kub, sid, t, god, okno, e, ic) for t in bumagi])
        rang = np.argsort(np.argsort(-sh, axis=1, kind="stable"), axis=1) + 1
        return -rang.sum(axis=0).astype(float)                                           # V13: средний ранг вместо среднего Шарпа
    odna = lambda kub, sid, bumagi, god, okno, e, ic: _sharpe_po_bumagam(kub, sid, bumagi[0], god, okno, e, ic)
    for nazv, mutant in (("ранги", rangi), ("одна бумага", odna)):
        with mock.patch.object(v4, "sredniy_sharpe", mutant):
            assert obshchie()["ks"].tolist() != [4, 0, 2], nazv
    assert obshchie("n6")["ks"].tolist() == [4, 0, 2, 1, 5, 3]


def test_eksp_n_dopusk_strogo_bolshe_5_dobor_i_rezerv():
    r = eksp("n3")
    assert r["ks"].tolist() == [2, 4, 5] and r["rezerv"] is False                          # допущены 2 (6), 4 (7), 5 (9), 6 (8), 7 (10); индекс 3 (ровно 5 %) — нет
    r = eksp("n5")
    assert r["ks"].tolist() == [2, 4, 5, 7, 6] and r["rezerv"] is False                    # Шарп > 0 не требуется: комбинация 6 с Шарпом −0,3 допущена
    r = eksp("n8")
    assert r["ks"].tolist() == [2, 4, 5, 7, 6, 0, 1, 3] and r["rezerv"] is True            # допущенных 5 < 8: добор лучшими по Шарпу из недопущенных (0, 1, 3)
    assert np.allclose(r["ocenki"], SH10[[2, 4, 5, 7, 6, 0, 1, 3]])


def test_mutanty_dopuska_ekspozicii_pojmany():
    for nazv, mutant in (("≥ 5 %", lambda ex: np.asarray(ex) >= 5.0), ("допуск снят", lambda ex: np.ones(len(ex), bool)), ("< 5 %", lambda ex: np.asarray(ex) < 5.0)):
        with mock.patch.object(v4, "dopusk_ekspozicii", mutant):
            assert eksp("n3")["ks"].tolist() != [2, 4, 5], nazv


def test_karta_4_desyat_variantov_Y01_Y10_popytki_130_159():
    assert [v.nomer for v in kv.KARTA_4] == [f"Y{i:02d}" for i in range(1, 11)] and kv.KARTY_4[4] is kv.KARTA_4
    assert [v.kriterij for v in kv.KARTA_4[:5]] == ["n20", "n100", "n200", "n500", "dolya1"]
    assert [v.nomer for v in kv.KARTA_4 if v.imeet_rezerv] == ["Y10"] and all(v.sborka == "usr" and not v.filtr for v in kv.KARTA_4)
    assert kv.KARTA_4[5].okno == ("n", 5) and kv.KARTA_4[6].okno == ("fiks", 2021) and kv.KARTA_4[8].ic == 1 and kv.KARTA_4[7].poisk == "obshchie_n"
    assert len({v.klyuch_vybora for v in kv.KARTA_4}) == 10                                  # десять разных выборов: кэш не смешивает варианты
    assert 10 * 3 == 30 and kv.POPYTOK_PROSHLYH + 30 == kv.POPYTOK_VSEGO == 159
    assert all(v.poisk in v4.POISKI_KRUGA_4 for v in kv.KARTA_4)
