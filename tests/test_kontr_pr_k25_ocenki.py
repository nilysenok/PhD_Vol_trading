"""K25, G1: оценки блока `rang` — `z` и `polosa` равны независимой формуле (pandas rolling, недели `W-SUN`), на известном ответе и на случайных рядах 17 бумаг;
мутанты «оценка включает бар после L(W)» и «R за одну неделю при `okno` = 2» ловятся."""
import numpy as np
import pytest

import kontr_pr_k25 as K
import kontr_pr_sint as S
from moex_volatility.kontr.pravila import rang, rang_schet


def sost_slovar(sost):
    return {i + 1: sorted(v) for i, (_, _, v) in enumerate(sost)}


def sluchajnyj(n=420, seed=3):
    return S.bary_1d(n, seed, start="2015-01-05"), S.indeks_1d(n, start="2015-01-05")


def kak_pandas(bary, ind, **kw):
    return {i: sorted(v) for i, v in K.sostav_pandas(bary, ind, **kw).items()}


def test_izvestnyj_otvet_hudshie_po_tablice_M():
    """Руками из таблицы M: худшие два по неделям 2…7; неделя 1 — оценки нет (нет окна σ), неделя 8 не закрыта."""
    ist = K.istochnik()
    sost = rang_schet.sostav(ist, "S1", K.pravila("S1"), K.TIK, False, "fajl")
    assert len(sost) == 7
    assert sost_slovar(sost) == {1: [], **{w: sorted(v) for w, v in K.VYBOR.items()}}


@pytest.mark.parametrize("okno", [1, 2, 4])
@pytest.mark.parametrize("sila_okno", [5, 20, 60])
def test_z_ravno_nezavisimoj_formule(okno, sila_okno):
    bary, ind = sluchajnyj()
    p = K.pravila("S1", rang=K.rang_d("S1", okno=okno, n=3, sila_okno=sila_okno))
    sost = rang_schet.sostav(S.signaly.Istochnik(lambda tf: bary, lambda tf: ind), "S1", p, S.BUMAGI, False, "fajl")
    ozh = kak_pandas(bary, ind, w_okno=okno, n=3, sila_okno=sila_okno)
    assert sost_slovar(sost) == ozh
    assert any(ozh.values())


@pytest.mark.parametrize("sila_okno", [5, 20, 60])
def test_polosa_ravna_nezavisimoj_formule(sila_okno):
    bary, ind = sluchajnyj(seed=4)
    p = K.pravila("S2", rang=K.rang_d("S2", n=4, sila_okno=sila_okno))
    sost = rang_schet.sostav(S.signaly.Istochnik(lambda tf: bary, lambda tf: ind), "S2", p, S.BUMAGI, False, "fajl")
    assert sost_slovar(sost) == kak_pandas(bary, ind, n=4, sila_okno=sila_okno, sila="polosa")


def test_chislennye_znacheniya_ocenok():
    """Значения s, а не только порядок: z и polosa на коротком ряду, формула руками."""
    c = np.array([10.0, 11.0, 10.0, 12.0, 11.0, 9.0, 10.0])
    k, k0 = 6, 1                                    # R = ln(10/11), k = 5 баров, окно σ — 5 доходностей (баров 2…6)
    r = np.diff(np.log(c))[1:]
    ozh = np.log(10 / 11) / (np.std(r, ddof=1) * np.sqrt(5))
    assert rang.ocenka_z(c, k, k0, 5) == pytest.approx(ozh, rel=1e-12)
    w = c[2:]                                       # 5 закрытий баров 2…6
    assert rang.ocenka_polosa(c, k, 5) == pytest.approx((10 - w.mean()) / np.std(w, ddof=1), rel=1e-12)


def test_net_ocenki_bez_okna_i_pri_nulevoj_sigme():
    c = np.array([10.0, 11, 12, 13, 14, 15, 16, 17.0])
    assert rang.ocenka_z(c, 3, 0, 5) is None                         # нет окна σ (k − sila_okno < 0)
    assert rang.ocenka_z(c, 7, -1, 5) is None                        # нет бара L(W − okno)
    assert rang.ocenka_polosa(c, 3, 5) is None                       # меньше sila_okno закрытий
    ploskij = np.full(10, 5.0)
    assert rang.ocenka_polosa(ploskij, 9, 5) is None and rang.ocenka_z(ploskij, 9, 3, 5) is None     # σ = 0


def test_mutant_bar_posle_L_W_lovitsya(monkeypatch):
    """Оценка с баром k + 1 даёт другой состав, чем независимая формула: тест известного ответа его ловит."""
    rs, _ = K.s_mutantom("bar_posle", monkeypatch)
    sost = rs.sostav(K.istochnik(), "S1", K.pravila("S1"), K.TIK, False, "fajl")
    assert sost_slovar(sost) != {1: [], **{w: sorted(v) for w, v in K.VYBOR.items()}}


def test_mutant_okno_odna_nedelya_pri_okno_2_lovitsya(monkeypatch):
    bary, ind = sluchajnyj()
    ist = S.signaly.Istochnik(lambda tf: bary, lambda tf: ind)
    p = K.pravila("S1", rang=K.rang_d("S1", okno=2, n=3, sila_okno=20))
    ozh = kak_pandas(bary, ind, w_okno=2, n=3, sila_okno=20)
    assert sost_slovar(rang_schet.sostav(ist, "S1", p, S.BUMAGI, False, "fajl")) == ozh
    rs, _ = K.s_mutantom("okno_odna_nedelya", monkeypatch)
    assert sost_slovar(rs.sostav(ist, "S1", p, S.BUMAGI, False, "fajl")) != ozh
