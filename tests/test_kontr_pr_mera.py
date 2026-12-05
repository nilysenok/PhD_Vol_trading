"""G4: отставания, мера, планки, «мало сделок» — таблица примеров по PRAVILA_2.md (цели: S1 2,00/4,3/6,0/57,1; S2 1,98/4,4/4,8/58,8)."""
import pytest

from moex_volatility.kontr.pravila import mera

C1 = {"sharpe_izbytochnyj": 2.00, "dohodnost_pct": 4.3, "prosadka_pct": 6.0, "pribylnyh_pct": 57.1, "ekspoziciya_pct": 4.1, "sdelok_v_god": 2.1}
C2 = {"sharpe_izbytochnyj": 1.98, "dohodnost_pct": 4.4, "prosadka_pct": 4.8, "pribylnyh_pct": 58.8, "ekspoziciya_pct": 3.9, "sdelok_v_god": 1.6}


def s(base, **kw):
    return {**base, **kw}


def ots(a, b):
    return mera.ocenka(a, b, 100, 100)


def test_celi_slova_vladeltsa():
    assert mera.CELI["S1"] == {"sharpe_izbytochnyj": 2.00, "dohodnost_pct": 4.3, "prosadka_pct": 6.0, "pribylnyh_pct": 57.1}
    assert mera.CELI["S2"] == {"sharpe_izbytochnyj": 1.98, "dohodnost_pct": 4.4, "prosadka_pct": 4.8, "pribylnyh_pct": 58.8}


def test_na_celi_mera_nol_planka_6():
    o, m, p, malo = ots(C1, C2)
    assert m == 0 and p == 6 and not malo and set(o) == {(sid, k) for sid in ("S1", "S2") for k in mera.KLYUCHI_MERY} and len(o) == 8


def test_prevyshenie_celi_v_meru_ne_vhodit():
    a = s(C1, sharpe_izbytochnyj=5.0, dohodnost_pct=40.0, prosadka_pct=0.5, pribylnyh_pct=90.0, ekspoziciya_pct=99.0, sdelok_v_god=99.0)
    b = s(C2, sharpe_izbytochnyj=4.0, dohodnost_pct=30.0, prosadka_pct=1.0, pribylnyh_pct=80.0)
    o, m, p, _ = ots(a, b)
    assert all(v == 0 for v in o.values()) and m == 0 and p == 6


def test_sharpe_otstavanie_i_planka_1():
    o, m, p, _ = ots(s(C1, sharpe_izbytochnyj=1.0), C2)
    assert o[("S1", "sharpe_izbytochnyj")] == pytest.approx(50.0) and m == pytest.approx(50.0) and p == 1     # Шарп S1 в (0,5; 1,0]


def test_prosadka_glubzhe_celi_otstavanie():
    o, m, _, _ = ots(s(C1, prosadka_pct=7.5), C2)
    assert o[("S1", "prosadka_pct")] == pytest.approx(25.0) and m == pytest.approx(25.0)
    o, m, _, _ = ots(s(C1, prosadka_pct=-7.5), C2)                     # просадка со знаком «минус» — сравниваются модули
    assert o[("S1", "prosadka_pct")] == pytest.approx(25.0)
    o, m, _, _ = ots(s(C1, prosadka_pct=3.0), C2)                      # мельче цели — отставания нет
    assert m == 0


def test_dohodnost_i_pribylnye_otstavanie():
    o, _, _, _ = ots(s(C1, dohodnost_pct=2.15), s(C2, pribylnyh_pct=58.8 * 0.9))
    assert o[("S1", "dohodnost_pct")] == pytest.approx(50.0) and o[("S2", "pribylnyh_pct")] == pytest.approx(10.0)


def test_mera_naibolshee_iz_vosmi():
    a = s(C1, sharpe_izbytochnyj=1.9, dohodnost_pct=4.3 * 0.8, prosadka_pct=6.0 * 1.12, pribylnyh_pct=57.1 * 0.95)
    b = s(C2, sharpe_izbytochnyj=1.98 * 0.97, prosadka_pct=4.8 * 1.3)
    o, m, _, _ = ots(a, b)
    assert m == pytest.approx(30.0) and o[("S2", "prosadka_pct")] == pytest.approx(30.0)
    assert o[("S1", "dohodnost_pct")] == pytest.approx(20.0) and o[("S1", "sharpe_izbytochnyj")] == pytest.approx(5.0)


@pytest.mark.parametrize("sh1,sh2,prosadka2_mnozh,ozhid", [
    (0.5, 5.0, 1.0, 0),            # Шарп ровно 0,5 — не выше: планка 0
    (0.51, 5.0, 1.0, 1),
    (1.0, 5.0, 1.0, 1),            # ровно 1,0 — не выше
    (1.01, 5.0, 1.0, 2),           # Шарп > 1,0, мера большая: планка 2
    (2.0, 1.98, 1.20, 3),          # мера 20 %
    (2.0, 1.98, 1.2001, 2),        # 20,01 % — выше 20
    (2.0, 1.98, 1.10, 4),          # мера 10 %
    (2.0, 1.98, 1.05, 5),          # мера 5 %
    (2.0, 1.98, 1.0501, 4),
    (2.0, 1.98, 1.0, 6),           # мера 0
    (0.4, 5.0, 1.0, 0),
])
def test_planki_na_granicah(sh1, sh2, prosadka2_mnozh, ozhid):
    a = s(C1, sharpe_izbytochnyj=sh1)
    b = s(C2, sharpe_izbytochnyj=sh2, prosadka_pct=4.8 * prosadka2_mnozh)
    assert ots(a, b)[2] == ozhid


def test_planka_sharpe_obeih_stratejij():
    assert ots(s(C1, sharpe_izbytochnyj=3.0), s(C2, sharpe_izbytochnyj=0.4))[2] == 0       # у S2 ниже 0,5 — планки нет, хотя S1 выше цели
    assert ots(s(C1, sharpe_izbytochnyj=3.0), s(C2, sharpe_izbytochnyj=0.9))[2] == 1


def test_malo_sdelok_granica_50():
    assert mera.malo_sdelok(49, 500) and mera.malo_sdelok(500, 49) and not mera.malo_sdelok(50, 50)
    assert mera.ocenka(C1, C2, 49, 100)[3] is True
