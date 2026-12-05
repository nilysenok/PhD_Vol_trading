"""K11: виды выбора круга 7 (T01–T09) на известном ответе: независимый расчёт по прежним примитивам окна (`krug_okno`), префикс ранжирования, окна T04/T05, общая t (T06),
ничьи по Шарпу (T09), комиссия 0,05 % (T07), голосование (T08), доля ничьих; мутанты главных критериев пойманы. Определения — KRUG_7_opredeleniya.md.
"""
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from moex_volatility.kontr.chestnyj import dvizhok, krug3_sborka, krug5_kriterii as kr, krug5_vybor as kv5, krug7_karta as k7, krug7_schet as sch7, krug7_tablicy as kt7, krug7_vybor as kv7, krug_chestnost as kc, krug_okno as ko

BUM = list(kc.TICKERY)
V = {v.nomer: v for v in list(k7.KARTA_7) + [k7.YAKOR]}
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


@pytest.fixture(scope="module")
def kub(tmp_path_factory):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        return kc.postroit(tmp_path_factory.mktemp("kub7"))


def t_nezavisimo(pg):
    """t по годовым суммам (K, лет): среднее / std (ddof = 1); std ≤ 1e-12 — «в конец»."""
    sd = pg.std(axis=1, ddof=1)
    return np.where(sd > 1e-12, np.round(pg.mean(axis=1) / np.where(sd > 1e-12, sd, 1.0), 9), -np.inf)


def top_nezavisimo(t, n):
    return list(np.argsort(-t, kind="stable")[:n])


def test_karta_devyat_variantov_T01_T09_i_klyuchi():
    assert [v.nomer for v in k7.KARTA_7] == [f"T{i:02d}" for i in range(1, 10)]
    assert [v.n for v in k7.KARTA_7] == [20, 100, 200, 50, 50, 50, 50, 50, 50]
    assert V["T04"].okno == ("n", 5) and V["T05"].okno == ("fiks", 2021) and V["T07"].ic == 1 and V["T08"].sborka == "golos" and V["T09"].nichya == "sharpe" and V["T06"].obshchie
    assert V["T08"].klyuch == V["ЯКОРЬ"].klyuch and V["T01"].klyuch == V["T02"].klyuch == V["T03"].klyuch == V["ЯКОРЬ"].klyuch
    kl = k7.klyuchi(list(k7.KARTA_7) + [k7.YAKOR])
    assert kl[V["T01"].klyuch] == 200 and len(kl) == 6, "шесть различных ключей ранжирования, у ключа якоря — наибольший размер 200"
    assert k7.POPYTOK_PROSHLYH + 3 * 9 == k7.N_POPYTOK == 234


def test_yakor_ravnyaetsya_Z03_po_klyuchu_i_vybor_raven_kodu_kruga_5(kub):
    """Якорь = Z03: набор и оценки равны `krug5_vybor.vybor(..., "t_godov")`; тот же результат у T08 (набор тот же)."""
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        for e in (0, 2):
            for sid in ("S1", "S2"):
                z = kv5.vybor(kub, sid, "X", 2018, e, "t_godov")
                y = kv7.vybor(kub, sid, "X", 2018, e, k7.YAKOR.klyuch, 50)
                t8 = kv7.vybor(kub, sid, "X", 2018, e, V["T08"].klyuch, 50)
                assert list(z["ks"]) == list(y["ks"]) == list(t8["ks"]) and np.array_equal(z["ocenki"], y["ocenki"])


@pytest.mark.parametrize("e", [0, 1, 2])
def test_T01_T03_nabor_est_prefiks_odnogo_ranzhirovaniya_i_raven_nezavisimomu_raschetu(kub, e):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        pg = ko.summy_po_godam(kub, "S1", "X", 2018, ("rash",), e, 0)
        t = t_nezavisimo(pg)
        polnyj = kv7.vybor(kub, "S1", "X", 2018, e, V["T03"].klyuch, 200)
        for nomer, n in (("T01", 20), ("T02", 100), ("T03", 200)):
            r = kv7.vybor(kub, "S1", "X", 2018, e, V[nomer].klyuch, n)
            assert list(r["ks"]) == top_nezavisimo(t, n) == list(polnyj["ks"][:n]) and len(r["ks"]) == n
            assert list(kv7.srez(polnyj, n)["ks"]) == list(r["ks"]) and np.allclose(kv7.srez(polnyj, n)["ocenki"], r["ocenki"], rtol=0, atol=1e-12)
        assert np.isfinite(t).sum() > 20, "сравнение не пустое: у T01 все 20 оценок определены"


def test_T04_okno_5_let_izvestnyj_otvet_dlya_nastoyashchego_kuba_goda():
    fake = SimpleNamespace(goda=list(range(2015, 2026)))
    assert ko.pravilo_okna(fake, 2022, ("n", 5)) == (2017, 2021, True) and ko.pravilo_okna(fake, 2025, ("n", 5)) == (2020, 2024, True)
    assert ko.pravilo_okna(fake, 2022, ("rash",)) == (2015, 2021, True)


def test_T04_vybor_po_pyati_godam_ravnen_nezavisimomu_raschetu_i_otlichaetsya_ot_rasshiryayushchego(kub):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        for okno, gody in ((("n", 3), 3), (("n", 5), 5)):
            kl = V["T04"].klyuch._replace(okno=okno)
            pg = ko.summy_po_godam(kub, "S2", "Y", 2018, okno, 0, 0)
            assert pg.shape[1] == gody
            assert list(kv7.vybor(kub, "S2", "Y", 2018, 0, kl, 50)["ks"]) == top_nezavisimo(t_nezavisimo(pg), 50)
        a = kv7.vybor(kub, "S2", "Y", 2018, 0, V["T04"].klyuch._replace(okno=("n", 3)), 50)
        b = kv7.vybor(kub, "S2", "Y", 2018, 0, V["ЯКОРЬ"].klyuch, 50)
        assert list(a["ks"]) != list(b["ks"]), "окно 3 года даёт другой набор, чем расширяющееся"


def test_T05_okno_fiks_2021_i_vybor_derzhitsya_na_vse_gody():
    fake = SimpleNamespace(goda=list(range(2015, 2026)))
    assert ko.pravilo_okna(fake, 2022, ("fiks", 2021)) == ko.pravilo_okna(fake, 2025, ("fiks", 2021)) == (2015, 2021, True)
    kl = V["T05"].klyuch
    assert sch7.gody_vybora(kl) == (2022,) and sch7.gody_vybora(V["T04"].klyuch) == sch7.GODY
    res = sch7._po_godam(kl, lambda g: {"g": g})
    assert set(res) == set(sch7.GODY) and all(r == {"g": 2022} for r in res.values()), "выбор считается в год 2022 и держится на все годы"


def test_T06_obshchaya_t_po_massivu_bumaga_x_god_izvestnyj_otvet_i_mutanty(kub):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        pg = [ko.summy_po_godam(kub, "S1", t, 2018, ("rash",), 0, 0) for t in BUM]
        massiv = np.concatenate(pg, axis=1)
        assert massiv.shape[1] == 3 * 5
        ozhid = t_nezavisimo(massiv)
        got = kv7.ocenka_obshchaya(kub, "S1", BUM, 2018, 0, V["T06"].klyuch)
        assert np.allclose(got, ozhid, rtol=0, atol=1e-8) and np.isfinite(ozhid).sum() > 50
        r = kv7.vybor(kub, "S1", None, 2018, 0, V["T06"].klyuch, 50, BUM)
        assert list(r["ks"]) == top_nezavisimo(ozhid, 50)
        sredn_t = np.round(np.mean([t_nezavisimo(p) for p in pg], axis=0), 9)
        ddof0 = np.where(massiv.std(axis=1) > 1e-12, np.round(massiv.mean(axis=1) / np.where(massiv.std(axis=1) > 1e-12, massiv.std(axis=1), 1), 9), -np.inf)
        odna_bumaga = t_nezavisimo(pg[0])
        for mut in (sredn_t, odna_bumaga):
            assert top_nezavisimo(mut, 50) != top_nezavisimo(ozhid, 50), "мутант общей t (среднее t по бумагам / одна бумага) не должен давать тот же набор"
        konechnye = np.isfinite(ozhid)
        assert not np.allclose(ddof0[konechnye], ozhid[konechnye], rtol=0, atol=1e-6), "ddof = 0 — другие значения t (ранжирование то же: общий множитель), значения ловятся"
        assert list(kv7.vybor(kub, "S1", None, 2018, 0, V["T06"].klyuch, 50, BUM)["ks"]) == list(kv7.vybor(kub, "S1", None, 2018, 0, V["T06"].klyuch, 50, BUM[::-1])["ks"]), "порядок бумаг не важен"


def test_T06_massiv_izvestnyj_otvet_na_ruchnyh_chislah():
    """Две бумаги × три года, одна комбинация: t считается по 6 ячейкам, не как среднее двух t."""
    a, b = np.array([[1.0, 2.0, 3.0]]), np.array([[10.0, 10.0, 10.0]])
    pooled = kr.t_godov(np.concatenate([a, b], axis=1))
    cells = np.array([1.0, 2.0, 3.0, 10.0, 10.0, 10.0])
    assert np.isclose(pooled[0], cells.mean() / cells.std(ddof=1), atol=1e-8)
    assert kr.t_godov(b)[0] == -np.inf and np.isclose(kr.t_godov(a)[0], 2.0, atol=1e-8)
    assert not np.isclose(pooled[0], (kr.t_godov(a)[0] + kr.t_godov(b)[0]) / 2) and np.isfinite(pooled[0])


def test_T07_komissiya_005_beret_yacheyki_ic1_i_otlichaetsya_ot_ic0(kub):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        for e in (0, 2):
            pg1 = ko.summy_po_godam(kub, "S1", "X", 2018, ("rash",), e, 1)
            pg0 = ko.summy_po_godam(kub, "S1", "X", 2018, ("rash",), e, 0)
            assert np.allclose(kv5.godovye(kub, "S1", "X", 2018, ("rash",), e, 1)[2], pg1, atol=1e-12)
            r7 = kv7.vybor(kub, "S1", "X", 2018, e, V["T07"].klyuch, 50)
            assert list(r7["ks"]) == top_nezavisimo(t_nezavisimo(pg1), 50)
            assert not np.allclose(pg1, pg0), "комиссия меняет годовые суммы"
        a, b = kv7.vybor(kub, "S1", "X", 2018, 0, V["T07"].klyuch, 50), kv7.vybor(kub, "S1", "X", 2018, 0, V["ЯКОРЬ"].klyuch, 50)
        assert list(a["ks"]) != list(b["ks"]), "мутант «комиссия 0,40 % вместо 0,05 %» даёт другой набор"


def test_T09_nichya_po_t_reshaetsya_bolshim_sharpe_okna_zatem_indeksom_i_mutanty():
    t = np.array([1.0, 1.0, 1.0, 0.5, -np.inf, -np.inf])
    sh = np.array([0.1, 0.9, 0.9, 5.0, 0.2, 0.7])
    with mock.patch.object(ko, "sharpe_vektor", lambda *a: sh):
        kluchi = kv7.klyuchi_rangirovaniya(t, None, "S1", "X", 2018, 0, V["T09"].klyuch)
        assert list(kr.top(kluchi, 6)) == [1, 2, 0, 3, 5, 4], "t, затем больший Шарп, затем меньший индекс; хвост (−∞) тоже по Шарпу"
        assert list(kr.top(kv7.klyuchi_rangirovaniya(t, None, "S1", "X", 2018, 0, V["T08"].klyuch), 6)) == [0, 1, 2, 3, 4, 5], "ничьи по индексу"
    assert list(kr.top([-t, sh], 6))[:3] != [1, 2, 0], "мутант (меньший Шарп вперёд) не должен совпасть"
    assert list(kr.top([-t, -sh[::-1]], 6)) != [1, 2, 0, 3, 5, 4]
    with pytest.raises(ValueError):
        kv7.klyuchi_rangirovaniya(t, None, "S1", "X", 2018, 0, V["T09"].klyuch._replace(nichya="x"))


def test_T09_vybor_na_sinteticheskom_kube_ravnen_nezavisimomu_raschetu(kub):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        pg = ko.summy_po_godam(kub, "S1", "Z", 2018, ("rash",), 0, 0)
        t = t_nezavisimo(pg)
        sh = ko.sharpe_vektor(kub, "S1", "Z", 2018, ("rash",), 0, 0)
        ozhid = list(np.lexsort((np.arange(len(t)), -sh, -t))[:50])
        assert list(kv7.vybor(kub, "S1", "Z", 2018, 0, V["T09"].klyuch, 50)["ks"]) == ozhid


def test_T08_golosovanie_izvestnyj_otvet_i_otlichie_ot_usredneniya(kub):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        r = kv7.vybor(kub, "S1", "X", 2018, 0, V["T08"].klyuch, 50)
        a, b = kub.granicy_goda("X", 2018)
        P = np.asarray(kub.poz("S1", "X")[r["ks"], a:b], float)
        s, m = P.sum(axis=0), np.abs(P).sum(axis=0)
        ozhid = np.where(m / 50 > 0.5, 1.0, 0.0) * np.sign(s)
        golos = krug3_sborka.pozicija_goda(kub, "S1", "X", 2018, r, "golos")
        usr = krug3_sborka.pozicija_goda(kub, "S1", "X", 2018, r, "usr")
    assert np.array_equal(golos, ozhid) and set(np.unique(golos)) <= {-1.0, 0.0, 1.0}
    assert np.allclose(usr, P.mean(axis=0)) and not np.array_equal(golos, usr) and np.count_nonzero(golos) > 0


def test_tablica_nichej_izvestnyj_otvet_dolya_kletok_s_ravnymi_ocenkami():
    vyb = {("S1", "A", 2022): {"ocenki": np.array([1.0, 1.0, 1.0])}, ("S1", "B", 2022): {"ocenki": np.array([2.0, 1.0, 1.0])}, ("S2", "A", 2022): {"ocenki": np.array([-np.inf] * 4)}}
    res = {(v.nomer, e): {"vybory": vyb} for v in k7.KARTA_7[:1] for e in range(3)}
    n = kt7.tablica_nichej(k7.KARTA_7[:1], res)
    assert list(n.kletok) == [3] * 3 and list(n.razmer_nabora) == [20] * 3
    assert np.allclose(n.dolya_kletok_vse_ocenki_ravny, 2 / 3) and np.allclose(n.srednee_chislo_razlichnyh_ocenok, (1 + 2 + 1) / 3)
    vyb2 = {("S1", "A", 2022): {"ocenki": np.array([1.0, 1.0 + 1e-12])}}                  # равны после округления до 9 знаков
    assert kt7.tablica_nichej(k7.KARTA_7[:1], {(v.nomer, e): {"vybory": vyb2} for v in k7.KARTA_7[:1] for e in range(3)}).dolya_kletok_vse_ocenki_ravny.iloc[0] == 1.0
