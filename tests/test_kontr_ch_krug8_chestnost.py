"""K11: честность каждого из 8 видов выбора круга 8 (U01–U08) на синтетическом кубе (3 бумаги, мини-сетка K = 432, без сети), мутанты, и согласованность с прежним кодом.

Порча всех цен с первой сессии года Y и порча только первой сессии Y не меняют набор, оценки, векторы критериев, порог U03, резерв U08 и 50 розыгрышей U07 — тем же кодом выбора, что в счётчике.
Мутанты окна пойманы для каждого вида; для U01/U02 — «дневной ряд до конца года Y», для видов с t — «годовые ячейки с годом Y», для U08 — «входы до конца года Y», для видов с Шарпом — «Шарп года Y вместо окна».
"""
from unittest import mock

import numpy as np
import pytest

from moex_volatility.kontr.chestnyj import dvizhok, krug3_vybor as kv3, krug5_vybor as kv5, krug8_chestnost as c8, krug8_pravila as pr, krug8_karta as k8, krug8_vybor as kv8, krug_chestnost as kc, krug_okno as ko

VSE = list(k8.KARTA_8) + [k8.YAKOR]
S_SHARPE = [v for v in VSE if v.kriterij in ("u01", "u02", "u03", "u04", "u05", "u06", "u08")]
S_T = [v for v in VSE if v.kriterij in ("u01", "u02", "u03", "u04", "u05", "u07", "yakor")]
S_DNEVNYE = [v for v in VSE if v.kriterij in ("u01", "u02")]


@pytest.fixture(scope="module")
def stend(tmp_path_factory):
    return kc.Stend(tmp_path_factory.mktemp("stend8"), 2018)


@pytest.fixture(scope="module")
def kub(stend):
    return stend.kuby["chistyj"]


@pytest.mark.parametrize("v", VSE, ids=lambda v: v.nomer)
def test_vybor_goda_ne_zavisit_ot_cen_goda_Y(stend, v):
    ok, msg = c8.proverit(v, stend)
    assert ok, msg


@pytest.mark.parametrize("mutant", list(kc.mutanty()))
@pytest.mark.parametrize("v", VSE, ids=lambda v: v.nomer)
def test_mutanty_okna_pojmany_dlya_kazhdogo_varianta(stend, v, mutant):
    assert c8.lovit_mutant(v, stend, mutant), f"{v.nomer}: мутант «{mutant}» не пойман"


@pytest.mark.parametrize("v", S_SHARPE, ids=lambda v: v.nomer)
def test_mutant_Sharpa_goda_Y_vmesto_okna_pojman(stend, v):
    with mock.patch.object(ko, "sharpe_vektor", lambda kub, sid, t, god, okno, e, ic: np.round(kub.sharpe_goda(sid, t, god, e, ic), 9)):
        ok, _ = c8.proverit(v, stend)
    assert not ok


@pytest.mark.parametrize("v", S_T, ids=lambda v: v.nomer)
def test_mutant_godovyh_yacheek_s_godom_Y_pojman(stend, v):
    def godovye_s_Y(kub, sid, t, god, okno=kv5.OKNO, e=0, ic=kv5.IC):
        y = np.array(kub.yach(sid, t)[:, [kub.goda.index(g) for g in range(kub.goda[0], god + 1)], e, ic, :], float)
        return list(range(kub.goda[0], god + 1)), y[:, :, 0], y[:, :, 1], y[:, :, 2]
    with mock.patch.object(kv5, "godovye", godovye_s_Y):
        ok, _ = c8.proverit(v, stend)
    assert not ok, f"{v.nomer}: выбор по ячейкам с годом Y не пойман"


_DNEVNYE = kv5.dnevnye


def dnevnye_do_konca_goda(kub, sid, t, god, okno=kv5.OKNO, e=0, ic=kv5.IC, blok=2048):
    a0 = ko.okno_strok(kub, t, god, okno)[0]
    with mock.patch.object(ko, "okno_strok", lambda k, tt, g, o: (a0, k.granicy_goda(tt, g)[1])):
        return _DNEVNYE(kub, sid, t, god, okno, e, ic, blok)


@pytest.mark.parametrize("v", S_DNEVNYE, ids=lambda v: v.nomer)
def test_mutant_dnevnogo_ryada_do_konca_goda_Y_pojman(stend, v):
    assert c8.proverit(v, stend)[0]
    with mock.patch.object(kv5, "dnevnye", dnevnye_do_konca_goda):
        ok, _ = c8.proverit(v, stend)
    assert not ok


def test_mutant_vhodov_do_konca_goda_Y_pojman_dlya_U08(stend):
    v = [x for x in VSE if x.kriterij == "u08"][0]
    assert c8.proverit(v, stend)[0]
    with mock.patch.object(ko, "okno_strok", lambda k, tt, g, o: (k.granicy_goda(tt, ko.pravilo_okna(k, g, o)[0])[0], k.granicy_goda(tt, g)[1])):
        ok, _ = c8.proverit(v, stend)
    assert not ok, "U08: входы окна до конца года Y не пойманы"


@pytest.mark.parametrize("v", VSE, ids=lambda v: v.nomer)
def test_sravnenie_ne_pustoe_na_chistom_kube(stend, v):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        rs = [kv8.vybor(stend.kuby["chistyj"], sid, t, 2018, e, v.kriterij) for e in (0, 1, 2) for sid in ("S1", "S2") for t in kc.TICKERY]
    assert all(len(r["ks"]) >= 10 for r in rs) and all(len(g) > 0 for r in rs for g in r["gruppy"])
    if v.kriterij in ("u02", "u04", "u05", "u07", "u08", "yakor"):
        assert all(len(r["ks"]) == 50 and len(set(r["ks"].tolist())) == 50 for r in rs)
    if v.kriterij in ("u01",):
        assert all(len(r["ks"]) == 150 for r in rs)
    if v.kriterij == "u06":
        assert all(len(r["ks"]) == 200 for r in rs)


def test_nabory_raznyh_vidov_ne_sovpadayut(stend):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        nabory = {v.nomer: tuple(sorted(set(kv8.vybor(stend.kuby["chistyj"], "S1", "X", 2018, 0, v.kriterij)["ks"].tolist()))) for v in VSE}
    assert len(set(nabory.values())) >= 6, nabory


def test_u07_rozygrysh_deystvitelno_menyaet_nabor_na_chistom_kube(kub):
    """Иначе тест честности U07 сравнивал бы одинаковые наборы: на синтетике ничья на границе отсечки должна быть хотя бы в одной клетке."""
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        kp = [kv8.vybor(kub, sid, t, 2018, e, "u07")["ks_povtorov"] for e in (0, 1, 2) for sid in ("S1", "S2") for t in kc.TICKERY]
    assert any(len({tuple(sorted(x)) for x in k.tolist()}) > 1 for k in kp)


def test_u03_na_sinteticheskom_kube_porog_5_pri_min_10_ne_rasshiryaetsya_a_pri_min_200_rasshiryaetsya(kub):
    """На мини-сетке K = 432 пересечение 5 % (22 места) при множестве ничьих набирает ≥ 10 сразу; расширение проверяется поднятым порогом (min_n = 200)."""
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        p = [kv8.vybor(kub, sid, t, 2018, e, "u03")["procent"] for e in (0, 1, 2) for sid in ("S1", "S2") for t in kc.TICKERY]
        with mock.patch.object(pr, "MIN_U03", 200):
            p2 = [kv8.vybor(kub, sid, t, 2018, e, "u03")["procent"] for e in (0, 1, 2) for sid in ("S1", "S2") for t in kc.TICKERY]
    assert min(p) >= 5 and min(p2) > 5 and max(p2) > max(p), (p, p2)


def test_u03_chestnost_i_mutanty_okna_pri_srabatyvayushchem_rasshirenii(stend):
    v = [x for x in VSE if x.kriterij == "u03"][0]
    with mock.patch.object(pr, "MIN_U03", 200):
        assert c8.proverit(v, stend)[0]
        for m in kc.mutanty():
            assert c8.lovit_mutant(v, stend, m), m


def test_u08_na_sinteticheskom_kube_vhody_ravny_nezavisimomu_raschetu(kub):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        for e in (0, 1, 2):
            vh = kv8.vektory(kub, "S1", "X", 2018, e, ["vh"])["vh"]
            a0, E = ko.okno_strok(kub, "X", 2018, kv5.OKNO)
            ozhid = []
            for k in range(0, kc.N_KOMB_POZ, 7):
                p = np.asarray(kub.poz("S1", "X")[k, :E], int)
                pp = np.concatenate([[0], p[:-1]])
                q = p if e == 0 else (np.where(p != 0, p, pp) if e == 1 else pp)
                ozhid.append(sum(1 for d in range(a0, E) if q[d] != 0 and q[d - 1] == 0))
            assert list(vh[::7][:len(ozhid)]) == ozhid and max(ozhid) >= 5 > min(ozhid), (e, ozhid[:10])


def _poryadok_python(x):
    return sorted(range(len(x)), key=lambda k: (-x[k], k))


def test_vidy_ravny_prezhnemu_kodu_i_nezavisimomu_raschetu(kub):
    """Составные виды = склейка прежних выборов: Шарп (X07 — `polnaya_top`), t (якорь Z03 — `krug5_vybor`), Сортино (Z01), окна 2, 3, 5 лет; U02 и U04/U05 — пересчёт сортировкой в Python."""
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        for e in (0, 2):
            sid, t, g = "S2", "Y", 2018
            u01, u06, vs = kv8.vybor(kub, sid, t, g, e, "u01"), kv8.vybor(kub, sid, t, g, e, "u06"), kv8.vektory(kub, sid, t, g, e, ["sh", "t", "sor"])
            z03, z01 = kv5.vybor(kub, sid, t, g, e, "t_godov"), kv5.vybor(kub, sid, t, g, e, "sortino")
            x07 = kv3.polnaya_top(kub, sid, t, g, ("rash",), e, 0)
            assert list(u01["ks"][:50]) == list(x07["ks"]) and list(u01["ks"][50:100]) == list(z03["ks"]) and list(u01["ks"][100:]) == list(z01["ks"])
            assert list(kv8.vybor(kub, sid, t, g, e, "yakor")["ks"]) == list(z03["ks"]) and np.allclose(kv8.vybor(kub, sid, t, g, e, "yakor")["ocenki"], z03["ocenki"])
            assert [list(u06["ks"][50 * i:50 * i + 50]) for i in range(4)] == [list(kv3.polnaya_top(kub, sid, t, g, o, e, 0)["ks"]) for o in (("rash",), ("n", 2), ("n", 3), ("n", 5))]
            r = [{k: i for i, k in enumerate(_poryadok_python(vs[im].tolist()))} for im in ("sh", "t", "sor")]
            summa = [sum(x[k] for x in r) for k in range(len(vs["sh"]))]
            assert list(kv8.vybor(kub, sid, t, g, e, "u02")["ks"]) == sorted(range(len(summa)), key=lambda k: (summa[k], k))[:50]
            sh, tt = vs["sh"].tolist(), vs["t"].tolist()
            cand = sorted(_poryadok_python(sh)[:200])
            assert list(kv8.vybor(kub, sid, t, g, e, "u04")["ks"]) == sorted(cand, key=lambda k: (-tt[k], k))[:50]
            cand = sorted(_poryadok_python(tt)[:200])
            assert list(kv8.vybor(kub, sid, t, g, e, "u05")["ks"]) == sorted(cand, key=lambda k: (-sh[k], k))[:50]
