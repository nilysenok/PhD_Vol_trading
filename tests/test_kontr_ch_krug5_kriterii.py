"""K10: критерии круга 5 (Z01–Z09) на известном ответе (синтетика, независимый расчёт), «в конец», ничьи по меньшему индексу, мутанты главных критериев пойманы,
дневной путь Z01/Z02 и годовые ячейки равны прежним примитивам окна (`krug_okno`). Определения — KRUG_5_opredeleniya.md.

Мутант «пойман» = функция проверки известного ответа на мутанте возвращает False, на настоящем коде — True.
"""
from unittest import mock

import numpy as np
import pytest

from moex_volatility.kontr.chestnyj import dvizhok, krug5_karta as k5, krug5_kriterii as kr, krug5_vybor as kv, krug_chestnost as kc, krug_okno as ko, tri_ispolneniya as isp

SQ = np.sqrt(252)
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")          # мутанты делят на ноль нарочно


def ravno(a, b, atol=1e-8):
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=atol))


def yach(mean, sd, n=10):
    """Ячейка года (n, S, S2) с заданным средним и стандартным отклонением (ddof = 1): годовой Шарп = mean·√252/sd."""
    S = mean * n
    return n, S, (n - 1) * sd * sd + S * S / n


def kletki(spec):
    """spec[комбинация][год] = (mean, sd) -> (n, S, S2), каждая (K, L)."""
    a = np.array([[yach(*c) for c in row] for row in spec])
    return a[:, :, 0], a[:, :, 1], a[:, :, 2]


def iz_dnej(gody):
    """gody — список массивов дневных net одной комбинации -> (n, S, S2) по годам: (1, L)."""
    return tuple(np.array([[f(np.asarray(g, float)) for g in gody]]) for f in (len, np.sum, lambda x: np.sum(x * x)))


def sharpe_dnej(x):
    return float(np.mean(x) * SQ / np.std(x, ddof=1))


# ---- Z01 Сортино -------------------------------------------------------------------------------------------------------------------------------------
SORT_NET = np.array([[0.02, -0.01, 0.02, -0.01], [0, 0, 0, 0], [0.01, 0.02, 0, 0.03], [-0.01, 0, 0, 0], [0.03, -0.01, 0, 0]])
SORT_OTVET = [np.sqrt(5e-5) ** -1 * 0.005, 0.0, np.inf, -0.5, 1.0]        # 0,005 / √(2e-4/4); нет минусов: +∞ при mean > 0, иначе 0; −0,0025 / 0,005; 0,005 / 0,005


def znaet_sortino(f):
    return ravno(f(SORT_NET), SORT_OTVET)


def test_Z01_sortino_izvestnyj_otvet_delenie_na_vse_dni():
    assert znaet_sortino(kr.sortino)
    assert kr.sortino(SORT_NET)[4] == 1.0, "деление на ВСЕ дни окна, а не только на отрицательные"


def test_Z01_mutanty_sortino_pojmany():
    neg = lambda x: np.round(x.mean(axis=1) / np.sqrt((np.minimum(x, 0) ** 2).sum(axis=1) / np.maximum((x < 0).sum(axis=1), 1)), 9)
    sharpe = lambda x: np.round(x.mean(axis=1) / np.maximum(x.std(axis=1, ddof=1), 1e-12), 9)
    znak = lambda x: -kr.sortino(x)
    verh = lambda x: np.round(x.mean(axis=1) / np.sqrt((np.maximum(x, 0) ** 2).sum(axis=1) / x.shape[1] + 1e-30), 9)
    for m in (neg, sharpe, znak, verh):
        assert not znaet_sortino(m)


# ---- Z02 Кальмар -------------------------------------------------------------------------------------------------------------------------------------
KAL_NET = np.array([[0.01, -0.02, 0.03, -0.01, 0.02], [0.01, 0.01, 0.01, 0.01, 0.01], [-0.01, 0.02, -0.03, 0.0, 0.0], [-0.02, 0.05, 0.0, 0.0, 0.0], [0, 0, 0, 0, 0]])
KAL_OTVET = [1.5, -np.inf, -np.inf, -np.inf, -np.inf]     # сумма 0,03 / просадка 0,02; без просадки; сумма ≤ 0; без просадки («без начального нуля»); пусто


def znaet_kalmar(f):
    return ravno(f(KAL_NET), KAL_OTVET)


def test_Z02_kalmar_izvestnyj_otvet_i_hvost():
    assert znaet_kalmar(kr.kalmar)
    assert ravno(kr.prosadka(KAL_NET)[:3], [-0.02, 0.0, -0.03])


def test_Z02_mutanty_kalmar_pojmany():
    s = lambda x: x.sum(axis=1)
    c0 = lambda x: np.concatenate([np.zeros((len(x), 1)), np.cumsum(x, axis=1)], axis=1)
    s_dd0 = lambda x: np.where(s(x) > 1e-12, np.round(s(x) / np.maximum(-(c0(x) - np.maximum.accumulate(c0(x), axis=1)).min(axis=1), 1e-12), 9), -np.inf)
    bez_hvosta = lambda x: np.round(s(x) / np.maximum(-kr.prosadka(x), 1e-12), 9)
    bez_znaka_summy = lambda x: np.where(kr.prosadka(x) < -1e-12, np.round(s(x) / np.maximum(-kr.prosadka(x), 1e-12), 9), -np.inf)
    po_std = lambda x: np.round(s(x) / np.maximum(x.std(axis=1, ddof=1), 1e-12), 9)
    for m in (s_dd0, bez_hvosta, bez_znaka_summy, po_std):
        assert not znaet_kalmar(m)


# ---- Z03 t годовых сумм ------------------------------------------------------------------------------------------------------------------------------
T_S = np.array([[0.1, 0.2, 0.3], [0.1, 0.1, 0.1], [0.1, 0.0, 0.0], [-0.1, -0.2, -0.3]])
T_OTVET = [2.0, -np.inf, 1 / np.sqrt(3), -2.0]


def znaet_t(f):
    return ravno(f(T_S), T_OTVET) and ravno(f(T_S[:, :2]), [-np.inf] * 4)


def test_Z03_t_godov_izvestnyj_otvet_menshe_treh_let_i_nulevoj_razbros_v_konec():
    assert znaet_t(kr.t_godov)


def test_Z03_mutanty_pojmany():
    def mk(ddof=1, koren=False, tail=True, minl=3):
        def f(S):
            sd = S.std(axis=1, ddof=ddof)
            ok = sd > 1e-12 if tail else np.ones(len(S), bool)
            v = np.where(ok, S.mean(axis=1) / np.where(ok, sd, 1.0), -np.inf)
            v = v * (np.sqrt(S.shape[1]) if koren else 1.0)
            return np.where(S.shape[1] >= minl, np.round(v, 9), -np.inf)
        return f
    for m in (mk(ddof=0), mk(koren=True), mk(minl=2)):
        assert not znaet_t(m)
    assert not znaet_t(lambda S: np.where(np.isfinite(mk(tail=False)(S)), mk(tail=False)(S), 0.0))


# ---- Z04 доля прибыльных лет и ничьи -----------------------------------------------------------------------------------------------------------------
def test_Z04_dolya_let_izvestnyj_otvet_nulevoj_god_ne_pribylnyj():
    S = np.array([[0.1, 0.2, -0.1, -0.3], [0.1, 0.2, 0.3, 0.0], [0, 0, 0, 0], [1e-13, 0.5, 0.5, 0.5]])
    assert ravno(kr.dolya_let(S), [0.5, 0.75, 0.0, 0.75]), "ноль и шум 1e-13 не прибыль"
    assert not ravno((S >= 0).mean(axis=1), kr.dolya_let(S))


def test_ranzhirovanie_nichi_po_menshemu_indeksu_i_po_vtorichnomu_klyuchu():
    assert list(kr.top([np.zeros(5)], 5)) == [0, 1, 2, 3, 4]
    dolya, sh = np.array([0.5, 0.5, 0.75, 0.5]), np.array([1.0, 2.0, 0.1, 2.0])
    assert list(kr.top([-dolya, -sh], 4)) == [2, 1, 3, 0], "доля, при равенстве — Шарп, затем меньший индекс"
    ocenka = np.array([-np.inf, -1.0, -np.inf, 0.0])
    assert list(kr.top([-ocenka], 4)) == [3, 1, 0, 2], "«в конец» (−∞ в оценке → +∞ в ключе) идёт после остальных; внутри хвоста — по меньшему индексу"
    with pytest.raises(ValueError):
        kr.top([np.array([np.nan, 1.0])])


def test_Z04_mutant_bez_vtorichnogo_klyucha_otlichaetsya():
    dolya, sh = np.array([0.5, 0.5]), np.array([1.0, 2.0])
    assert list(kr.top([-dolya, -sh], 2)) == [1, 0] and list(kr.top([-dolya], 2)) == [0, 1]


# ---- Z05 медиана годовых Шарпов ----------------------------------------------------------------------------------------------------------------------
M_SPEC = [[(0.001, 0.01), (0.002, 0.01), (0.010, 0.01)],          # годовые Шарпы в единицах √252: 0,1 / 0,2 / 1,0 — медиана 0,2, среднее 0,43
          [(0.005, 0.01), (0.0, 0.0), (0.004, 0.01)],              # год без сделок — Шарп 0 входит в медиану: 0,5 / 0 / 0,4 → медиана 0,4 (без нуля было бы 0,45)
          [(0.001, 0.01), (0.001, 0.01), (0.001, 0.01), (0.020, 0.01)]]   # четыре года: 0,1 / 0,1 / 0,1 / 2,0 → медиана 0,1


def test_Z05_mediana_sharpe_izvestnyj_otvet_chetnoe_chislo_let():
    n, S, S2 = kletki(M_SPEC[:2])
    sh = lambda m, s: m * SQ / s
    assert ravno(kr.mediana_sharpe(n, S, S2), [sh(0.002, 0.01), sh(0.004, 0.01)])
    n, S, S2 = kletki([M_SPEC[2]])
    assert ravno(kr.mediana_sharpe(n, S, S2), [sh(0.001, 0.01)]), "четыре года: среднее двух средних (0,1 и 0,1)"
    n, S, S2 = kletki([[(0.001, 0.01), (0.003, 0.01), (0.002, 0.01), (0.020, 0.01)]])
    assert ravno(kr.mediana_sharpe(n, S, S2), [sh(0.0025, 0.01)])


def test_Z05_mutanty_pojmany():
    n, S, S2 = kletki(M_SPEC[:2])
    sh = lambda m, s: m * SQ / s
    ok = [sh(0.002, 0.01), sh(0.004, 0.01)]
    sredn = np.round(isp.sharpe_iz_summ(n, S, S2).mean(axis=1), 9)
    bez_nulej = np.array([np.median(r[r != 0]) for r in isp.sharpe_iz_summ(n, S, S2)])
    assert ravno(kr.mediana_sharpe(n, S, S2), ok) and not ravno(sredn, ok) and not ravno(bez_nulej, ok)


# ---- Z06 худший год ----------------------------------------------------------------------------------------------------------------------------------
def test_Z06_hudshij_god_maksimin():
    S = np.array([[0.1, -0.05, 0.2], [0.02, 0.03, 0.01], [0, 0, 0]])
    assert ravno(kr.hudshij_god(S), [-0.05, 0.01, 0.0])
    assert list(kr.top([-kr.hudshij_god(S)], 3)) == [1, 2, 0], "лучше — наибольший худший год, хотя сумма у нулевой комбинации и у второй меньше"
    for m in (S.sum(axis=1), S.mean(axis=1), S.max(axis=1)):
        assert list(kr.top([-m], 3)) != [1, 2, 0]


# ---- Z07 вторая половина окна ------------------------------------------------------------------------------------------------------------------------
def _gody_dnej(zerno, L):
    rng = np.random.default_rng(zerno)
    return [rng.normal(0.0005 * (j % 3), 0.01, 30 + 3 * j) for j in range(L)]


@pytest.mark.parametrize("L,h", [(7, 4), (8, 4), (5, 3), (4, 2), (3, 2)])
def test_Z07_vtoraya_polovina_izvestnyj_otvet_nechetnoe_chislo_bolshaya_polovina(L, h):
    gody = _gody_dnej(L, L)
    ozhid = sharpe_dnej(np.concatenate(gody[-h:]))
    n, S, S2 = iz_dnej(gody)
    assert ravno(kr.vtoraya_polovina(n, S, S2), [ozhid], 1e-8)
    for p in {L // 2, L - h + 1, L}:
        if p != h:
            assert not ravno(sharpe_dnej(np.concatenate(gody[-p:])), ozhid), (L, p)


# ---- Z08 веса лет ------------------------------------------------------------------------------------------------------------------------------------
def test_Z08_vesa_let_vdvoe_kazhdye_dva_goda_nazad_ot_Y_minus_1():
    assert ravno(kr.vesa_let([2021, 2020, 2019, 2017, 2015], 2022), [1.0, 2 ** -0.5, 0.5, 0.25, 0.125])
    assert ravno(kr.vesa_let([2024], 2025), [1.0]) and ravno(kr.vesa_let([2022], 2025), [2 ** -1.0])


def test_Z08_ves_let_izvestnyj_otvet_po_dnyam_i_mutanty():
    gody, god = list(range(2017, 2022)), 2022
    dni = _gody_dnej(8, 5)
    w = kr.vesa_let(gody, god)
    r = np.concatenate(dni)
    wd = np.concatenate([np.full(len(d), wi) for d, wi in zip(dni, w)])
    W, A, B = wd.sum(), (wd * r).sum(), (wd * r * r).sum()
    ozhid = (A / W) * SQ / np.sqrt((B - A * A / W) / (W - 1))
    n, S, S2 = iz_dnej(dni)
    assert ravno(kr.ves_let(n, S, S2, w), [ozhid])
    for m in (np.ones(5), 2.0 ** (-(god - 1 - np.array(gody, float))), w[::-1], 2.0 ** (-(god - 1 - np.array(gody, float)) / 4)):
        assert not ravno(kr.ves_let(n, S, S2, m), [ozhid]), "равные веса / полураспад 1 год / обратный порядок / полураспад 4 года не должны совпасть"


# ---- Z09 средний ранг по годам -----------------------------------------------------------------------------------------------------------------------
def test_Z09_srednij_rang_izvestnyj_otvet_i_mutant_srednij_sharpe():
    n, S, S2 = kletki([[(0.010, 0.001), (0.000, 0.001)], [(0.001, 0.001), (0.0005, 0.001)], [(0.0009, 0.001), (0.020, 0.001)]])    # Шарпы: [10, 1, .9] и [0, .5, 20] (в единицах mean/sd)
    assert ravno(kr.srednij_rang(n, S, S2), [2.0, 2.0, 2.0])
    sredn = isp.sharpe_iz_summ(n, S, S2).mean(axis=1)
    assert list(np.argsort(-sredn)) == [2, 0, 1] and list(kr.top([kr.srednij_rang(n, S, S2)], 3)) == [0, 1, 2], "средний Шарп ставит третью первой, средний ранг — ничья → индекс"
    n, S, S2 = kletki([[(0.001, 0.01)], [(0.001, 0.01)], [(0.0, 0.0)]])
    assert ravno(kr.srednij_rang(n, S, S2), [1.0, 2.0, 3.0]), "ничья внутри года — меньший индекс"


def test_Z09_men_she_luchshe():
    n, S, S2 = kletki([[(0.001, 0.01), (0.001, 0.01)], [(0.009, 0.01), (0.009, 0.01)]])
    assert list(kr.top([kr.srednij_rang(n, S, S2)], 2)) == [1, 0]


# ---- дневной путь и годовые ячейки = прежние примитивы окна -------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def kub(tmp_path_factory):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        return kc.postroit(tmp_path_factory.mktemp("kub5"))


@pytest.mark.parametrize("e", [0, 1, 2])
def test_dnevnoj_put_Z02_ravnen_prezhnim_prosadke_i_summe_okna(kub, e):
    god, ks, chislo = 2018, np.arange(kc.N_KOMB_POZ), 0
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        for ic in (0, 1):                                         # при комиссии 0,40 % прибыльных комбинаций на синтетике мало; при 0,05 % — больше
            _, kal = kv.dnevnye(kub, "S1", "X", god, kv.OKNO, e, ic)
            dd, _ = ko.prosadka_i_ekspoziciya(kub, "S1", "X", god, kv.OKNO, e, ic, ks)
            s = ko.summy_okna(kub, "S1", "X", god, kv.OKNO, e, ic)[1]
            ok = (s > 1e-12) & (dd < -1e-12)
            assert np.array_equal(np.isfinite(kal), ok)
            assert np.allclose(kal[ok], np.round(s[ok] / -dd[ok], 9), rtol=0, atol=1e-7)
            chislo += ok.sum()
    assert chislo >= 5, "сравнение не пустое"


def test_dnevnoj_put_ne_zavisit_ot_razmera_bloka_i_Z01_srednee_ravno_summe_okna(kub):
    god = 2018
    a0, E = ko.okno_strok(kub, "Y", god, kv.OKNO)
    s = ko.summy_okna(kub, "S2", "Y", god, kv.OKNO, 0, 0)
    assert np.all(s[0] == E - a0), "число строк окна равно E − a0"
    s1, k1 = kv.dnevnye(kub, "S2", "Y", god, kv.OKNO, 0, 0, blok=7)
    s2, k2 = kv.dnevnye(kub, "S2", "Y", god, kv.OKNO, 0, 0, blok=2048)
    assert np.array_equal(s1, s2) and np.array_equal(k1, k2) and np.isfinite(s1).all()


@pytest.mark.parametrize("e", [0, 2])
def test_godovye_yachejki_ravny_prezhnim_summam_okna_i_summam_po_godam(kub, e):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        gody, n, S, S2 = kv.godovye(kub, "S1", "Z", 2018, kv.OKNO, e)
        n0, s0, q0 = ko.summy_okna(kub, "S1", "Z", 2018, kv.OKNO, e, 0)
        po_godam = ko.summy_po_godam(kub, "S1", "Z", 2018, kv.OKNO, e, 0)
    assert gody == [2013, 2014, 2015, 2016, 2017]
    assert np.allclose(n.sum(axis=1), n0) and np.allclose(S.sum(axis=1), s0, atol=1e-12) and np.allclose(S2.sum(axis=1), q0, atol=1e-12) and np.allclose(S, po_godam, atol=1e-12)


def test_vybor_Z06_Z03_ravny_nezavisimomu_raschetu_po_prezhnim_primitivam(kub):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        pg = ko.summy_po_godam(kub, "S2", "X", 2018, kv.OKNO, 0, 0)
        r6, r3 = kv.vybor(kub, "S2", "X", 2018, 0, "hudshij_god"), kv.vybor(kub, "S2", "X", 2018, 0, "t_godov")
    mn = np.round(pg.min(axis=1), 9)
    assert list(r6["ks"]) == list(np.argsort(-mn, kind="stable")[:50]) and ravno(r6["ocenki"], mn[r6["ks"]])
    sd = pg.std(axis=1, ddof=1)
    t = np.where(sd > 1e-12, np.round(pg.mean(axis=1) / np.where(sd > 1e-12, sd, 1), 9), -np.inf)
    assert list(r3["ks"]) == list(np.argsort(-t, kind="stable")[:50]) and ravno(r3["ocenki"], t[r3["ks"]])


def test_karta_5_devyat_variantov_Z01_Z09_popytki_160_186():
    assert [v.nomer for v in k5.KARTA_5] == [f"Z{i:02d}" for i in range(1, 10)] and len(k5.KRITERII) == 9
    assert all(v.top == 50 and v.sborka == "usr" and not v.filtr and v.okno == ("rash",) for v in k5.KARTA_5)
    assert k5.POPYTOK_PROSHLYH + 1 == 160 and k5.POPYTOK_PROSHLYH + 3 * 9 == k5.N_POPYTOK == 186
