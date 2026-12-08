"""K55, мутанты: подложенная ошибка (текстовая замена в модуле, `kontr_pr_k25.mutirovat`) должна ломать известный ответ; на настоящем коде ответ верен. ≥ 2 мутанта на поле:
`rynok_bar1` (медиана с самой бумагой, первые два бара, знак перепутан, порог «пять бумаг» → четыре); `pered` (день D в R5, день D в серии, `znak` перепутан, σ по пяти дням, нестрогая граница → строгая);
`zapas_do_celi` (E = закрытие первого бара, E = открытие дня при следующем баре, запас не в процентах, короткая сторона без знака, граница строгая). Источник строится заново на каждый прогон."""
import pytest

import kontr_pr_k28 as K
import kontr_pr_k55 as H
from moex_volatility.kontr import pravila as paket
from moex_volatility.kontr.pravila import pered, razryv_otkr, rynok_bar1, zapas_do_celi

import test_kontr_pr_k55_pered as TP
import test_kontr_pr_k55_rynok_bar1 as TR
import test_kontr_pr_k55_zapas as TZ


# ---- rynok_bar1 -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def otn_r1():
    r1 = {t: (0.001 if i < 8 else 0.002) for i, t in enumerate(TR.DRUGIE)}
    return {**r1, "AFLT": 0.0016}


def run_rb(monkeypatch, mod, scenarij):
    monkeypatch.setattr(paket, "rynok_bar1", mod)
    return scenarij()


def stor_mediana():
    return TR.torg("otn_protiv", r1=otn_r1())


def stor_bar():
    return TR.torg("protiv", r1=TR.rynok(0.001), r2={**TR.rynok(-0.005), "AFLT": 0.001})


def stor_znak():
    return TR.torg("protiv", r1=TR.rynok(0.003))


def stor_pyat():
    dni = H.dni17r(TR.LONG, {t: 0.003 for t in TR.DRUGIE})
    return H.storony({t: dni[t] for t in H.BUMAGI[:5]}, TR.p("protiv"))


@pytest.mark.parametrize("scenarij,real", [(stor_mediana, {"AFLT": 1.0}), (stor_bar, {"AFLT": 1.0}), (stor_znak, {"AFLT": 1.0}), (stor_pyat, {})])
def test_rynok_izvestnye_otvety_na_nastoyashchem_kode(monkeypatch, scenarij, real):
    assert run_rb(monkeypatch, rynok_bar1, scenarij) == real


@pytest.mark.parametrize("scenarij,staroe,novoe,mut_otvet", [
    (stor_mediana, "np.delete(R, est.index(tiker), axis=1) if tiker in est else R", "R", {}),                                    # медиана вместе с самой бумагой
    (stor_bar, "vh.c[d.nach] / vh.o[d.nach] - 1.0", "vh.c[d.nach + 1] / vh.o[d.nach] - 1.0", {}),                                # первые два бара вместо первого
    (stor_znak, '"protiv": s * M1 < 0', '"protiv": s * M1 > 0', {}),                                                             # protiv ↔ po
    (stor_pyat, "MIN_BUMAG = 5", "MIN_BUMAG = 4", {"AFLT": 1.0}),                                                                # достаточно четырёх остальных
])
def test_mutanty_rynok_bar1(monkeypatch, scenarij, staroe, novoe, mut_otvet):
    assert run_rb(monkeypatch, K.mut(rynok_bar1, staroe, novoe), scenarij) == mut_otvet


# ---- pered ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def vhod_p(monkeypatch, mod, c, pered_, d_zakr=None):
    monkeypatch.setattr(paket, "pered", mod)
    return H.vhod_pered(H.dd_pered(c, -1, d_zakr), pered_) is not None


def o_dnya(c):
    return H.dd_pered(c)[-1][0][0]


def sc_r5(monkeypatch, mod):
    c = TP.c5(-0.04)                                                                                                             # R5 = −4 %, закрытие D в 1,4 раза выше открытия: «C(D) / C(D−5) − 1» дал бы плюс
    return vhod_p(monkeypatch, mod, c, TP.dvizh("po"), o_dnya(c) * 1.4)


def sc_znak(monkeypatch, mod):
    return vhod_p(monkeypatch, mod, TP.c5(-0.04), TP.dvizh("po")), vhod_p(monkeypatch, mod, TP.c5(0.04), TP.dvizh("po"))


def sc_seriya(monkeypatch, mod):
    c = H.zakr_pered(102.0, 101.5, 101.0)
    return vhod_p(monkeypatch, mod, c, TP.seriya(2), o_dnya(c) * 1.05)


def sc_sigma(monkeypatch, mod):
    return vhod_p(monkeypatch, mod, H.zakr_pered(*(TP.C0,) * 6), TP.dvizh("po", 0.0))


def sc_granica(monkeypatch, mod):
    return vhod_p(monkeypatch, mod, TP.c5(0.0), TP.dvizh("po", 0.0))


SC_P = [(sc_r5, True, False), (sc_znak, (True, False), (False, True)), (sc_seriya, True, False), (sc_sigma, True, False), (sc_granica, True, False)]
MUT_P = [
    (sc_r5, "nazad(d.cl, 1) / nazad(d.cl, 1 + x.dnej) - 1.0", "d.cl / nazad(d.cl, x.dnej) - 1.0"),                               # день D в R5
    (sc_znak, '(s * r5 >= prag) if x.znak == "po" else (s * r5 <= -prag)', '(s * r5 >= prag) if x.znak == "protiv" else (s * r5 <= -prag)'),
    (sc_seriya, "vn.okna(r, x.dnej)", "vn.okna(np.r_[r[1:], np.nan], x.dnej)"),                                                  # день D в серии
    (sc_sigma, "OKNO = 20 ", "OKNO = 5 "),                                                                                       # σ по пяти дням
    (sc_granica, "(s * r5 >= prag)", "(s * r5 > prag)"),                                                                         # граница строгая
]


@pytest.mark.parametrize("scenarij,real,_", SC_P, ids=[x[0].__name__ for x in SC_P])
def test_pered_izvestnye_otvety_na_nastoyashchem_kode(monkeypatch, scenarij, real, _):
    assert scenarij(monkeypatch, pered) == real


@pytest.mark.parametrize("scenarij,staroe,novoe", MUT_P, ids=[x[0].__name__ for x in MUT_P])
def test_mutanty_pered(monkeypatch, scenarij, staroe, novoe):
    mut = [m for s, _, m in SC_P if s is scenarij][0]
    assert scenarij(monkeypatch, K.mut(pered, staroe, novoe)) == mut


# ---- zapas_do_celi ----------------------------------------------------------------------------------------------------------------------------------------------------------------
def kopiya(**atr):
    r = K.mut(razryv_otkr, "SILY = (", "SILY = (")
    for k, v in atr.items():
        setattr(r, k, v)
    return r


def est(d, x, e, modul=razryv_otkr):
    return H.H.vhod(H.dd_zapas(**d), H.p_zapas(x), e, modul=modul) is not None


def sc_zapas(modul):
    """(длинная e = 1 при x = 0,75; длинная e = 1 при x = 1,1; короткая e = 0 при x = 0,9; длинная e = 0 при x = 1,1)."""
    return est(TZ.DL, 0.75, 1, modul), est(TZ.DL, 1.1, 1, modul), est(TZ.KR, 0.9, 0, modul), est(TZ.DL, 1.1, 0, modul)


def test_zapas_izvestnyj_otvet_na_nastoyashchem_kode():
    assert sc_zapas(razryv_otkr) == (True, True, True, False)


STR = "zdc.otkryvat(r.zapas_do_celi, vh.o[ie] if pe is None else pe, U, s)"
MUT_Z = [
    (STR, "zdc.otkryvat(r.zapas_do_celi, vh.c[f], U, s)", (False, False, False, False)),                                         # E = закрытие первого бара: при x = 0,75 запас 0,49 %
    (STR, "zdc.otkryvat(r.zapas_do_celi, vh.o[f], U, s)", (True, False, True, False)),                                           # E = открытие дня при следующем баре
]


@pytest.mark.parametrize("staroe,novoe,mut", MUT_Z)
def test_mutanty_zapas_E(staroe, novoe, mut):
    assert sc_zapas(K.mut(razryv_otkr, staroe, novoe)) == mut


@pytest.mark.parametrize("staroe,novoe,mut", [
    ("return s * (U - E) / E * 100.0", "return s * (U - E) / E", (False, False, False, False)),                                  # не в процентах
    ("return s * (U - E) / E * 100.0", "return (U - E) / E * 100.0", (True, True, False, False)),                                 # короткая без знака: запас отрицателен
    ("return s * (U - E) / E * 100.0", "return s * (U - E) * 100.0", (True, True, True, True)),                                   # не от E (от рублей): сделка идёт всегда
])
def test_mutanty_zapas_formula(staroe, novoe, mut):
    assert sc_zapas(kopiya(zdc=K.mut(zapas_do_celi, staroe, novoe))) == mut


def test_mutant_zapas_granica_strogaya():
    m = K.mut(zapas_do_celi, "zapas(E, U, s) >= x", "zapas(E, U, s) > x")
    x = zapas_do_celi.zapas(TZ.DL["o"], TZ.U_DL, 1)
    assert zapas_do_celi.otkryvat(x, TZ.DL["o"], TZ.U_DL, 1) and not m.otkryvat(x, TZ.DL["o"], TZ.U_DL, 1)
