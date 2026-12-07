"""K39: мутанты полей `ves.mnozhitel` и `impuls.maks_signalov` (подмена текста модуля; замена обязана найтись ровно один раз). Для каждого мутанта сценарий с известным ответом
(правильный результат доказан тестами `_ves.py`, `_impuls.py`) обязан дать на мутанте ДРУГОЙ результат; на настоящем модуле сценарий даёт ожидаемое."""
import dataclasses

import numpy as np
import pytest

import kontr_pr_k39 as T
import test_kontr_pr_k39_impuls as TI
import test_kontr_pr_k39_ves as TV
from kontr_pr_k25 import mutirovat
from moex_volatility.kontr.pravila import impuls, variant, ves

LONGI = {"VTBR": T.LONG, "TATN": T.SHORT, "SBER": T.LONG, "RTKM": T.SHORT}       # четыре сигнала у последних бумаг порядка 17


# ---- impuls.maks_signalov ----------------------------------------------------------------------------------------------------------------------------------------------------------------
def sc_impuls(modul):
    out = []
    for sig, m, kw in ((TI.CHETYRE, 3, {}), (TI.CHETYRE, 4, {}), (dict(list(TI.CHETYRE.items())[:3]), 3, {}), (LONGI, 3, {}), (TI.CHETYRE, 2, {"napravleniya": "dlinnye"}),
                       (TI.CHETYRE, 1, {"napravleniya": "dlinnye"})):
        ist, n = T.istochnik_i(sig)
        sd = T.sdelki_i(ist, T.variant_i(m, **kw), n, modul=modul)
        out.append((T.torgovali(sd, 0), T.torgovali(sd, 1)))
    return out


MUTANTY_I = {
    "granica_strogaya": ("chislo.get(int(x), 0) <= r.maks_signalov", "chislo.get(int(x), 0) < r.maks_signalov"),
    "schet_tolko_dlinnyh": ("dl | (kr & (p.napravleniya != \"dlinnye\"))", "dl"),
    "schet_korotkih_pri_dlinnyh": ("dl | (kr & (p.napravleniya != \"dlinnye\"))", "dl | kr"),
    "schet_tolko_pervyh_bumag": ("(b for b in ro.BUMAGI if b in est)", "(b for b in ro.BUMAGI[:3] if b in est)"),
    "korotkie_torguyut_pri_perepolnenii": ("dl, kr = dl & ok, kr & ok", "dl, kr = dl & ok, kr"),
    "dlinnye_torguyut_pri_perepolnenii": ("dl, kr = dl & ok, kr & ok", "dl, kr = dl, kr & ok"),
}


def test_scenarij_impuls_na_nastoyashchem_module():
    assert sc_impuls(impuls) == [([], []), (["AFLT", "ALRS", "HYDR", "IRAO"],) * 2, (["AFLT", "ALRS", "HYDR"],) * 2, ([], []), (["AFLT", "HYDR"],) * 2, ([], [])]


@pytest.mark.parametrize("imya", sorted(MUTANTY_I))
def test_mutant_impuls_maks_signalov_lovitsya(imya):
    staroe, novoe = MUTANTY_I[imya]
    assert sc_impuls(mutirovat(impuls, staroe, novoe)) != sc_impuls(impuls), imya


# ---- ves.mnozhitel -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def sc_ves(modul, m=3.4):
    """Умножение `ves` из модуля modul на рядах без `ves`: суммы позиций, дохода, комиссии и столбцов сделок (исполнение 0) и индекс баров входа."""
    ist, _ = TV.sc(None)
    x = T.ryady(ist, T.variant_ves(None))
    p = T.variant_ves(m)
    pos, gro, kom, sdel = modul.umnozhit(x, p)
    a = np.vstack([s[0] for s in sdel[0].values() if len(s[0])])
    return [round(float(sum(v.sum() for v in y[0].values())), 12) for y in (pos, gro, kom)] + [round(float(a[:, i].sum()), 12) for i in range(4)]


MUTANTY_V = {
    "komissiya_sdelki_ne_umnozhaetsya": ("np.array([1.0, 1.0, m, m])", "np.array([1.0, 1.0, m, 1.0])"),
    "dohod_sdelki_ne_umnozhaetsya": ("np.array([1.0, 1.0, m, m])", "np.array([1.0, 1.0, 1.0, m])"),
    "bar_vhoda_umnozhaetsya": ("np.array([1.0, 1.0, m, m])", "np.array([m, 1.0, m, m])"),
    "pozicii_ne_umnozhayutsya": ("{e: {t: m * a for t, a in d.items()} for e, d in y.items()} for y in (pos, gro, kom)",
                                 "{e: {t: (a if y is pos else m * a) for t, a in d.items()} for e, d in y.items()} for y in (pos, gro, kom)"),
    "komissiya_ne_umnozhaetsya": ("{e: {t: m * a for t, a in d.items()} for e, d in y.items()} for y in (pos, gro, kom)",
                                 "{e: {t: (a if y is kom else m * a) for t, a in d.items()} for e, d in y.items()} for y in (pos, gro, kom)"),
    "umnozhenie_na_m_minus_1": ("m = p.ves.mnozhitel\n", "m = p.ves.mnozhitel - 1.0\n"),
}


def test_scenarij_ves_na_nastoyashchem_module():
    s0 = sc_ves(ves, 1.0000001)                                  # m ≈ 1 — суммы прежние
    s = sc_ves(ves)
    assert s[:3] == pytest.approx([3.4 * x for x in s0[:3]], rel=1e-6) and s[2] > 0 and s[3:5] == s0[3:5] and s[5:7] == pytest.approx([3.4 * x for x in s0[5:7]], rel=1e-6)


@pytest.mark.parametrize("imya", sorted(MUTANTY_V))
def test_mutant_ves_umnozhenie_lovitsya(imya):
    staroe, novoe = MUTANTY_V[imya]
    assert sc_ves(mutirovat(ves, staroe, novoe)) != sc_ves(ves), imya


def sc_oshibki(modul):
    """Какие из случаев вызывают ошибку загрузки `ves`: (3,5 · 5 > 17), (3,4 · 5 = 17), (нет maks_signalov), (mnozhitel = 1)."""
    baza = T.variant_ves(3.4, 5)
    bez = dataclasses.replace(baza, razryv_otkr=dataclasses.replace(baza.razryv_otkr, maks_signalov=None))
    out = []
    for p in (dataclasses.replace(baza, ves=type(baza.ves)(3.5)), baza, bez, dataclasses.replace(baza, ves=type(baza.ves)(1.0))):
        try:
            modul.proverit(p, "S1", variant._v)
            out.append(False)
        except variant.VariantOshibka:
            out.append(True)
    return out


MUTANTY_O = {
    "bez_granicy_17": ("r.mnozhitel * m <= RUKAVOV * (1 + 1e-12)", "r.mnozhitel * m <= 2 * RUKAVOV"),
    "granica_17_strogaya": ("r.mnozhitel * m <= RUKAVOV * (1 + 1e-12)", "r.mnozhitel * m < RUKAVOV"),
    "bez_maks_signalov_razresheno": ("v(m is not None,", "v(True,"),
    "mnozhitel_1_razresheno": ("r.mnozhitel > 1,", "r.mnozhitel >= 1,"),
}


def test_oshibki_na_nastoyashchem_module():
    assert sc_oshibki(ves) == [True, False, True, True]


@pytest.mark.parametrize("imya", sorted(MUTANTY_O))
def test_mutant_oshibok_ves_lovitsya(imya):
    staroe, novoe = MUTANTY_O[imya]
    assert sc_oshibki(mutirovat(ves, staroe, novoe)) != sc_oshibki(ves), imya
