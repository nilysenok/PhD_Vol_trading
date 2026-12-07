"""K37: мутанты полей `razryv_otkr.maks_signalov`, `razryv_otkr.otnositelno_indeksa`, `vhod_limit` (быстрый и медленный автомат), `dop.sobytie` (подмена текста модуля; замена обязана найтись нужное число раз).
Для каждого мутанта сценарий с известным ответом (правильный результат доказан тестами `_maks_signalov.py`, `_otn_indeksa.py`, `_limit.py`, `_sobytie.py`) обязан дать на мутанте ДРУГОЙ результат."""
import math
from pathlib import Path

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k37 as H
import test_kontr_pr_k37_limit as L
import test_kontr_pr_k37_maks_signalov as M
import test_kontr_pr_k37_otn_indeksa as O
from moex_volatility.kontr.pravila import avtomat, avtomat_medl, razryv_indeks, razryv_otkr, sobytie

PAKET = Path(avtomat.__file__).resolve().parent


# ---- maks_signalov ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def sc_maks(modul):
    out = []
    chetyre = {"AFLT": M.LONG, "ALRS": M.SHORT, "HYDR": M.LONG, "IRAO": M.SHORT}
    for sig, m, kw in ((chetyre, 3, {}), (chetyre, 4, {}), ({"AFLT": M.LONG, "ALRS": M.SHORT}, 2, {}), ({"AFLT": M.LONG, "ALRS": M.SHORT, "HYDR": M.LONG}, 2, {}),
                       (chetyre, 2, {"napravleniya": "dlinnye"}), (chetyre, 1, {"napravleniya": "dlinnye"})):
        ist, n = H.istochnik17(sig)
        p = H.variant37({"maks_signalov": m}, **kw).S1
        sd = H.sdelki17(ist, p, modul=modul, n=n)
        out.append((H.torgovali(sd, 0), H.torgovali(sd, 1)))
    return out


MUTANTY_MAKS = {
    "granica_strogaya": ("chislo.get(int(x), 0) <= r.maks_signalov", "chislo.get(int(x), 0) < r.maks_signalov"),
    "schet_tolko_dlinnyh": ("(dl | (kr & (p.napravleniya != \"dlinnye\")))", "dl"),
    "schet_korotkih_pri_dlinnyh": ("(dl | (kr & (p.napravleniya != \"dlinnye\")))", "(dl | kr)"),
    "korotkie_torguyut_pri_perepolnenii": ("dl, kr = dl & ok, kr & ok", "dl, kr = dl & ok, kr"),
    "dlinnye_torguyut_pri_perepolnenii": ("dl, kr = dl & ok, kr & ok", "dl, kr = dl, kr & ok"),
}


@pytest.mark.parametrize("imya", sorted(MUTANTY_MAKS))
def test_mutant_maks_signalov_pojman(imya):
    pravil = sc_maks(razryv_otkr)
    assert any(x[0] for x in pravil) and any(not x[0] for x in pravil)                        # сценарий содержательный: есть и дни с торговлей, и без
    assert sc_maks(H.mut(razryv_otkr, *MUTANTY_MAKS[imya])) != pravil


# ---- otnositelno_indeksa ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
IND_PROTIV = [1000.0 * 100.0 / c for c in K.ISTORIYA]                  # доходности индекса — зеркало доходностей бумаги: σ относительных доходностей вдвое больше σ цены


def sc_otn(modul_otkr):
    ist_data = [(-0.03, 0.0), (-0.03, -0.03), (0.01, 0.05), (-0.01, 0.03), (0.01, -0.03), (-0.01, -0.05), (0.03, 0.0), (-0.03, 0.03)]
    out = []
    for g, gi in ist_data:
        ist, n = H.istochnik17({"AFLT": g / H.SIGMA}, ind=H.indeks_gi(gi), tikery=("AFLT",))
        out.append(H.sdelki17(ist, H.variant37(O.OTN).S1, ("AFLT",), (0,), modul=modul_otkr, n=n)[0]["AFLT"].tolist())
    ist, n = H.istochnik17({"AFLT": -0.03 / H.SIGMA}, ind=K.indeks_df(8, close=IND_PROTIV + [IND_PROTIV[5]] * 2), tikery=("AFLT",))
    out.append(H.sdelki17(ist, H.variant37(O.OTN).S1, ("AFLT",), (0,), modul=modul_otkr, n=n)[0]["AFLT"].tolist())      # σ по относительным: z = −1,4 — сигнала нет
    return out


def s_ri_mutantom(staroe, novoe):
    """Копия `razryv_otkr`, которая ходит в мутантную копию `razryv_indeks`."""
    m = H.mut(razryv_otkr, "from .shirota import BUMAGI", "from .shirota import BUMAGI")
    m.ri = H.mut(razryv_indeks, staroe, novoe)
    return m


MUTANTY_OTN = {
    "znak_ne_proveryaetsya": lambda: H.mut(razryv_otkr, "sog = ~(g * (g - gi) < 0)", "sog = True"),
    "gi_so_znakom_plyus": lambda: H.mut(razryv_otkr, "        g = g - gi\n", "        g = g + gi\n"),
    "sigma_po_cene_a_ne_otnositelnym": lambda: H.mut(razryv_otkr, "ri.sigma_ryada(rd, r.okno)", "vn.sigma_dnej(d.cl, r.okno)"),
    "zakrytie_dnya_D_vmesto_D_minus_1": lambda: s_ri_mutantom("np.log(pervyj[1:] / cl_i[:-1])", "np.log(pervyj[1:] / cl_i[1:])"),
    "pervyj_bar_ne_sverennyj_po_vremeni": lambda: s_ri_mutantom("est & (ind.t[di.nach[j]] == vh.t[d.nach])", "est"),
}


@pytest.mark.parametrize("imya", sorted(MUTANTY_OTN))
def test_mutant_otnositelno_indeksa_pojman(imya):
    pravil = sc_otn(razryv_otkr)
    assert [len(x) for x in pravil] == [1, 0, 0, 1, 1, 0, 1, 1, 0]
    if imya == "pervyj_bar_ne_sverennyj_po_vremeni":                                                         # нужен индекс без первого бара дня D: одно «нет совпадения начала»
        ist, n = H.istochnik17({"AFLT": -0.03 / H.SIGMA}, ind=H.bez_pervogo_bara(H.indeks_gi(0.0), 6), tikery=("AFLT",))
        mut = MUTANTY_OTN[imya]()
        assert len(H.sdelki17(ist, H.variant37(O.OTN).S1, ("AFLT",), (0,), modul=razryv_otkr, n=n)[0]["AFLT"]) == 0
        assert len(H.sdelki17(ist, H.variant37(O.OTN).S1, ("AFLT",), (0,), modul=mut, n=n)[0]["AFLT"]) == 1
    else:
        assert sc_otn(MUTANTY_OTN[imya]()) != pravil


# ---- vhod_limit ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def kopiya(fajl, zameny):
    """Исходник модуля автомата с заменами [(было, стало, сколько раз)]; numba без кэша. Возвращает пространство имён."""
    src = (PAKET / fajl).read_text(encoding="utf-8").replace("cache=True", "cache=False")
    for staroe, novoe, raz in zameny:
        assert src.count(staroe) == raz, (staroe, src.count(staroe))
        src = src.replace(staroe, novoe)
    ns = {}
    exec(compile(src, f"<mutant:{fajl}>", "exec"), ns)
    return ns


def bystryj(ns):
    def f(s, a, b, p):
        n = len(s[3])
        pos, g, k, tr = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros((n + 2, 4))
        m = ns["prognat"](*s, a, b, p, pos, g, k, tr)
        return pos, g, k, tr[:m]
    return f


def medlennyj(ns):
    return lambda s, a, b, p: ns["prognat_medlenno"](*s, a, b, p)


def stsenarii_limita():
    """[(сценарий, параметры)] с известными ответами `_limit.py`."""
    A = {2: (100.0, 100.0, 98.5, 99.5), 3: (99.5, 100.5, 99.4, 100.2), 4: (100.2, 100.6, 100.1, 100.5)}
    return [
        (L.scen(A), L.par(0.5, 1, maxh=2)),                                                                                             # касание, max_bar с бара исполнения
        (L.scen({2: (98.0, 98.5, 97.5, 98.4), 3: (98.4, 99.0, 98.0, 98.8)}), L.par(0.5, 1, maxh=1)),                                    # открытие за заявкой
        (L.scen({2: (100.0, 100.0, 99.0, 100.0)}), L.par(0.5, 1, maxh=1)),                                                              # low = Z — касание
        (L.scen({2: (100.0, 100.5, 99.5, 100.0), 3: (100.0, 100.5, 99.2, 100.0), 4: (100.0, 100.0, 98.9, 99.0)}), L.par(0.5, 2, maxh=1)),  # dnej = 2: нет сделки
        (L.scen({2: (100.0, 100.5, 99.5, 100.0), 3: (100.0, 100.5, 99.2, 100.0), 4: (100.0, 100.0, 98.9, 99.0)}), L.par(0.5, 3, maxh=1)),  # dnej = 3: граница включена
        (L.scen({2: (100.0, 101.5, 100.0, 100.5), 3: (100.5, 100.6, 99.5, 99.8)}, sig={1: -1}), L.par(0.5, 1, maxh=1)),                 # короткая: касание
        (L.scen({2: (102.0, 102.5, 101.5, 101.8), 3: (101.8, 101.9, 101.0, 101.2)}, sig={1: -1}), L.par(0.5, 1, maxh=1)),               # короткая: открытие за заявкой
        (L.scen({2: (100.0, 100.0, 90.0, 99.0), 3: (99.0, 99.0, 96.0, 97.0)}, vyh=[2]), L.par(0.5, 1, sl=1.0)),                         # бар исполнения: стопа нет
        (L.scen({2: (100.0, 100.0, 98.0, 99.0), 3: (99.0, 99.2, 98.5, 99.0)}, vyh=[2, 3]), L.par(0.5, 1)),                              # бар исполнения: vyh не работает
        (L.scen({2: (100.0, 100.0, 99.5, 100.0), 3: (100.0, 100.0, 98.0, 100.0), 4: (100.0, 100.0, 98.5, 99.5)}, sig={1: 1, 2: 1, 3: 1}), L.par(0.5, 1, maxh=1)),  # заявка стоит
        (L.scen({2: (100.0, 100.0, 99.5, 100.0), 3: (100.0, 100.0, 98.0, 100.0), 4: (100.0, 100.0, 98.5, 99.5)}, sig={1: 1, 3: 1}), L.par(0.5, 1, maxh=1)),
        (L.scen(A), L.par(0.5, 1, e=1, maxh=2)),
    ]


def itogi(f):
    return [[x.tolist() for x in f(s, 0, 10, p)] for s, p in stsenarii_limita()]


MUTANTY_BYSTRYJ = {
    "znak_zayavki": ("avtomat.py", [("lz = C[t] - ld * lim_x * A[t]", "lz = C[t] + ld * lim_x * A[t]", 2)]),
    "cena_vsegda_zayavki": ("avtomat.py", [("pr = min(lz, O[t]) if ld > 0 else max(lz, O[t])", "pr = lz", 1)]),
    "vyhod_na_bare_ispolneniya": ("avtomat.py", [("if p != 0.0 and not fill:", "if p != 0.0:", 2)]),
    "lishnij_bar_zayavki": ("avtomat.py", [("lleft = lim_n\n", "lleft = lim_n + 1\n", 2)]),
    "novaya_zayavka_poka_stoit": ("avtomat.py", [("ok_atr and not stoyala:", "ok_atr:", 1), ("                        if not stoyala:\n", "                        if True:\n", 1)]),
    "kasanie_strogoe": ("avtomat.py", [("kosn = L[t] <= lz", "kosn = L[t] < lz", 1)]),
}
MUTANTY_MEDLENNYJ = {
    "znak_zayavki": ("avtomat_medl.py", [("c - int(napr) * self.lx * atr", "c + int(napr) * self.lx * atr", 1)]),
    "cena_vsegda_zayavki": ("avtomat_medl.py", [("tsena = min(z, o) if napr > 0 else max(z, o)", "tsena = z", 1)]),
    "vnutribar_na_bare_ispolneniya": ("avtomat_medl.py", [("if s.p != 0.0 and not ispolnena:", "if s.p != 0.0:", 1)]),
    "vyhod_po_signalu_na_bare_ispolneniya": ("avtomat_medl.py", [("False if ispolnena else s.hochet_vyjti", "s.hochet_vyjti", 1)]),
    "lishnij_bar_zayavki": ("avtomat_medl.py", [("self.zayavka[2] = ostalos - 1", "self.zayavka[2] = ostalos - 1 + (1 if ostalos == self.ln else 0)", 1)]),
    "kasanie_strogoe": ("avtomat_medl.py", [("if (l <= z) if napr > 0 else (h >= z):", "if (l < z) if napr > 0 else (h >= z):", 1)]),
    "novaya_zayavka_poka_stoit": ("avtomat_medl.py", [("                    if not stoyala:\n", "                    if True:\n", 2)]),
}


def test_pravilnye_realizacii_dayut_odin_otvet_i_nepustoj():
    a = itogi(bystryj(kopiya("avtomat.py", [])))
    b = itogi(medlennyj(kopiya("avtomat_medl.py", [])))
    assert a == b and sum(len(x[3]) for x in a) >= 9 and any(len(x[3]) == 0 for x in a)


@pytest.mark.parametrize("imya", sorted(MUTANTY_BYSTRYJ))
def test_mutant_vhod_limit_pojman_v_bystrom(imya):
    pravil = itogi(bystryj(kopiya("avtomat.py", [])))
    fajl, zameny = MUTANTY_BYSTRYJ[imya]
    assert itogi(bystryj(kopiya(fajl, zameny))) != pravil


@pytest.mark.parametrize("imya", sorted(MUTANTY_MEDLENNYJ))
def test_mutant_vhod_limit_pojman_v_medlennom(imya):
    pravil = itogi(medlennyj(kopiya("avtomat_medl.py", [])))
    fajl, zameny = MUTANTY_MEDLENNYJ[imya]
    assert itogi(medlennyj(kopiya(fajl, zameny))) != pravil


# ---- dop.sobytie -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class _Ist:
    def __init__(self, sob):
        self._s = sob

    def sobytiya(self, tiker):
        return self._s


class _Sg:
    def __init__(self, dni):
        self.t = np.asarray(dni, dtype="datetime64[D]").astype("datetime64[ns]")


def sc_sobytie(modul):
    dni = np.array([np.datetime64("2020-01-01", "D") + i for i in range(12)])
    sob = [(dni[3], 1.0), (dni[9], 1.0)]
    out = []
    for do, posle in ((2, 1), (0, 0), (1, 3), (3, 0)):
        o = modul.Sobytie(do, posle)
        out.append(modul.okno(dni, sob, o).tolist())
        out.append(modul.okno(dni, [(np.datetime64("2019-12-01", "D"), 1.0)], o).tolist())             # отсечка до ряда
        out.append(modul.okno(dni, [(dni[11], 1.0)], o).tolist())                                      # отсечка на последнем баре ряда — бар отсечки отсутствует (g = n)
        long_, short_ = modul.uslovie(_Ist(sob), _Sg(dni), "AFLT", o)
        out.append((long_.tolist(), short_.tolist()))
    return out


MUTANTY_SOBYTIE = {
    "konec_okna_isklyuchen": ("g + o.posle + 1", "g + o.posle"),
    "nachalo_okna_sdvinuto": ("max(0, g - o.do)", "max(0, g - o.do + 1)"),
    "otsechka_do_ryada_ispolzuetsya": ("0 < g < n", "0 <= g < n"),
    "korotkaya_ne_zakryvaetsya": ("return ~zakryt, ~zakryt", "return ~zakryt, np.ones_like(zakryt)"),
}


@pytest.mark.parametrize("imya", sorted(MUTANTY_SOBYTIE))
def test_mutant_sobytie_pojman(imya):
    pravil = sc_sobytie(sobytie)
    assert any(any(x) for x in pravil[0::4]) and not all(all(x) for x in pravil[0::4])
    assert sc_sobytie(H.mut(sobytie, *MUTANTY_SOBYTIE[imya])) != pravil


def test_chislo_mutantov_ne_menshe_dvuh_na_pole():
    assert len(MUTANTY_MAKS) >= 2 and len(MUTANTY_OTN) >= 2 and len(MUTANTY_BYSTRYJ) >= 2 and len(MUTANTY_MEDLENNYJ) >= 2 and len(MUTANTY_SOBYTIE) >= 2
