"""K54, мутанты: подложенные ошибки в копию модуля (`kontr_pr_k25.mutirovat`); каждый мутант обязан давать результат, отличный от настоящего кода на сценарии с известным ответом (настоящий код — на том же сценарии верный).
`porog_likvid` — 4 мутанта, `polosa_chas` — 8, `polosa_den` — 9. Сети и настоящих данных нет."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k51 as T51
import kontr_pr_k54 as T
import test_kontr_pr_k54_likvid as L
from moex_volatility.kontr.pravila import oborot_rang, polosa_chas, polosa_den, porog_likvid, razryv_otkr, vnutridnevnye as vn
import moex_volatility.kontr.pravila as pkg
from test_kontr_pr_k54_chas import D0, ZIG, dolgaya
from test_kontr_pr_k54_den import DL, KR, PROVAL_98, Z, P, kr, sd

SEEDY = range(6)


# ---- porog_likvid ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
def s_mutantom(monkeypatch, mut):
    monkeypatch.setattr(pkg, "porog_likvid", mut)                       # `storony.signal`, `vnutridnevnye.dopusk` подключают модуль при вызове
    monkeypatch.setattr(razryv_otkr, "pl", mut)                         # `razryv_otkr.chislo_signalov`


def test_mutant_porog_likvid_porogi_likvidnyh_vsem(monkeypatch):
    m = K.mut(porog_likvid, "likvid = vh.kesh(klyuch(o), _net_mery)", "likvid = np.ones(d.n, dtype=bool)")
    assert set(L.torguyut(-1.5, L.P())) == L.TOP8
    s_mutantom(monkeypatch, m)
    assert set(L.torguyut(-1.5, L.P())) == set(L.BUMAGI) != L.TOP8


def test_mutant_porog_likvid_den_D_v_okne_oborota(monkeypatch):
    def obem(t, d, b):
        return L.BAZA(t, d, b) * (1000 if t == "AFLT" and d == 24 else 1)
    m_orn = K.mut(oborot_rang, 'np.searchsorted(dni, sutki, side="left")', 'np.searchsorted(dni, sutki, side="right")')
    assert "AFLT" not in L.torguyut(-1.5, L.P(), obem)
    monkeypatch.setattr(porog_likvid, "orn", m_orn)
    assert "AFLT" in L.torguyut(-1.5, L.P(), obem)


def test_mutant_porog_likvid_dlinnye_i_korotkie_pereputany(monkeypatch):
    m = K.mut(porog_likvid, "a, b = s(o.dlinnye, o.korotkie), s(ps.dlinnye, ps.korotkie)", "a, b = s(o.korotkie, o.dlinnye), s(ps.dlinnye, ps.korotkie)")
    p = L.P(likvid=(1.0, 3.0))
    assert set(L.torguyut(-1.5, p)) == L.TOP8 and L.torguyut(1.5, p) == {}
    s_mutantom(monkeypatch, m)
    assert L.torguyut(-1.5, p) == {} and set(L.torguyut(1.5, p)) == L.TOP8


def test_mutant_porog_likvid_hudshie_vmesto_luchshih(monkeypatch):
    m = K.mut(porog_likvid, "orn.OborotRang(okno=o.okno, luchshie=o.luchshie)", "orn.OborotRang(okno=o.okno, hudshie=o.luchshie)")
    s_mutantom(monkeypatch, m)
    assert set(L.torguyut(-1.5, L.P())) == T51.top(L.BAZA, 5, 8, naibolshie=False) != L.TOP8


# ---- polosa_chas ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def signaly_m(modul, dd, p):
    vh = T.istochnik(dd).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    ch, dl, krr, baza = modul.signal(vh, vn.Dni(vh), p.polosa_chas)
    return {(int(ch.den[j]), int(ch.chas[j])): (1 if dl[j] else -1, float(baza[j])) for j in np.flatnonzero(dl | krr)}


def sverka_chas(modul, sila, kd, kk):
    for seed in SEEDY:
        dni = T.sluchajnye_dni(np.random.default_rng(seed), 25, 0.03)
        p = T.pravila("polosa_chas", T.blok_chas(sila=sila, okno=12, kd=kd, kk=kk, po="18:00"), "S1" if sila == "z" else "S2")
        et = T.etalon_chas(dni, sila, 12, kd, kk, "10:00", "18:00")
        kod = signaly_m(modul, dni, p)
        if set(kod) != set(et) or any(kod[k][0] != et[k][0] for k in kod):
            return False
    return True


P_CHAS = T.pravila("polosa_chas", T.blok_chas(), "S2")


def test_mutant_chas_tekushchij_bar_v_okne():
    m = K.mut(polosa_chas, "sma, sd = shok.okno_stat(ch.c, r.okno)", "sma, sd = shok.okno_stat(np.r_[ch.c[1:], np.nan], r.okno)")
    assert (1, 15) in signaly_m(polosa_chas, [D0, dolgaya()], P_CHAS) and (1, 15) not in signaly_m(m, [D0, dolgaya()], P_CHAS)


def test_mutant_chas_vhod_po_zakrytiyu_signalnogo_bara_pri_sleduyuschem_bare():
    dd = [D0, dolgaya({(6, 0): (91.0, 91.0, 91.0, 91.0)})]                                  # открытие бара после часа — 91, закрытие бара часа — 90
    m = K.mut(polosa_chas, "out.append((ie, vh.o[ie] if e else vh.c[b], ix, px, s))", "out.append((ie, vh.c[b], ix, px, s))")
    assert float(T.sdelki(polosa_chas, dd, P_CHAS, 1)[0][1]) == 91.0 and float(T.sdelki(m, dd, P_CHAS, 1)[0][1]) == 90.0
    assert float(T.sdelki(polosa_chas, dd, P_CHAS, 0)[0][1]) == 90.0


def test_mutant_chas_nepolnyj_chas_daet_signal():
    dd = [D0, T.den_chasov([100, 101, 100, 101, 100, 90, 90, 90, 90], propusk=(910,))]
    m = K.mut(polosa_chas, "self.b = idx[kon][(kon - nach + 1) == 6]", "self.b = idx[kon][(kon - nach + 1) >= 1]")
    assert (1, 15) not in signaly_m(polosa_chas, dd, P_CHAS) and (1, 15) in signaly_m(m, dd, P_CHAS)


def test_mutant_chas_baza_pervogo_chasa_zakrytie_vcherashnego_dnya():
    dd = [T.den_chasov(ZIG, p0=100.0), T.den_chasov([97] * 9, p0=102.0, izm={(0, 0): (97, 97, 97, 97)})]
    p = T.pravila("polosa_chas", T.blok_chas(sila="z"), "S1")
    m = K.mut(polosa_chas, "vh.o[d.nach[ch.den]] if len(ch.den) else np.nan", "vh.c[d.kon[np.maximum(ch.den - 1, 0)]] if len(ch.den) else np.nan")
    assert signaly_m(polosa_chas, dd, p) == {(1, 10): (1, 102.0)} and signaly_m(m, dd, p) != signaly_m(polosa_chas, dd, p)


def test_mutant_chas_maks_signalov_nestrogo():
    from test_kontr_pr_k54_chas import ist2, baru2
    m = K.mut(polosa_chas, "chislo.get(int(vh.t[b]), 0) > r.maks_signalov", "chislo.get(int(vh.t[b]), 0) >= r.maks_signalov")
    p = T.pravila("polosa_chas", T.blok_chas(maks=2), "S2")
    ist = ist2([D0, dolgaya()], [D0, dolgaya()])
    n = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya").n
    ch = polosa_chas.chislo_signalov(ist, p, False, "osnovnaya")
    assert sum(len(a[0]) for a in baru2(ist, p).__getitem__(3)[0].values()) == 2
    x = m.baru(ist2([D0, dolgaya()], [D0, dolgaya()]), "S2", p, (0,), ("AFLT", "ALRS"), K.COMM, 0, False, "osnovnaya", {t: (0, n) for t in ("AFLT", "ALRS")})
    assert sum(len(a[0]) for a in x[3][0].values()) == 0 and ch


def test_mutant_chas_cel_s_bara_vhoda_pri_zakrytii_t():
    dd = [D0, T.den_chasov([100, 101, 100, 101, 100, 90, 90, 90, 90], izm={(5, 5): (90, 96, 90, 90)})]      # high 96 ≥ U в самом баре сигнала (его закрытие 90)
    m = K.mut(polosa_chas, "ro.urovni(vh, ie, l, s, U, None, 1 - e)", "ro.urovni(vh, ie, l, s, U, None, 0)")
    assert [(a, c) for a, _, c, *_ in T.sdelki(polosa_chas, dd, P_CHAS, 0)] == [(91, 55 + 54)]
    assert [(a, c) for a, _, c, *_ in T.sdelki(m, dd, P_CHAS, 0)] == [(91, 91)]


@pytest.mark.parametrize("sila", ["polosa", "z"])
def test_mutant_chas_porogi_storon_pereputany(sila):
    zamena = ("c < sma - ps.dlinnye * sd", "c < sma - ps.korotkie * sd") if False else (("ch.c < sma - ps.dlinnye * sd", "ch.c < sma - ps.korotkie * sd") if sila == "polosa" else ("x <= -ps.dlinnye * sd", "x <= -ps.korotkie * sd"))
    m = K.mut(polosa_chas, *zamena)
    assert sverka_chas(polosa_chas, sila, 1.2, 2.5) and not sverka_chas(m, sila, 1.2, 2.5)


def test_mutant_chas_zapret_korotkih_ne_primenyaetsya():
    m = K.mut(polosa_chas, "kr = kr & zk.maska(vh, d)[ch.den]", "kr = kr & True")
    p = T.pravila("polosa_chas", T.blok_chas(zapret=True), "S2")
    d1 = T.den_chasov([100, 101, 100, 101, 100, 110, 110, 110, 110])
    assert T.sdelki(polosa_chas, [D0, d1], p, 0, start="2022-02-24") == [] and T.sdelki(m, [D0, d1], p, 0, start="2022-02-24") != []


# ---- polosa_den -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def sverka_den(modul, sila, sid, kd, kk):
    for seed in SEEDY:
        cl = list(100.0 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0, 0.01, 60))))
        vh = K.istochnik([K.pl(c) for c in cl]).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
        dl, kr_, _ = modul.signal(vh, vn.Dni(vh), P(sila, sid, okno=8, kd=kd, kk=kk, cel=0.5 if sila == "z" else None).polosa_den)
        et = T.etalon_den(cl, sila, 8, kd, kk)
        if {k: 1 for k in np.flatnonzero(dl)} | {k: -1 for k in np.flatnonzero(kr_)} != {k: v[0] for k, v in et.items()}:
            return False
    return True


def test_mutant_den_den_D_v_okne():
    m = K.mut(polosa_den, "m, sd = vn.polosa(cl, r.okno)\n            return cl", "m, sd = vn.polosa(np.r_[cl[1:], np.nan], r.okno)\n            return cl")
    assert kr(sd(DL, P(), 0)) != [] and sd(DL, P(), 0) and not sverka_den(m, "polosa", "S2", 1.0, 1.0)
    vh = K.istochnik([K.pl(c) for c in DL]).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    assert not m.signal(vh, vn.Dni(vh), P().polosa_den)[0][6] and polosa_den.signal(vh, vn.Dni(vh), P().polosa_den)[0][6]


def test_mutant_den_srednyaya_vyhoda_vklyuchaet_tekushchij_den():
    m = K.mut(polosa_den, "srednyaya = vn.polosa(d.cl, r.okno)[0] if", "srednyaya = vn.polosa(np.r_[d.cl[1:], np.nan], r.okno)[0] if")
    assert kr(sd(PROVAL_98, P(), 0)) == [(83, 90.0, 143, 95.0, 1)]
    assert kr(T_sd(m, PROVAL_98, P(), 0)) == [(83, 90.0, 12 * 7 + 11, 98.2, 1)]


def T_sd(modul, closes, p, e=0):
    vh = K.istochnik([K.pl(c) for c in closes]).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    return modul.sdelki(vh, vn.Dni(vh), (np.ones(vh.n, dtype=bool),) * 2, p, e, 0, None)


def test_mutant_den_vyhod_na_den_ranshe_sroka():
    m = K.mut(polosa_den, "kon = min(k + r.dnej, d.n - 1)", "kon = min(k + r.dnej - 1, d.n - 1)")
    assert kr(sd(DL, P(dnej=2), 0)) == [(83, 90.0, 107, 96.0, 1)] and kr(T_sd(m, DL, P(dnej=2), 0)) == [(83, 90.0, 95, 95.0, 1)]


def test_mutant_den_vhod_sleduyuschij_bar_po_zakrytiyu_D():
    m = K.mut(polosa_den, "pe = vh.c[l] if e == 0 else vh.o[ie]", "pe = vh.c[l]")
    assert kr(sd(DL, P(), 1)) == [(84, 95.0, 119, 97.0, 1)] and kr(T_sd(m, DL, P(), 1))[0][1] == 90.0


def test_mutant_den_zapret_po_dnyu_D_vmesto_dnya_vhoda():
    m = K.mut(polosa_den, "not zm[k + e]", "not zm[k]")
    p = P(zapret=True)
    assert sd(KR, p, 1, start="2022-02-15") == [] and T_sd(m, KR, p, 1) is not None
    vh = K.istochnik([K.pl(c) for c in KR], None, None, "2022-02-15").ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    assert len(m.sdelki(vh, vn.Dni(vh), (np.ones(vh.n, dtype=bool),) * 2, p, 1, 0, None)) == 1


def test_mutant_den_maks_signalov_nestrogo():
    m = K.mut(polosa_den, "chislo.get(int(sut[k]), 0) > r.maks_signalov", "chislo.get(int(sut[k]), 0) >= r.maks_signalov")
    from test_kontr_pr_k54_den import sd2
    p = P(maks=2)
    assert sum(len(a[0]) for a in sd2(DL, DL, p)[3][0].values()) == 2
    ist = K.istochnik([K.pl(c) for c in DL])
    chislo = polosa_den.chislo_signalov(sd2.__globals__["T"].istochnik(None, None, {"AFLT": [], "ALRS": []}) if False else ist, p, False, "osnovnaya")
    assert chislo and max(chislo.values()) == 1                                                       # число бумаг с сигналом в день D (одна бумага в источнике)
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    assert len(m.sdelki(vh, vn.Dni(vh), (np.ones(vh.n, dtype=bool),) * 2, p, 0, 0, {int(vh.t[6 * 12] // vn.SUTKI): 2})) == 0 and len(polosa_den.sdelki(vh, vn.Dni(vh), (np.ones(vh.n, dtype=bool),) * 2, p, 0, 0, {int(vh.t[6 * 12] // vn.SUTKI): 2})) == 1


def test_mutant_den_sigma_bez_koreni_iz_tryoh():
    m = K.mut(polosa_den, "k3 = math.sqrt(3.0)", "k3 = 1.0")
    assert sverka_den(polosa_den, "z", "S1", 1.0, 1.0) and not sverka_den(m, "z", "S1", 1.0, 1.0)


def test_mutant_den_sigma_z_vklyuchaet_dni_posle_D_minus_3():
    m = K.mut(polosa_den, "sd = np.r_[np.nan, np.nan, sd_[:-2]]", "sd = np.r_[np.nan, sd_[:-1]]")
    assert not sverka_den(m, "z", "S1", 1.0, 1.0)


def test_mutant_den_cel_bez_modulya_R3():
    m = K.mut(polosa_den, "r.cel * abs(R3[k])", "r.cel * R3[k]")
    p = P("z", "S1", cel=0.5)
    assert kr(sd(Z, p, 0)) == [(119, 94.0, 143, 97.0, 1)] and kr(T_sd(m, Z, p, 0)) == [(119, 94.0, 131, 95.0, 1)]


def test_mutant_den_signal_poslednego_dnya_bez_sleduyuschego():
    m = K.mut(polosa_den, "or k + 1 >= d.n", "or False")
    cl = DL[:7]
    assert sd(cl, P(), 0) == [] and T_sd(m, cl, P(), 0) != []
