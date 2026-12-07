"""K37, честность: (1) `maks_signalov` — счёт сигналов дня D не зависит от баров чужих бумаг после первого бара дня D и от будущих дней (порча открытия чужой бумаги дня D меняет счёт — контроль значимости);
(2) `otnositelno_indeksa` — сигнал дня D не зависит от баров индекса после первого бара дня D и от будущих дней (порча открытия индекса дня D или закрытия D−1 — меняет); (3) `vhod_limit` — цена заявки
зависит только от C_t и ATR_t (порча O, H, L бара t, всего бара t−1 и ATR других баров не меняет результат; порча C_t и ATR_t — меняет), сигнал не зависит от самого поля; (4) `dop.sobytie` — порча
баров после бара решения сигнал не меняет."""
import numpy as np

import kontr_pr_k28 as K
import kontr_pr_k36 as K36
import kontr_pr_k37 as H
from test_kontr_pr_avtomat import sc
from test_kontr_pr_k37_limit import bary, par
from moex_volatility.kontr.pravila import avtomat, razryv_otkr, signaly, variant, vnutridnevnye as vn

D0 = 70
SIG = {"AFLT": -5.0, "ALRS": 5.0, "HYDR": -5.0, "IRAO": 5.0}


def portit_posle_pervogo_bara(tikery_ne):
    """Порча чужих бумаг: в дне D все бары, кроме первого, и весь день D+1 — цены ×1,3 (разрыв дня D+1 уже не нулевой)."""
    def f(t, dni):
        if t in tikery_ne:
            return dni
        out = [list(d) for d in dni]
        out[6] = [out[6][0]] + [(c * 1.3,) * 4 for (c, *_r) in out[6][1:]]
        out[7] = [(c * 0.7,) * 4 for (c, *_r) in out[7]]
        return out
    return f


def test_chislo_signalov_ne_zavisit_ot_barov_posle_pervogo_bara_dnya_D():
    p = H.variant37({"maks_signalov": 3}).S1
    ist, n = H.istochnik17(SIG)
    ist2, _ = H.istochnik17(SIG, porcha=portit_posle_pervogo_bara({"AFLT"}))
    for i in (ist, ist2):
        den = int(i.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya").t[H.BAR_D] // vn.SUTKI)
        assert razryv_otkr.chislo_signalov(i, p, False, "osnovnaya", None)[den] == 4
    assert H.torgovali(H.sdelki17(ist2, p, ("AFLT",), (0,), n=n)) == []                  # решение по AFLT не изменилось: 4 > 3


def test_kontrol_znachimosti_porcha_otkrytiya_chuzhoj_bumagi_dnya_D_menyaet_schet():
    p = H.variant37({"maks_signalov": 3}).S1
    ist, n = H.istochnik17(SIG, porcha=lambda t, dni: dni if t != "IRAO" else dni[:6] + [K.pl(101.0)] * 2)      # IRAO без разрыва в день D
    assert H.torgovali(H.sdelki17(ist, p, ("AFLT", "ALRS", "HYDR", "IRAO"), (0,), n=n)) == ["AFLT", "ALRS", "HYDR"]


def sluchajnyj_den(seed, n=120, vol=0.03, start=100.0):
    rng = np.random.default_rng(seed)
    zakr = start * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    o = np.r_[zakr[0], zakr[:-1]] * np.exp(rng.normal(0, vol, n))
    return [[(a, max(a, c), min(a, c), c)] + K.pl(c, 11) for a, c in zip(o, zakr)]


def porcha(dni, den_, bary_ot=1, vse_posle=True):
    out = [list(d) for d in dni]
    for i in range(den_, len(out) if vse_posle else den_ + 1):
        for j in range(bary_ot if i == den_ else 0, len(out[i])):
            o, h, l, c = out[i][j]
            out[i][j] = (o * 1.2, h * 1.3, l * 0.8, c * 1.1)
    return out


def signal_otn(dni, ind_dni, sila="z"):
    ist = K.istochnik(dni, ind=K.df_iz(ind_dni))
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    r = razryv_otkr.RazryvOtkr(sila, 8, 1.0, otnositelno_indeksa=True)
    return razryv_otkr.signal(vh, vn.Dni(vh), r, ist.indeks("10m", "osnovnaya", "osnovnaya"))


def test_signal_otnositelnyj_ne_zavisit_ot_indeksa_posle_pervogo_bara_dnya_D():
    dni, ind = sluchajnyj_den(9), sluchajnyj_den(10, vol=0.01, start=1000.0)
    for sila in ("z", "polosa_razryva"):
        dl, kr = signal_otn(dni, ind, sila)
        assert (dl | kr)[:D0].any() and (dl | kr)[D0:].any()
        dl2, kr2 = signal_otn(dni, porcha(ind, D0), sila)
        assert np.array_equal(dl[:D0 + 1], dl2[:D0 + 1]) and np.array_equal(kr[:D0 + 1], kr2[:D0 + 1])


def test_kontrol_znachimosti_porcha_otkrytiya_indeksa_dnya_i_zakrytiya_D_minus_1_menyaet_signal():
    dni, ind = sluchajnyj_den(9), sluchajnyj_den(10, vol=0.01, start=1000.0)
    dl, kr = signal_otn(dni, ind)
    k = next(i for i in range(D0, 110) if (dl | kr)[i])
    menyaet = False
    for f in (1.2, 0.8, 1.05, 0.95):                                                                 # открытие индекса дня k ×f: g^инд другой — сигнал дня k меняется хотя бы при одном f
        i2 = [list(d) for d in ind]
        o, h, l, c = i2[k][0]
        i2[k][0] = (o * f, max(h, o * f), min(l, o * f), c)
        dl2, kr2 = signal_otn(dni, i2)
        menyaet = menyaet or (dl2[k], kr2[k]) != (dl[k], kr[k])
        assert np.array_equal(dl2[:k], dl[:k]) and np.array_equal(kr2[:k], kr[:k])                   # дни раньше не меняются
    assert menyaet
    dl3, kr3 = signal_otn(dni, porcha(ind, k - 1, 0, vse_posle=False))                               # порча дня k−1 индекса (все бары ×1,1…1,3): оценка дня k другая
    assert not (np.array_equal(dl3, dl) and np.array_equal(kr3, kr))
    assert np.array_equal(dl3[:k - 1], dl[:k - 1]) and np.array_equal(kr3[:k - 1], kr[:k - 1])


def test_cena_zayavki_tolko_ot_C_t_i_ATR_t():
    """Сценарий известного ответа (`test_kontr_pr_k37_limit`): вход по Z = C_1 − 0,5·ATR_1 = 99. Порча O, H, L бара сигнала, всего бара 0 и ATR других баров результата не меняет; порча C_1 и ATR_1 — меняет."""
    izm = {2: (100.0, 100.0, 98.5, 99.5), 3: (99.5, 100.5, 99.4, 100.2), 4: (100.2, 100.6, 100.1, 100.5)}
    O, H_, L, C = bary(10, izm)
    a = np.full(10, 2.0)
    osnova = avtomat_rezultat(O, H_, L, C, a)
    assert osnova[3][0, 0] == 2.0 and abs(osnova[3][0, 2] - np.log(100.5 / 99.0)) < 1e-14
    O2, H2, L2, C2, a2 = O.copy(), H_.copy(), L.copy(), C.copy(), a.copy()
    O2[1], H2[1], L2[1] = 105.0, 130.0, 70.0
    O2[0], H2[0], L2[0], C2[0] = 50.0, 60.0, 40.0, 55.0
    a2[[0, 2, 3, 4, 5]] = 7.0
    ser = avtomat_rezultat(O2, H2, L2, C2, a2)
    assert all(np.array_equal(u, v) for u, v in zip(osnova, ser))
    C3 = C.copy()
    C3[1] = 100.4                                                                                    # Z = 99,4: bar 2 (low 98,5) касается, цена входа другая
    assert not np.array_equal(osnova[3], avtomat_rezultat(O, H_, L, C3, a)[3])
    a4 = a.copy()
    a4[1] = 1.0                                                                                      # Z = 99,5: цена входа другая
    assert not np.array_equal(osnova[3], avtomat_rezultat(O, H_, L, C, a4)[3])


def avtomat_rezultat(O, H_, L, C, a):
    s = sc(10, C=C, O=O, H=H_, L=L, A=a, sig={1: 1})
    n = 10
    pos, g, k, tr = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros((n + 2, 4))
    m = avtomat.prognat(*s, 0, n, par(0.5, 1, maxh=2), pos, g, k, tr)
    return pos, g, k, tr[:m]


def test_vhod_limit_ne_menyaet_signal_sig_i_atr():
    def nabor(**kw):
        p = {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": {"srednyaya": {"tip": "net"}, "max_bar": 5}, **kw}
        ist = signaly.Istochnik(lambda tf: {"AFLT": K36.df_bary(K36.bary_t((100.0, 100.0, 90.0, 90.0)))}, lambda tf: None)
        return signaly.gotovit(ist, "AFLT", "S1", variant.iz_slovarya({"id": "t", "S1": p, "S2": p}).S1)
    a, b = nabor(), nabor(vhod_limit={"x": 0.5, "dnej": 2})
    assert a.sig[25] == 1 and np.array_equal(a.sig, b.sig) and np.array_equal(a.atr, b.atr, equal_nan=True)


def test_sobytie_ne_zavisit_ot_barov_posle_bara_resheniya():
    from test_kontr_pr_k37_sobytie import gotov
    osn = gotov(90.0, 29)
    assert int(osn.sig[25]) == 1
    df = K36.df_bary(K36.bary_t((100.0, 100.0, 90.0, 90.0)))
    df.loc[26:, ["open", "high", "low", "close"]] *= 1.3
    dni = [np.datetime64(d, "D") for d in df["datetime"]]
    ist = signaly.Istochnik(lambda tf: {"AFLT": df}, lambda tf: None, {"AFLT": [(dni[28], 1.0)]})
    p = K36.pravilo({"sobytie": {"do": 3, "posle": 2}})
    nab = signaly.gotovit(ist, "AFLT", "S1", p)
    assert np.array_equal(nab.sig[:26], osn.sig[:26])
