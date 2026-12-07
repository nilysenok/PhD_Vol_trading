"""K38, поле `razryv_otkr.otn_10`: известные ответы — разрыв бумаги 3 % при индексе 3 % — сигнала нет, при индексе 0 % — есть; нет бара 10:00 у бумаги или индекса — нет; уровень U = P·exp(−cel·g^отн)
с бара после бара входа; вход «следующий бар» — бар после 10:00; S1 (`z`) и S2 (`polosa_razryva`); `maks_signalov` по сигналам этого же правила. День D = 6 (бар 10:00 — 73), история — `kontr_pr_k38`."""
import math

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k37 as H
import kontr_pr_k38 as T
from moex_volatility.kontr.pravila import razryv_indeks, razryv_otkr, signaly, vnutridnevnye as vn


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("znak", [-1.0, 1.0])
def test_razryv_3_i_3_signala_net_indeksa_0_signal_est(e, znak):
    g = 0.03 * znak
    assert len(T.sd10(g, g, e=e)) == 0                                                         # g^отн = 0
    tr = T.sd10(g, 0.0, e=e)                                                                    # g^отн = g: z = ±2,7 > 1,5
    assert tr[:, 0].tolist() == [float(T.BAR_D + T.B10 + e)] and tr[:, 1].tolist() == [-znak]  # разрыв вниз — длинная; вход: бар 10:00 либо следующий за ним
    assert len(T.sd10(g, 0.0, blok={}, e=e)) == 0                                               # контроль: разрыв на баре 10:00, а не на первом баре — прежний блок сигнала не видит


def test_vhod_tolko_v_dne_D_i_odna_sdelka_v_den():
    ist, n = T.ist_otn(-0.03, 0.0, hvost=3)
    tr = H.sdelki17(ist, T.variant38(T.OTN).S1, ("AFLT",), n=n)[0]["AFLT"]
    assert tr[:, 0].tolist() == [float(T.BAR_D + T.B10)]


@pytest.mark.parametrize("portit", ["bumaga", "indeks", "oba"])
def test_net_bara_10_00_signala_net(portit):
    ub = lambda df: T.df_bez_bara(df, 6, 600)
    ist, n = T.ist_otn(-0.03, 0.0, df_b=ub if portit in ("bumaga", "oba") else None, df_i=ub if portit in ("indeks", "oba") else None)
    assert len(H.sdelki17(ist, T.variant38(T.OTN).S1, ("AFLT",), n=n)[0]["AFLT"]) == 0
    ist, n = T.ist_otn(-0.03, 0.0)
    assert len(H.sdelki17(ist, T.variant38(T.OTN).S1, ("AFLT",), n=n)[0]["AFLT"]) == 1          # контроль: целые ряды — сигнал есть


def test_net_dnya_indeksa_signala_net():
    ist, n = T.ist_otn(-0.03, 0.0, df_i=lambda df: df[df["datetime"].dt.date != K.daty(7)[6].date()].reset_index(drop=True))
    assert len(H.sdelki17(ist, T.variant38(T.OTN).S1, ("AFLT",), n=n)[0]["AFLT"]) == 0


def test_g_otn_formula_predydushchij_den_indeksa():
    """g^отн = ln(P / C(D−1)) − ln(I / C^инд(D−1)); C^инд(D−1) — закрытие предыдущего дня индекса. Нет дня 5 у индекса — берётся закрытие дня 4. Прошлые g^отн совпадают с относительными доходностями."""
    gi_h = [1000.0, 1000.0, 1000.0, 1000.0, 1010.0, 1020.0]
    i_d = 1020.0 * math.exp(0.02)
    p = C = 101.0 * math.exp(-0.04)
    dni = T.dni_otn(-0.04)
    ind_dni = [K.pl(x) for x in gi_h] + [[(1020.0,) * 4] + [(i_d,) * 4] * 11] + [K.pl(i_d)]
    for bez5 in (False, True):
        idf = K.df_iz(ind_dni)
        if bez5:
            idf = idf[idf["datetime"].dt.date != K.daty(6)[5].date()].reset_index(drop=True)
        ist = signaly.Istochnik(lambda tf: {"AFLT": K.df_iz(dni)}, lambda tf: idf, None)
        vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
        d = vn.Dni(vh)
        b, g, rd = razryv_indeks.razryv_10(vh, d, ist.indeks("10m", "osnovnaya", "osnovnaya"))
        assert b[6] == T.BAR_D + T.B10 and b[1] == 12 + T.B10
        assert g[6] == pytest.approx(math.log(p / 101.0) - math.log(i_d / (1010.0 if bez5 else 1020.0)), abs=1e-15)
        if not bez5:
            assert g[1:6].tolist() == pytest.approx(rd[1:6].tolist(), abs=1e-12)             # у прошлых дней бар 10:00 стоит на уровне закрытия дня
        assert np.isnan(g[0])


def test_uroven_celi_ot_P_s_bara_posle_vhoda():
    """g = −3 %, g^инд = 0, cel 0,5: U = P·e^{0,015} (не P + 0,5·(C(D−1) − P) прежнего блока: на высоте между ними сделка не закрывается по уровню). Проверка с бара после бара входа."""
    g, P = -0.03, 101.0 * math.exp(-0.03)
    U = P * math.exp(0.015)
    blok = {**T.OTN, "cel": 0.5}
    plain = lambda *bary: [(101.0,) * 4] + [(P,) * 4] + list(bary) + [(P,) * 4] * (10 - len(bary))
    hi = lambda h, o=P: (o, h, o, o)
    for e, bary, ozid in [
        (0, plain(hi(U * 1.0001)), 0.015),                                                      # бар 2 касается U: выход по U (вход на баре 1)
        (1, plain(hi(U * 1.0001)), 0.0),                                                        # вход на баре 2: его касание не считается, выход по закрытию дня (цена P)
        (0, plain(*[(P,) * 4] * 1, hi(U * 1.0001)), 0.015), (1, plain((P,) * 4, hi(U * 1.0001)), 0.015),
        (0, plain(hi(P * 1.0152)), 0.015),                                                      # выше U = 1,015113·P, ниже уровня прежнего блока (1,015228·P): по правилу `otn_10` выход по U
        (0, plain((P,) * 4, (U * 1.002, U * 1.002, U * 1.002, U * 1.002)), 0.015 + math.log(1.002)),     # бар открылся выше U: выход по открытию
    ]:
        ist, n = T.ist_otn(g, 0.0, bary=bary)
        tr = H.sdelki17(ist, T.variant38(blok).S1, ("AFLT",), n=n)[e]["AFLT"]
        assert len(tr) == 1 and tr[0, 2] == pytest.approx(ozid, abs=1e-12), (e, ozid, tr)
    bary = [(101.0,) * 4, (P, U * 1.01, P, P)] + [(P,) * 4] * 10                                 # касание на баре входа (e = 0): не выход
    ist, n = T.ist_otn(g, 0.0, bary=bary)
    assert H.sdelki17(ist, T.variant38(blok).S1, ("AFLT",), n=n)[0]["AFLT"][0, 2] == pytest.approx(0.0, abs=1e-12)


def test_uroven_korotkoj():
    g, P = 0.03, 101.0 * math.exp(0.03)
    U = P * math.exp(-0.015)
    bary = [(101.0,) * 4, (P,) * 4, (P, P, U * 0.9999, P)] + [(P,) * 4] * 9
    ist, n = T.ist_otn(g, 0.0, bary=bary)
    tr = H.sdelki17(ist, T.variant38({**T.OTN, "cel": 0.5}).S1, ("AFLT",), n=n)[0]["AFLT"]
    assert tr[0, 1] == -1.0 and tr[0, 2] == pytest.approx(-math.log(U / P), abs=1e-12)


@pytest.mark.parametrize("e", [0, 1])
def test_cena_vhoda_zakrytie_t_ili_sleduyushchij_bar(e):
    """Бар 2 открывается на 0,2 % выше P и дальше стоит там: «закрытие t» — вход по P (gross = +0,2 % до закрытия дня), «следующий бар» — по открытию бара 2 (gross 0)."""
    P = 101.0 * math.exp(-0.03)
    P2 = P * 1.002
    bary = [(101.0,) * 4, (P,) * 4] + [(P2,) * 4] * 10
    ist, n = T.ist_otn(-0.03, 0.0, bary=bary)
    tr = H.sdelki17(ist, T.variant38(T.OTN).S1, ("AFLT",), n=n)[e]["AFLT"]
    assert tr[0, 2] == pytest.approx(math.log(P2 / P) if e == 0 else 0.0, abs=1e-12)


def _dni_s2(g_d):
    """S2: история g = (·, 0,02, 0, 0,02, 0, 0,01), день D с g_d; бар 10:00 — первый бар дня на новом уровне (бар 0 — на закрытии предыдущего дня)."""
    c, dni = [100.0], [K.pl(100.0)]
    for g in (0.02, 0.0, 0.02, 0.0, 0.01, g_d, 0.0):
        c.append(c[-1] * math.exp(g))
        dni.append([(c[-2],) * 4] + [(c[-1],) * 4] * 11)
    return dni


@pytest.mark.parametrize("e", [0, 1])
def test_polosa_razryva_otn_10_S2(e):
    """M = 1 %, S = 1 % по пяти прошлым g^отн, порог k = 2: длинная при g^отн ≤ −1 %. Разрыв −6 % при индексе −6 % — нет; при 0 % — есть; без `otn_10` индекс не учитывается."""
    blok = {"porog": 2.0, "otn_10": True}
    for gi, est in ((-0.06, 0), (0.0, 1), (-0.04, 1), (0.04, 1)):
        i_d = 1000.0 * math.exp(gi)
        idf = K.df_iz([K.pl(1000.0)] * 6 + [[(1000.0,) * 4] + [(i_d,) * 4] * 11] + [K.pl(i_d)])
        dfb = K.df_iz(_dni_s2(-0.06))
        ist = signaly.Istochnik(lambda tf: {"AFLT": dfb}, lambda tf: idf, None)
        tr = H.sdelki17(ist, T.variant38(blok).S2, ("AFLT",), n=len(dfb))[e]["AFLT"]
        assert len(tr) == est, gi
        if est:
            assert tr[0, 0] == T.BAR_D + 1 + e and tr[0, 1] == 1.0


def test_maks_signalov_po_signalam_otn_10():
    """4 бумаги из 17 с сигналом `otn_10`: при m = 3 сделок нет, при m = 4 — у всех четырёх."""
    sig = ("AFLT", "LKOH", "SBER", "TATN")
    dfs = {t: K.df_iz(T.dni_otn(-0.03 if t in sig else 0.0)) for t in T.BUMAGI}
    idf = K.df_iz(T.ind_otn(0.0))
    ist = signaly.Istochnik(lambda tf: dfs, lambda tf: idf, None)
    n = len(dfs["AFLT"])
    for m, ozid in ((3, []), (4, sorted(sig))):
        sd = H.sdelki17(ist, T.variant38({**T.OTN, "maks_signalov": m}).S1, T.BUMAGI, n=n)[0]
        assert sorted(t for t, a in sd.items() if len(a)) == ozid, m


def test_bez_ryada_indeksa_oshibka_i_null_prezhnee():
    ist, n = T.ist_otn(-0.03, 0.0)
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    with pytest.raises(ValueError, match="индекса"):
        razryv_otkr.signal(vh, vn.Dni(vh), razryv_otkr.RazryvOtkr("z", 5, 1.5, otn_10=True))
    assert np.isnan(razryv_indeks.razryv_10(vh, vn.Dni(vh), None)[1]).all()
    a = H.sdelki17(ist, T.variant38({}).S1, ("AFLT",), n=n)
    b = H.sdelki17(ist, T.variant38({"otn_10": None}).S1, ("AFLT",), n=n)
    assert a[0]["AFLT"].tolist() == b[0]["AFLT"].tolist()
