"""K49, `razryv_otkr.uderzhanie_dnej`: позиция переходит через ночь, пока цель U не достигнута; цель с первого бара дня (открытие за целью — по открытию), выход на закрытии D+n, конец данных,
новые сигналы при открытой позиции, дивиденд внутри удержания, `zapret_korotkih` по дню входа, ошибки загрузки. Цель дня D: U = `U_DL` (длинная), `U_KR` (короткая); день D — бары 72…83, D+1 — 84…95, D+2 — 96…107."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k28 as K
import kontr_pr_k49 as T
from moex_volatility.kontr.pravila import razryv_otkr, variant, vnutridnevnye as vn, zapret_korotkih as zk

P1, P2, P0 = T.pravila(uderzhanie_dnej=1), T.pravila(uderzhanie_dnej=2), T.pravila()
VN, UD = T.VNIZ, T.U_DL


def sd(dd, p, e=0, **kw):
    return [tuple(float(x) for x in t) for t in T.sd(T.ist(dd), p, e, **kw)]


def test_bez_polya_sdelka_vnutridnevnaya_zakrytie_dnya_d():
    assert sd(T.dni(T.pl(97.0)), P0) == [(72.0, VN, 83.0, VN, 1.0)]


def test_otkrytie_d1_za_tselyu_vyhod_po_otkrytiyu_a_ne_po_u():
    """D+1 открылся выше U (99,5 > 98,54): выход по цене открытия бара 84 (мутант «по U» падает)."""
    assert sd(T.dni(T.pl(99.5)), P1) == [(72.0, VN, 84.0, 99.5, 1.0)]


def test_otkrytie_d1_rovno_u_vyhod_po_otkrytiyu():
    assert sd(T.dni(T.pl(UD)), P1) == [(72.0, VN, 84.0, UD, 1.0)]


def test_cel_dostignuta_vnutri_d1_vyhod_po_u():
    d7 = T.pl(97.0, b3=(97.0, 98.8, 96.9, 98.0))
    assert sd(T.dni(d7), P1) == [(72.0, VN, 87.0, UD, 1.0)] and sd(T.dni(d7, T.pl(97.0)), P2)[0][2:] == (87.0, UD, 1.0)


def test_cel_ne_dostignuta_n1_vyhod_na_zakrytii_d1_a_ne_d():
    d7 = T.pl(97.0, b11=(97.0, 97.3, 96.8, 97.2))
    assert sd(T.dni(d7), P1) == [(72.0, VN, 95.0, 97.2, 1.0)]
    assert sd(T.dni(d7, T.pl(96.0)), P1) == [(72.0, VN, 95.0, 97.2, 1.0)]                    # цель D+2 при n = 1 не проверяется


def test_n2_cel_v_d2_i_vyhod_na_zakrytii_d2():
    d7 = T.pl(97.0)
    assert sd(T.dni(d7, T.pl(97.5, b2=(97.5, 98.7, 97.4, 98.0))), P2) == [(72.0, VN, 98.0, UD, 1.0)]
    assert sd(T.dni(d7, T.pl(97.5, b11=(97.5, 97.8, 97.4, 97.6))), P2) == [(72.0, VN, 107.0, 97.6, 1.0)]      # нет цели — закрытие D+2, не D+1
    assert sd(T.dni(d7, T.pl(99.9)), P2) == [(72.0, VN, 96.0, 99.9, 1.0)]                    # D+2 открылся за целью — по открытию


def test_net_sdelki_v_d_esli_cel_dostignuta_v_d():
    """Цель достигнута в день D — удержания нет, выход по U в день D."""
    import kontr_pr_k48 as T48
    d6 = T48.den(VN)
    d6 = [d6[0]] + [(VN, 98.7, VN, VN)] + d6[2:]
    dd = [K.pl(c) for c in K.ISTORIYA] + [d6, T.pl(VN)]
    assert sd(dd, P1) == sd(dd, P0) == [(72.0, VN, 73.0, UD, 1.0)]


def test_dannye_konchayutsya_zakrytie_poslednego_dostupnogo_dnya():
    assert sd(T.dni(), P1) == sd(T.dni(), P0) == [(72.0, VN, 83.0, VN, 1.0)]                 # D — последний день
    assert sd(T.dni(T.pl(97.0)), P2) == [(72.0, VN, 95.0, 97.0, 1.0)]                       # D+2 нет — закрытие D+1


def test_korotkaya_derzhitsya_i_vyhod_po_otkrytiyu_za_tselyu():
    dd = K.ISTORIYA
    d6 = [K.pl(c) for c in dd] + [K.pl(T.VVERH)]
    assert sd(d6 + [K.pl(100.0)], P1) == [(72.0, T.VVERH, 84.0, 100.0, -1.0)]               # D+1 открылся ниже U_KR = 103,4
    assert sd(d6 + [T.pl(104.0, b3=(104.0, 104.0, 103.0, 103.5))], P1) == [(72.0, T.VVERH, 87.0, T.U_KR, -1.0)]
    assert sd(d6 + [T.pl(104.0)], P1) == [(72.0, T.VVERH, 95.0, 104.0, -1.0)]


def test_e1_vhod_na_vtorom_bare_derzhanie_tozhe():
    d7 = T.pl(97.0, b3=(97.0, 98.8, 96.9, 98.0))
    assert sd(T.dni(d7), P1, e=1) == [(73.0, VN, 87.0, UD, 1.0)]


def test_signaly_pri_otkrytoj_pozitsii_ne_ispolnyayutsya_a_posle_vyhoda_ispolnyayutsya():
    """Порог 0,5: сигнал есть в каждый из дней D+1, D+2 (контроль без поля — три сделки); n = 1 — сигнал D+1 пропущен, сигнал D+2 исполняется; n = 2 — оба пропущены."""
    kw = dict(porog=0.5)
    dd = T.dni(T.pl(93.0), T.pl(88.0))
    bez = sd(dd, T.pravila(**kw))
    assert [t[0] for t in bez] == [72.0, 84.0, 96.0] and [t[4] for t in bez] == [1.0, 1.0, 1.0]
    assert sd(dd, T.pravila(uderzhanie_dnej=1, **kw)) == [(72.0, VN, 95.0, 93.0, 1.0), (96.0, 88.0, 107.0, 88.0, 1.0)]
    assert sd(dd, T.pravila(uderzhanie_dnej=2, **kw)) == [(72.0, VN, 107.0, 88.0, 1.0)]


def test_signal_v_den_vyhoda_po_celi_ne_ispolnyaetsya():
    """Выход по цели в D+1 (бар 3): сигнал D+1 пропускается (позиция была открыта в начале дня)."""
    kw = dict(porog=0.5)
    d7 = T.pl(93.0, b3=(93.0, 99.0, 92.0, 96.0))
    assert [t[0] for t in sd(T.dni(d7), T.pravila(**kw))] == [72.0, 84.0]
    assert sd(T.dni(d7), T.pravila(uderzhanie_dnej=1, **kw)) == [(72.0, VN, 87.0, UD, 1.0)]


def test_maks_signalov_schitaet_signaly_pri_otkrytoj_pozitsii():
    ist = T.ist(T.dni(T.pl(93.0), T.pl(88.0)))
    a = razryv_otkr.chislo_signalov(ist, T.pravila(porog=0.5), False, "osnovnaya", None)
    b = razryv_otkr.chislo_signalov(ist, T.pravila(uderzhanie_dnej=2, porog=0.5), False, "osnovnaya", None)
    assert a == b and sum(a.values()) == 3


@pytest.mark.parametrize("kratko", [False, True])
def test_dividend_vnutri_derzhaniya_dlinnaya_poluchaet_korotkaya_platit(kratko):
    """Отсечка — день D+1 (бар 84), выплата 1 руб.: ряд — скорректированный назад (K16, `dividendy`); позиция, стоявшая на начало бара отсечки, получает (длинная) / платит (короткая) дивиденд:
    gross сделки с дивидендом − gross тех же цен без дивидендов = s·ln(1 + x), x = 1 / C(перед отсечкой); без удержания (сделка закрыта в день D) дивиденда нет."""
    sob = K.vyplaty((6, 1.0))
    s = -1 if kratko else 1
    vh0 = T.VVERH if kratko else VN
    dn = [K.pl(c) for c in K.ISTORIYA] + [K.pl(vh0), K.pl(100.0 if kratko else 97.0)]
    ist = T.ist(dn, sob=sob)
    vh = ist.ryad("10m", "osnovnaya", "AFLT", True, "osnovnaya")
    assert vh.dv[84] != 0 and (vh.dv[np.arange(vh.n) != 84] == 0).all()
    p = T.pravila(uderzhanie_dnej=1)
    a = K.baru(ist, p, razryv_otkr, div=True)
    b = K.baru(ist, p, razryv_otkr, div=False)
    ta, tb = a[3][0]["AFLT"][0], b[3][0]["AFLT"][0]
    assert len(ta) == len(tb) == 1 and ta[0][1] == s and a[0][0]["AFLT"][72] == s and a[0][0]["AFLT"][83] == s       # позиция на конец бара D — держится
    assert ta[0][2] - tb[0][2] == pytest.approx(s * np.log1p(1.0 / vh0), rel=1e-6)
    assert (a[1][0]["AFLT"][84] - b[1][0]["AFLT"][84]) == pytest.approx(s * np.log1p(1.0 / vh0), rel=1e-6)           # дивиденд — в баре отсечки
    sans = K.baru(ist, T.pravila(), razryv_otkr, div=True)
    assert sans[1][0]["AFLT"][84:].sum() == 0 and sans[3][0]["AFLT"][0][0][2] != pytest.approx(ta[0][2])


def test_zapret_korotkih_po_dnyu_vhoda_derzhanie_cherez_den_zapreta_ne_zakryvaetsya(tmp_path, monkeypatch):
    f = tmp_path / "z.csv"
    f.write_text("data_nachala,data_konca,chto,istochnik\n2030-01-09,2030-01-09,x,y\n", encoding="utf-8")
    monkeypatch.setattr(zk, "FAJL", f)
    zk._chitat.cache_clear()
    datas = list(pd.date_range("2030-01-02", periods=9))                                        # D = 8 янв, D+1 = 9 янв (запрет), D+2 = 10 янв
    dn = [K.pl(c) for c in K.ISTORIYA] + [K.pl(T.VVERH), K.pl(104.0), K.pl(104.5)]
    p = T.pravila(uderzhanie_dnej=2, zapret_korotkih=True)
    assert sd_dat(dn, p, datas[:9]) == [(72.0, T.VVERH, 107.0, 104.5, -1.0)]                   # вход в день без запрета — удержание через день запрета
    dn2 = [K.pl(c) for c in K.ISTORIYA] + [K.pl(101.0), K.pl(T.VVERH)]                           # короткий сигнал в день 7 (9 янв) — день запрета
    assert sd_dat(dn2, T.pravila(zapret_korotkih=True), datas[:8]) == [] and len(sd_dat(dn2, T.pravila(), datas[:8])) == 1
    zk._chitat.cache_clear()


def sd_dat(dn, p, datas):
    return [tuple(float(x) for x in t) for t in T.sd(T.ist(dn, datas=datas[:len(dn)]), p)]


@pytest.mark.parametrize("kw", [dict(uderzhanie_dnej=0), dict(uderzhanie_dnej=3), dict(uderzhanie_dnej=-1), dict(uderzhanie_dnej=1, cel=None), dict(uderzhanie_dnej=1, vyhod_vremya="11:00"),
                                dict(uderzhanie_dnej=1, vtoroj_den="dobavit"), dict(uderzhanie_dnej=1, stop=0.5), dict(uderzhanie_dnej=1, otn_10=True), dict(uderzhanie_dnej=1, podtverzhdenie=True),
                                dict(uderzhanie_dnej=1, vchera="po"), dict(uderzhanie_dnej=1, vchera_sigma={"maks": 1.0}), dict(uderzhanie_dnej=1, obem_otkr={"okno": 20, "maks": 2.0}),
                                dict(uderzhanie_dnej=1, limit={"dolya": 0.25, "srok": 3}), ])
def test_oshibki_zagruzki(kw):
    with pytest.raises(variant.VariantOshibka, match="uderzhanie_dnej"):
        T.pravila(**kw)


@pytest.mark.parametrize("s1", [{"sila": "diapazon", "okno": 20, "porog": 0.0}, {"sila": "vchera_z", "okno": 20, "porog": 1.0}])
def test_oshibki_zagruzki_sila(s1):
    with pytest.raises(variant.VariantOshibka, match="uderzhanie_dnej"):
        T.pravila(uderzhanie_dnej=1, s1=s1)


def test_sovmestimost_s_polyami_kruga():
    ili = {"sila": "polosa_doh", "okno": 5, "porog": 1.0}
    for n in (1, 2):
        assert T.pravila(uderzhanie_dnej=n, porog_storon={"dlinnye": 2.5, "korotkie": 2.0}, zapret_korotkih=True, ili=ili, filtr_dlinnyh={"vid": "trend", "okno": 200}, maks_signalov=3,
                         pr_kw={"ves": {"mnozhitel": 2.0}}).razryv_otkr.uderzhanie_dnej == n
    with pytest.raises(variant.VariantOshibka):
        T.pravila(uderzhanie_dnej=1.0)
    with pytest.raises(variant.VariantOshibka):
        T.pravila(uderzhanie_dnej=True)
