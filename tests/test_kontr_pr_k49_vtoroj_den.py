"""K49, `razryv_otkr.vtoroj_den`: вход второго дня — условие по данным дня D целиком, вход на первом баре D+1, цель U, выход на закрытии D+1, без цепочки; `dobavit` / `tolko`; допуски, запрет коротких,
`maks_signalov`, ошибки загрузки. Цель дня D: `U_DL` (длинная), `U_KR` (короткая); день D — бары 72…83, D+1 — 84…95, D+2 — 96…107."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k28 as K
import kontr_pr_k48 as T48
import kontr_pr_k49 as T
from moex_volatility.kontr.pravila import razryv_otkr, variant, vnutridnevnye as vn, zapret_korotkih as zk

PD, PT, P0 = T.pravila(vtoroj_den="dobavit"), T.pravila(vtoroj_den="tolko"), T.pravila()
VN, UD = T.VNIZ, T.U_DL
BLOK = (72.0, VN, 83.0, VN, 1.0)


def sd(dd, p, e=0, **kw):
    return [tuple(float(x) for x in t) for t in T.sd(T.ist(dd), p, e, **kw)]


def d_cel_den_d():
    """День D: бар 1 касается U (high 98,7 ≥ 98,54), закрытие обратно в VN — цель за день достигнута (сделка закрыта на баре 1)."""
    d6 = T48.den(VN)
    return [d6[0], (VN, 98.7, VN, VN)] + d6[2:]


def test_bez_polya_odna_sdelka():
    assert sd(T.dni(T.pl(97.0)), P0) == [BLOK]


def test_dobavit_i_tolko_vhod_na_pervom_bare_d1_vyhod_zakrytie_d1():
    dd = T.dni(T.pl(97.0))
    assert sd(dd, PD) == [BLOK, (84.0, 97.0, 95.0, 97.0, 1.0)]
    assert sd(dd, PT) == [(84.0, 97.0, 95.0, 97.0, 1.0)]


def test_tsel_v_d1_vyhod_po_u():
    dd = T.dni(T.pl(97.0, b3=(97.0, 98.8, 96.9, 98.0)))
    assert sd(dd, PD)[1] == (84.0, 97.0, 87.0, UD, 1.0)


def test_uslovie_po_zakrytiyu_d_a_ne_d1():
    """D+1 закрывается выше U (98,9), но D — ниже: сделка второго дня есть (условие по D); выход по U."""
    dd = T.dni(T.pl(97.0, b11=(97.0, 99.0, 97.0, 98.9)))
    assert sd(dd, PD)[1] == (84.0, 97.0, 95.0, UD, 1.0) and len(sd(dd, PT)) == 1


@pytest.mark.parametrize("o", [99.0, UD, 99.5])
def test_d1_otkrylsya_za_tselyu_ili_rovno_ei_sdelki_net(o):
    assert sd(T.dni(T.pl(o)), PD) == [BLOK] and sd(T.dni(T.pl(o)), PT) == []


def test_cel_dostignuta_v_d_sdelki_vtorogo_dnya_net():
    dd = [K.pl(c) for c in K.ISTORIYA] + [d_cel_den_d(), T.pl(97.0)]
    assert sd(dd, P0) == [(72.0, VN, 73.0, UD, 1.0)] and sd(dd, PD) == sd(dd, P0) and sd(dd, PT) == []


def test_korotkaya_storona():
    dd = [K.pl(c) for c in K.ISTORIYA] + [K.pl(T.VVERH), K.pl(104.0)]
    assert sd(dd, PD) == [(72.0, T.VVERH, 83.0, T.VVERH, -1.0), (84.0, 104.0, 95.0, 104.0, -1.0)]
    dd = [K.pl(c) for c in K.ISTORIYA] + [K.pl(T.VVERH), K.pl(103.0)]                            # открытие ниже U_KR = 103,4 — сделки нет
    assert sd(dd, PD) == [(72.0, T.VVERH, 83.0, T.VVERH, -1.0)]


def test_e1_vhod_na_vtorom_bare_d1():
    dd = T.dni(T.pl(97.0, b1=(97.2, 97.2, 97.2, 97.2)))
    assert sd(dd, PD, e=1) == [(73.0, VN, 83.0, VN, 1.0), (85.0, 97.2, 95.0, 97.0, 1.0)]       # блок: вход на баре 73 (по открытию второго бара)


def test_sobstvennyj_signal_v_d1_ispolnyaetsya_a_vtorogo_dnya_net():
    """Порог 0,5: в D+1 свой сигнал (открытие 93) — исполняется он (бар 84 по 93, а не второго дня); `tolko` — второго дня нет."""
    dd = T.dni(T.pl(93.0))
    bez = sd(dd, T.pravila(porog=0.5))
    assert [t[0] for t in bez] == [72.0, 84.0]
    assert sd(dd, T.pravila(porog=0.5, vtoroj_den="dobavit")) == bez
    assert sd(dd, T.pravila(porog=0.5, vtoroj_den="tolko")) == []


def test_bez_cepochki_tretego_dnya():
    dd = T.dni(T.pl(97.0), T.pl(97.0))
    assert sd(dd, PD) == [BLOK, (84.0, 97.0, 95.0, 97.0, 1.0)]                                    # сделка D+1 не порождает сделку D+2
    assert sd(dd, PT) == [(84.0, 97.0, 95.0, 97.0, 1.0)]


def test_d_posledniy_den_dannyh_vtorogo_dnya_net():
    assert sd(T.dni(), PD) == sd(T.dni(), P0) == [BLOK] and sd(T.dni(), PT) == []


def test_zapret_korotkih_po_dnyu_d1(tmp_path, monkeypatch):
    f = tmp_path / "z.csv"
    f.write_text("data_nachala,data_konca,chto,istochnik\n2030-01-09,2030-01-09,x,y\n", encoding="utf-8")
    monkeypatch.setattr(zk, "FAJL", f)
    zk._chitat.cache_clear()
    datas = list(pd.date_range("2030-01-02", periods=8))                                         # D = 8 янв, D+1 = 9 янв (запрет)
    dd = [K.pl(c) for c in K.ISTORIYA] + [K.pl(T.VVERH), K.pl(104.0)]
    r = lambda **kw: [tuple(float(x) for x in t) for t in T.sd(T.ist(dd, datas=datas), T.pravila(vtoroj_den="dobavit", **kw))]
    assert r() == [(72.0, T.VVERH, 83.0, T.VVERH, -1.0), (84.0, 104.0, 95.0, 104.0, -1.0)]
    assert r(zapret_korotkih=True) == [(72.0, T.VVERH, 83.0, T.VVERH, -1.0)]                      # блок в D разрешён, второй день в запрете — нет
    zk._chitat.cache_clear()


def test_filtr_dlinnyh_trend_po_dnyu_d1():
    """`trend` 5: покупка в D разрешена (C(D−1) = 101 выше средней 100,6), в D+1 — нет (C(D) = 96,07 ниже средней 99,6): сделки второго дня нет; без фильтра — есть."""
    dd = T.dni(T.pl(97.0))
    p = T.pravila(vtoroj_den="dobavit", filtr_dlinnyh={"vid": "trend", "okno": 5})
    assert [t[0] for t in sd(dd, p, vn_mod=vn)] == [72.0]
    assert [t[0] for t in sd(dd, PD, vn_mod=vn)] == [72.0, 84.0]


def test_maks_signalov_ne_schitaet_sdelku_vtorogo_dnya_i_ne_ogranichivaet_ee():
    ist = T.ist(T.dni(T.pl(97.0)))
    a = razryv_otkr.chislo_signalov(ist, P0, False, "osnovnaya", None)
    assert a == razryv_otkr.chislo_signalov(ist, PD, False, "osnovnaya", None) == razryv_otkr.chislo_signalov(ist, PT, False, "osnovnaya", None) and sum(a.values()) == 1
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    chislo = {**a, int(vh.t[84] // vn.SUTKI): 99}                                                 # в D+1 «слишком много» сигналов — сделку второго дня это не отменяет
    x = razryv_otkr.sdelki(vh, vn.Dni(vh), (np.ones(vh.n, dtype=bool),) * 2, PD, 0, 0, None, chislo)
    assert [t[0] for t in x] == [72, 84]


def test_ryad_tolko_sdelki_bloka_ne_vhodyat():
    dd = T.dni(T.pl(97.0))
    x = K.baru(T.ist(dd), PT, razryv_otkr)
    y = K.baru(T.ist(dd), PD, razryv_otkr)
    assert (x[0][0]["AFLT"][:84] == 0).all() and (x[0][0]["AFLT"][84:95] == 1).all()
    assert (y[0][0]["AFLT"][72:83] == 1).all() and (y[0][0]["AFLT"][84:95] == 1).all()
    assert len(x[3][0]["AFLT"][0]) == 1 and len(y[3][0]["AFLT"][0]) == 2


@pytest.mark.parametrize("kw", [dict(vtoroj_den="vse"), dict(vtoroj_den="Dobavit"), dict(vtoroj_den="dobavit", cel=None), dict(vtoroj_den="dobavit", vyhod_vremya="11:00"),
                                dict(vtoroj_den="dobavit", uderzhanie_dnej=1), dict(vtoroj_den="tolko", stop=0.5), dict(vtoroj_den="tolko", otn_10=True), dict(vtoroj_den="tolko", podtverzhdenie=True),
                                dict(vtoroj_den="tolko", vchera="po"), dict(vtoroj_den="tolko", vchera_sigma={"maks": 1.0}), dict(vtoroj_den="tolko", obem_otkr={"okno": 20, "maks": 2.0}),
                                dict(vtoroj_den="tolko", limit={"dolya": 0.25, "srok": 3})])
def test_oshibki_zagruzki(kw):
    with pytest.raises(variant.VariantOshibka, match="vtoroj_den"):
        T.pravila(**kw)


@pytest.mark.parametrize("s1", [{"sila": "diapazon", "okno": 20, "porog": 0.0}, {"sila": "vchera_z", "okno": 20, "porog": 1.0}])
def test_oshibki_zagruzki_sila(s1):
    with pytest.raises(variant.VariantOshibka, match="vtoroj_den"):
        T.pravila(vtoroj_den="dobavit", s1=s1)


def test_sovmestimost_s_polyami_kruga():
    ili = {"sila": "polosa_doh", "okno": 5, "porog": 1.0}
    for v in ("dobavit", "tolko"):
        assert T.pravila(vtoroj_den=v, porog_storon={"dlinnye": 2.5, "korotkie": 2.0}, zapret_korotkih=True, ili=ili, filtr_dlinnyh={"vid": "trend", "okno": 200}, maks_signalov=3,
                         pr_kw={"ves": {"mnozhitel": 2.0}}).razryv_otkr.vtoroj_den == v
