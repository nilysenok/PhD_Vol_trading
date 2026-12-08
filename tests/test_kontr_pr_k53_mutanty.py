"""K53, мутанты: подложенная ошибка (текстовая замена в модуле, `kontr_pr_k25.mutirovat`) должна ломать известный ответ; на настоящем коде ответ верен. ≥ 2 мутанта на поле:
`dolya_oborota` (оборот всего дня, m без ограничения сверху, R без множителя веса, оборот прошлого дня); `atr` (день D в окне, только H − L, стороны перепутаны);
`z_mad` / `polosa_mad` (обычная σ, день D в окне — у каждой, без множителя 1,4826, средняя вместо медианы); `za_diapazon` (сравнение с закрытием D−1, `dlinnye` действует на продажи, нестрогое сравнение);
`ili.porog_storon` (`ili` игнорирует свои пороги, пороги сторон перепутаны). Источник строится заново на каждый прогон (кэш рядов не делится)."""
import pytest

import kontr_pr_k28 as K
import kontr_pr_k53 as H
from moex_volatility.kontr import pravila as paket
from moex_volatility.kontr.pravila import dolya_oborota, razryv_otkr, sila_atr, sila_mad, storony, za_diapazon

import test_kontr_pr_k53_dolya_oborota as TD
import test_kontr_pr_k53_sily as TS
import test_kontr_pr_k53_za_diapazon as TZ

T = H.T


def kopiya(**atr):
    """Копия `razryv_otkr`, в которой модули-атрибуты заменены (имя в `razryv_otkr` → модуль)."""
    r = K.mut(razryv_otkr, "SILY = (", "SILY = (")
    for k, v in atr.items():
        setattr(r, k, v)
    return r


# ---- dolya_oborota ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def razmery(monkeypatch, mod, V=None, **kw):
    monkeypatch.setattr(paket, "dolya_oborota", mod)
    return TD.razmery(V or {t: 1e6 for t in TD.TRI}, **kw) if mod is dolya_oborota else _razmery_mut(mod, V or {t: 1e6 for t in TD.TRI}, **kw)


def _razmery_mut(mod, V, ostalnye=1e6, pozdnie=None, pr_kw=TD.VES):
    p = T.pravila(pr_kw=pr_kw, maks_signalov=5, dolya_oborota=TD.DOLYA)
    return H.razmery(T.dni17(TD.TRI), p, TD.obem_iz(V, ostalnye, pozdnie), kopiya(dob=mod))


def test_dolya_izvestnye_otvety_na_nastoyashchem_kode(monkeypatch):
    assert razmery(monkeypatch, dolya_oborota) == {t: 0.17 for t in TD.TRI}
    assert razmery(monkeypatch, dolya_oborota, {t: 1e9 for t in TD.TRI}) == {t: 1.0 for t in TD.TRI}


def test_mutant_oborot_vsego_dnya(monkeypatch):
    m = K.mut(dolya_oborota, "return oborot_rang.oborot_dnej(pervye, tiker)[1]", "return oborot_rang.oborot_dnej(vh, tiker)[1]")
    pozdnie = lambda t, d, b: 1e12 if d == 24 else 1e6
    assert razmery(monkeypatch, dolya_oborota, ostalnye=1e6, pozdnie=pozdnie) == {t: 0.17 for t in TD.TRI}
    assert razmery(monkeypatch, m, ostalnye=1e6, pozdnie=pozdnie) == {t: 1.0 for t in TD.TRI}                    # утечка будущего: оборот всего дня D вместо первого бара


def test_mutant_m_bez_ogranicheniya_sverhu(monkeypatch):
    m = K.mut(dolya_oborota, "return min(1.0, o.dolya * V / (o.kapital_mln * 1e6 / RUKAVOV * mnozhitel_ves))", "return o.dolya * V / (o.kapital_mln * 1e6 / RUKAVOV * mnozhitel_ves)")
    V = {t: 1e9 for t in TD.TRI}
    assert razmery(monkeypatch, dolya_oborota, V) == {t: 1.0 for t in TD.TRI} and razmery(monkeypatch, m, V) != {t: 1.0 for t in TD.TRI}


def test_mutant_R_bez_mnozhitelya_vesa(monkeypatch):
    m = K.mut(dolya_oborota, "mv = 1.0 if p.ves is None else p.ves.mnozhitel", "mv = 1.0")
    assert razmery(monkeypatch, dolya_oborota) == {t: 0.17 for t in TD.TRI} and razmery(monkeypatch, m) == {t: 0.425 for t in TD.TRI}


def test_mutant_oborot_proshlogo_dnya(monkeypatch):
    m = K.mut(dolya_oborota, "side=\"right\")) - 1]", "side=\"right\")) - 2]")
    pozdnie = lambda t, d, b: 3e5 if d == 23 and b == 0 else 1e6
    assert razmery(monkeypatch, dolya_oborota, pozdnie=pozdnie) == {t: 0.17 for t in TD.TRI}
    assert razmery(monkeypatch, m, pozdnie=pozdnie) != {t: 0.17 for t in TD.TRI}


# ---- atr ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def tr_atr(mod, dd, porog):
    return H.vhod(dd, TS.p_atr(porog), modul=kopiya(sa=mod))


def test_atr_izvestnye_otvety_na_nastoyashchem_kode():
    assert tr_atr(sila_atr, H.dd_atr(1.1), 1.05) is not None and tr_atr(sila_atr, H.dd_atr(1.1), 1.15) is None
    assert tr_atr(sila_atr, H.dd_atr(1.1, h=140.0, l=60.0), 1.05) is not None


def test_mutant_atr_den_d_v_okne():
    m = K.mut(sila_atr, "vn.okna(tr, okno).mean(axis=1)", "vn.okna(np.r_[tr[1:], np.nan], okno).mean(axis=1)")
    dd = H.dd_atr(1.1, h=140.0, l=60.0)
    assert tr_atr(sila_atr, dd, 1.05) is not None and tr_atr(m, dd, 1.05) is None


def test_mutant_atr_tolko_h_minus_l():
    m = K.mut(sila_atr, "tr = np.maximum(hd - ld, np.maximum(np.abs(hd - cp), np.abs(ld - cp)))", "tr = hd - ld")
    assert tr_atr(sila_atr, H.dd_atr(1.1), 1.15) is None and tr_atr(m, H.dd_atr(1.1), 1.15) is not None


def test_mutant_atr_storony_pereputany():
    m = K.mut(sila_atr, "return ok & (g < 0), ok & (g > 0)", "return ok & (g > 0), ok & (g < 0)")
    assert tr_atr(sila_atr, H.dd_atr(1.1), 1.05)[2] == 1.0 and tr_atr(m, H.dd_atr(1.1), 1.05)[2] == -1.0


# ---- z_mad, polosa_mad ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def st_z(mod, porog):
    return H.storona(H.dd_mad(-0.07), TS.p_z("z_mad", porog), modul=kopiya(sm=mod))


def st_p(mod, porog):
    return H.storona(H.dd_mad(-0.06, True), TS.p_pm(porog), modul=kopiya(sm=mod))


def test_mad_izvestnye_otvety_na_nastoyashchem_kode():
    assert st_z(sila_mad, 2.0) == 1.0 and st_z(sila_mad, 3.0) is None and st_p(sila_mad, 2.3) == 1.0 and st_p(sila_mad, 2.4) is None


def test_mutant_obychnaya_sigma():
    m = K.mut(sila_mad, "s = K_MAD * np.median(np.abs(w - m[:, None]), axis=1)", "s = np.std(w, axis=1, ddof=1)")
    assert st_z(m, 2.0) is None and st_p(m, 2.3) is None                                                           # σ = 0,0474 раздута выбросом: z = −1,48, порог полосы −0,099


def test_mutant_den_d_v_okne_z_mad():
    m = K.mut(sila_mad, "vn.okna(np.r_[np.nan, np.diff(np.log(d.cl))], r.okno)", "vn.okna(np.r_[np.diff(np.log(d.cl)), np.nan], r.okno)")
    assert st_z(m, 2.0) != 1.0 and st_z(sila_mad, 2.0) == 1.0                                                        # (мутант видит день своим же выбросом и даёт другую сделку — на дне 5)


def test_mutant_den_d_v_okne_polosa_mad():
    m = K.mut(sila_mad, "vn.okna(np.r_[np.nan, d.cl[1:] / d.cl[:-1] - 1.0], r.okno)", "vn.okna(np.r_[d.cl[1:] / d.cl[:-1] - 1.0, np.nan], r.okno)")
    assert st_p(m, 2.3) != 1.0 and st_p(sila_mad, 2.3) == 1.0


def test_mutant_bez_mnozhitelya_1_4826():
    m = K.mut(sila_mad, "K_MAD = 1.4826", "K_MAD = 1.0")
    assert st_z(sila_mad, 3.0) is None and st_z(m, 3.0) == 1.0                                                       # σ = 0,02: z = −3,5
    assert st_p(sila_mad, 2.4) is None and st_p(m, 2.4) == 1.0


def test_mutant_srednyaya_vmesto_mediany():
    m = K.mut(sila_mad, "m = np.median(w, axis=1)", "m = np.mean(w, axis=1)")
    assert st_p(m, 2.3) is None and st_p(sila_mad, 2.3) == 1.0                                                       # средняя 0,02 сдвигает границу полосы к −0,082


# ---- za_diapazon ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def st_za(mod, o, h, l, vid):
    return H.storona(H.dd_diap(o, h, l), TZ.p_za(vid), modul=kopiya(zd=mod))


def test_za_diapazon_izvestnye_otvety_na_nastoyashchem_kode():
    assert st_za(za_diapazon, TZ.OD, 105.0, 97.0, "obe") is None and st_za(za_diapazon, TZ.OD, 102.0, 100.0, "obe") == 1.0
    assert st_za(za_diapazon, TZ.OU, 105.0, 97.0, "dlinnye") == -1.0


def test_mutant_sravnenie_s_zakrytiem_vcherashnego_dnya():
    m = K.mut(za_diapazon, "    H = np.r_[np.nan, np.maximum.reduceat(vh.h, d.nach)[:-1]]\n    L = np.r_[np.nan, np.minimum.reduceat(vh.l, d.nach)[:-1]]",
              "    H = np.r_[np.nan, d.cl[:-1]]\n    L = np.r_[np.nan, d.cl[:-1]]")
    assert st_za(m, TZ.OD, 105.0, 97.0, "obe") == 1.0 and st_za(m, TZ.OU, 105.0, 97.0, "obe") == -1.0            # 98,98 < 101 и 103 > 101: внутри размаха, но «за закрытием»


def test_mutant_dlinnye_deystvuet_na_prodazhi():
    m = K.mut(za_diapazon, '(kr & (O > H)) if vid == "obe" else kr', "(kr & (O > H))")
    assert st_za(za_diapazon, TZ.OU, 105.0, 97.0, "dlinnye") == -1.0 and st_za(m, TZ.OU, 105.0, 97.0, "dlinnye") is None


def test_mutant_nestrogoe_sravnenie():
    m = K.mut(za_diapazon, "dl & (O < L)", "dl & (O <= L)")
    assert st_za(za_diapazon, TZ.OD, 105.0, TZ.OD, "obe") is None and st_za(m, TZ.OD, 105.0, TZ.OD, "obe") == 1.0


# ---- ili.porog_storon ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def st_ili(mod, ips):
    return H.storona(H.dd_atr(1.1), TS.p_ili(ips), modul=kopiya(st=mod))


def test_ili_izvestnye_otvety_na_nastoyashchem_kode():
    assert st_ili(storony, {"dlinnye": 2.0, "korotkie": 6.0}) == 1.0 and st_ili(storony, {"dlinnye": 6.0, "korotkie": 2.0}) is None


def test_mutant_ili_ignoriruet_svoi_porogi():
    m = K.mut(storony, "ili=replace(r.ili, porog=ili_porog, porog_storon=None)", "ili=replace(r.ili, porog=porog, porog_storon=None)")
    assert st_ili(m, {"dlinnye": 2.0, "korotkie": 6.0}) is None                                                      # общий порог 9 вместо 2,0


def test_mutant_porogi_ili_pereputany():
    m = K.mut(storony, "s(ps.dlinnye, ip.dlinnye)[0]", "s(ps.dlinnye, ip.korotkie)[0]")
    assert st_ili(m, {"dlinnye": 2.0, "korotkie": 6.0}) is None and st_ili(m, {"dlinnye": 6.0, "korotkie": 2.0}) == 1.0
