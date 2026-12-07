"""K36: мутанты полей `razryv_otkr.maks`, `razryv_otkr.stop`, `dop.ibs`, `dop.shirota` (подмена текста модуля; замена обязана найтись ровно один раз). Для каждого мутанта сценарий с известным ответом
(правильный результат доказан тестами `_maks.py`, `_stop.py`, `_ibs.py`, `_shirota.py`) обязан дать на мутанте ДРУГОЙ результат — иначе тесты мутанта не ловят."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k30 as P
import kontr_pr_k36 as H
import test_kontr_pr_k36_maks as M
import test_kontr_pr_k36_shirota as SH
import test_kontr_pr_k36_stop as ST
from moex_volatility.kontr.pravila import ibs, razryv_otkr, shirota, signaly, variant, vnutridnevnye as vn


# ---- maks -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def sc_maks_z(modul):
    out = []
    for z in (-7.0, -5.0, 7.0, 5.0):
        for e in (0, 1):
            o = M.C * float(np.exp(z * M.SIGMA))
            dni = [K.pl(c) for c in K.ISTORIYA] + [K.pl(o), K.pl(o)]
            b = {**K.ro("z", 5, 1.5), "maks": 6.0}
            p = variant.iz_slovarya({"id": "m", "S1": K.pravila_d("razryv_otkr", b), "S2": K.pravila_d("razryv_otkr", K.ro("polosa", 5, 1.5)), "den": "osnovnaya"}).S1
            out.append(K.baru(K.istochnik(dni), p, modul)[3][e]["AFLT"][0].tolist())
    return out


def sc_maks_polosa(modul):
    out = []
    for g6 in (-0.06, -0.04, 0.08, 0.06):
        dni, _, _ = M.stsenarij(g6, 100.0)
        out.append(P.sdelki(dni, P.blok(maks=6.0), modul=modul)[2].tolist())
    return out


def sc_maks_granica(modul):
    rng = np.random.default_rng(6)
    zakr = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.015, 60)))
    o = np.r_[zakr[0], zakr[:-1]] * np.exp(rng.normal(0, 0.03, 60))
    dni = [[(a, max(a, c), min(a, c), c)] + K.pl(c, 11) for a, c in zip(o, zakr)]
    vh = K.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    d = vn.Dni(vh)
    z = np.log(o / np.r_[np.nan, zakr[:-1]]) / vn.sigma_dnej(d.cl, 8)
    out = []
    for k in (int(np.nanargmin(z)), int(np.nanargmax(z))):
        dl, kr = modul.signal(vh, d, modul.RazryvOtkr("z", 8, 1.0, maks=abs(float(z[k]))))
        out.append((bool(dl[k]), bool(kr[k])))
    return out


MUTANTY_MAKS = {
    "dlinnaya_bez_maks": ("dl, kr = dl & (z >= -r.maks), kr & (z <= r.maks)", "dl, kr = dl, kr & (z <= r.maks)", sc_maks_z),
    "korotkaya_bez_maks": ("dl, kr = dl & (z >= -r.maks), kr & (z <= r.maks)", "dl, kr = dl & (z >= -r.maks), kr", sc_maks_z),
    "granica_dlinnoj_strogaya": ("dl & (z >= -r.maks)", "dl & (z > -r.maks)", sc_maks_granica),
    "granica_korotkoj_strogaya": ("kr & (z <= r.maks)", "kr & (z < r.maks)", sc_maks_granica),
    "polosa_znak_dlinnoj": ("dl & (g >= m - r.maks * s)", "dl & (g >= m + r.maks * s)", sc_maks_polosa),
    "polosa_bez_verhnej_granicy": ("kr & (g <= m + r.maks * s)", "kr", sc_maks_polosa),
}


# ---- stop -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def sc_stop(modul):
    out = []
    dolg = [(den_, {**K.ro(), "stop": 0.5}) for den_ in (
        ST.den(ST.B0L, (95.2, 95.5, 94.9, 95.0), (95.0, 95.3, 92.0, 93.0)), ST.den(ST.B0L, (95.2, 95.5, 94.9, 95.0), (91.0, 91.5, 90.0, 90.5)),
        ST.den((95.0, 95.5, 90.0, 95.2), (95.2, 96.0, 95.0, 95.8)), ST.den(ST.B0L, (95.2, 96.0, 90.0, 95.8)), ST.den(ST.B0L, (95.2, 96.0, 95.0, 95.8), b11=(96.0, 96.5, 91.0, 92.5)))]
    dolg += [(ST.den(ST.B0L, (95.2, 99.0, 92.0, 95.0)), {**K.ro(cel=0.5), "stop": 0.5}), (ST.den(ST.B0L, (95.2, 96.0, 95.0, 95.8), (95.8, 99.0, 95.0, 98.5)), {**K.ro(cel=0.5), "stop": 0.5})]
    kor = [(ST.den(ST.B0K, (107.5, 112.0, 107.0, 111.0), hvost=111.0), {**K.ro(), "stop": 0.5}), (ST.den(ST.B0K, (113.0, 114.0, 112.5, 113.0), hvost=113.0), {**K.ro(), "stop": 0.5}),
           (ST.den(ST.B0K, (108.0, 112.0, 104.0, 106.0)), {**K.ro(cel=0.5), "stop": 0.5}), (ST.den((108.0, 115.0, 107.0, 107.5), (107.5, 108.0, 106.0, 106.5), hvost=106.5), {**K.ro(), "stop": 0.5})]
    for d6, blok in dolg + kor:
        for e in (0, 1):
            dni = [K.pl(c) for c in K.ISTORIYA] + [d6, K.pl(d6[-1][3])]
            x = K.baru(K.istochnik(dni), K.pravila("razryv_otkr", blok, "S1", napravleniya="obe"), modul)
            out.append(x[3][e]["AFLT"][0].tolist())
    return out


MUTANTY_STOP = {
    "stop_v_bare_vhoda": ("if W is not None and b > ie:", "if W is not None:", sc_stop),
    "znak_urovnya": ("1.0 - s * r.stop * abs", "1.0 + s * r.stop * abs", sc_stop),
    "uroven_bez_razmera_razryva": ("1.0 - s * r.stop * abs(vh.o[f] / cp - 1.0)", "1.0 - s * r.stop * 0.06", sc_stop),
    "cel_ran'she_ostanovki": ("if W is not None and b > ie:\n            if s * (vh.o[b] - W) <= 0:",
                             "if W is not None and b > ie and not (U is not None and (vh.h[b] >= U if s > 0 else vh.l[b] <= U)):\n            if s * (vh.o[b] - W) <= 0:", sc_stop),
    "cena_pri_razryve_po_urovnyu": ("return b, vh.o[b]\n            if vh.l[b] <= W", "return b, W\n            if vh.l[b] <= W", sc_stop),
    "korotkaya_lov_po_low": ("vh.l[b] <= W if s > 0 else vh.h[b] >= W", "vh.l[b] <= W if s > 0 else vh.l[b] <= W", sc_stop),
}

# ---- ibs --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
IBS_BARY = [(100.0, 100.5, 89.5, 90.0), (95.0, 99.0, 89.0, 90.0), (95.0, 100.0, 80.0, 90.0), (100.0, 91.0, 80.0, 90.0), (90.0, 90.0, 90.0, 90.0),
            (100.0, 111.0, 101.0, 110.0), (100.0, 115.0, 109.0, 110.0), (100.0, 111.0, 100.0, 110.0)]


def sc_ibs(modul):
    sg = signaly.Ryad(H.df_bary(IBS_BARY))
    return [x.tolist() for x in modul.uslovie(sg, modul.Ibs(0.1))]


MUTANTY_IBS = {
    "granica_dlinnoj_strogaya": ("return b <= o.porog,", "return b < o.porog,", sc_ibs),
    "granica_korotkoj_strogaya": ("b >= 1.0 - o.porog", "b > 1.0 - o.porog", sc_ibs),
    "korotkaya_zerkalo_poteryano": ("b >= 1.0 - o.porog", "b >= o.porog", sc_ibs),
    "H_ravno_L_kak_nizhnyaya_granica": ("(c - l) / shirina, np.nan)", "(c - l) / shirina, 0.0)", sc_ibs),
}

# ---- shirota ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def sc_shirota(modul):
    t = H.tikery(16)
    sceny = []
    sceny.append((SH.vniz(1), {"okno": 20, "porog": 2.0, "dolya_max": 0.12}))
    sceny.append((SH.vniz(1, 9), {"okno": 20, "porog": 2.0, "dolya_max": 0.2}))
    sceny.append((SH.vniz(1, 9), {"okno": 20, "porog": 2.0, "dolya_min": 0.2}))
    sceny.append((SH.vniz(0, 8), {"okno": 20, "porog": 2.0}))
    sceny.append((SH.vniz(10, c25_aflt=112.0, kod="dn"), {"okno": 20, "porog": 2.0, "dolya_max": 0.12}))
    drugie = {x: "nt" for x in t}
    drugie[t[0]] = "dn"
    sceny.append((H.vselennaya(90.0, drugie, bez_bara=t[1:8], budushchee="dn"), {"okno": 20, "porog": 2.0, "dolya_min": 0.2, "dolya_max": 0.25}))
    out = []
    for dfs, sh in sceny:
        ist = signaly.Istochnik(lambda tf, dfs=dfs: dfs, lambda tf: None)
        p = H.pravilo({"shirota": sh})
        out.append([x.tolist() for x in modul.uslovie(ist, ist.ryad("1d", "osnovnaya", "AFLT"), p, p.dop.shirota)])
    return out


MUTANTY_SHIROTA = {
    "znamenatel_vseh_bumag": ("n += est", "n += 1", sc_shirota),
    "bar_posle_t_dlya_chuzhoj_bumagi": ("np.where(r.t[i] == t, z[i], np.nan)", "np.where(r.t[i] >= t, z[i], np.nan)", sc_shirota),
    "verhnyaya_granica_strogaya": ("(vniz <= hi)", "(vniz < hi)", sc_shirota),
    "nizhnyaya_granica_strogaya": ("(vniz >= lo)", "(vniz > lo)", sc_shirota),
    "minimum_9_bumag": ("MIN_BUMAG = 10", "MIN_BUMAG = 9", sc_shirota),
    "korotkaya_po_doli_vniz": ("ok & (vverh >= lo) & (vverh <= hi)", "ok & (vniz >= lo) & (vniz <= hi)", sc_shirota),
}

VSE = [(razryv_otkr, MUTANTY_MAKS), (razryv_otkr, MUTANTY_STOP), (ibs, MUTANTY_IBS), (shirota, MUTANTY_SHIROTA)]
PARY = [(imya, modul, m) for modul, mut in VSE for imya, m in mut.items()]


@pytest.mark.parametrize("imya,modul,m", PARY, ids=[f"{mod.__name__.split('.')[-1]}:{i}" for i, mod, _ in PARY])
def test_mutant_lovitsya(imya, modul, m):
    staroe, novoe, scenarij = m
    pravilnyj = scenarij(modul)
    assert any(any(x) if isinstance(x, list) else x for x in pravilnyj)                  # сценарий содержательный
    assert scenarij(K.mut(modul, staroe, novoe)) != pravilnyj


def test_chislo_mutantov_po_polyam():
    assert len(MUTANTY_MAKS) >= 2 and len(MUTANTY_STOP) >= 2 and len(MUTANTY_IBS) >= 2 and len(MUTANTY_SHIROTA) >= 2
