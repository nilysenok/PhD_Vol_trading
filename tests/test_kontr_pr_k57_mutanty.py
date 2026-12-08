"""K57, мутанты: подложенная ошибка (текстовая замена в модуле, `kontr_pr_k25.mutirovat`) должна ломать известный ответ; на настоящем коде ответ верен. ≥ 3 мутанта на поле:
`ves.po_sigme` (день D в σ, медиана без самой бумаги, `znak` перепутан, предел не действует, исход дня `posle` без множителя); `razryv_otkr.otbor_po_itogu` (день D в итоге, итог только по состоявшимся сделкам,
нулевой итог разрешает, n ≤ m, итог без комиссии); `razryv_otkr.pauza_bumagi` (календарные дни, k − 1, пропущенные сигналы продлевают паузу). Источник строится заново на каждый прогон."""
import pytest

import kontr_pr_k28 as K
import kontr_pr_k51 as T
import kontr_pr_k56 as H56
import kontr_pr_k57 as H
import test_kontr_pr_k57_po_sigme as TS
from moex_volatility.kontr.pravila import otbor_po_itogu, pauza_bumagi, razryv_otkr, ves_dnya, ves_po_sigme

L, W = "L", "W"
B = H.BUMAGI


def kopiya(**atr):
    r = K.mut(razryv_otkr, "SILY = (", "SILY = (")
    r.__dict__.update(atr)
    return r


# ---- ves.po_sigme ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
TIK = [B[0], B[8], B[16]]
PLAN_S = {t: [L, L, L] for t in TIK}
KOMBI = [("obratno", 1.3), ("obratno", 3.0), ("pryamo", 1.3), ("pryamo", 3.0)]


def sc_sigme(modul):
    """Веса трёх бумаг (малая, медианная, большая σ) по дням при четырёх (знак, предел), исполнение 0."""
    return [[round(w, 9) for t in TIK for w in H56.vesa(H56.baru(H.seriya(PLAN_S, TS.AMP), TS.p_(z, c), es=(0,), modul=modul), 0, t)] for z, c in KOMBI]


def real_sigme():
    return [[round(TS.ozhidaemye(PLAN_S, TS.AMP, z, c, t, k), 9) for t in TIK for k in range(3)] for z, c in KOMBI]


STR_OBR = 'm / s if ps.znak == "obratno" else s / m'
MUT_S = {
    "den_D_v_sigme": lambda: kopiya(vsg=K.mut(ves_po_sigme, "sig, out = vn.sigma_dnej(d.cl, ps.okno), []", "sig, out = np.r_[vn.sigma_dnej(d.cl, ps.okno)[1:], np.nan], []")),
    "mediana_bez_samoj": lambda: kopiya(vsg=K.mut(ves_po_sigme, "    zs = stroka[np.isfinite(stroka)]\n", "    zs = stroka[np.isfinite(stroka)]\n    zs = np.delete(zs, int(np.argmin(np.abs(zs - s)))) if len(zs) > 1 and math.isfinite(s) else zs\n")),
    "znak_pereputan": lambda: kopiya(vsg=K.mut(ves_po_sigme, STR_OBR, 'm / s if ps.znak == "pryamo" else s / m')),
    "predel_ne_dejstvuet": lambda: kopiya(vsg=K.mut(ves_po_sigme, "return min(ps.predel, " + STR_OBR + ")", "return " + STR_OBR)),
}


def test_po_sigme_izvestnyj_otvet_na_nastoyashchem_kode():
    assert sc_sigme(razryv_otkr) == real_sigme()


@pytest.mark.parametrize("imya", sorted(MUT_S))
def test_mutanty_po_sigme(imya):
    assert sc_sigme(MUT_S[imya]()) != real_sigme()


def sc_posle_sigme(modul):
    """Вес дня 1 при `posle` и множителе `po_sigme` (комиссия 0,5 %, день 0 убыточен только с множителями): исход без множителя меняет вес дня 1 бумаги X с 4 на 40 (комиссия)."""
    X, Y = B[0], B[1]
    plan = {X: [L, L], Y: [W, L]}
    ves = {"mnozhitel": 1.0, "po_sigme": {"okno": 20, "znak": "obratno", "predel": 8.0}, "posle": {"ishod": "ubytok", "dnej": 1, "koef": 0.5}}
    x = H56.baru(H.seriya(plan, {X: 0.0005, Y: 0.05}), H.p_ves(ves, maks_signalov=2), comm=0.005, es=(0,), modul=modul)
    return [round(float(H56.stroki(x, 0, t)[1, 3]) / 0.01, 9) for t in (X, Y)]


def test_posle_s_po_sigme_ishod_s_mnozhitelem():
    assert sc_posle_sigme(razryv_otkr) == [round(0.5 * TS.ozhidaemye({B[0]: [L, L], B[1]: [W, L]}, {B[0]: 0.0005, B[1]: 0.05}, "obratno", 8.0, B[0], 1), 9),
                                           round(0.5 * TS.ozhidaemye({B[0]: [L, L], B[1]: [W, L]}, {B[0]: 0.0005, B[1]: 0.05}, "obratno", 8.0, B[1], 1), 9)]
    mut = kopiya(vd2=K.mut(ves_dnya, "vn.raschet(ryady[t], [s[:6]], comm)", "vn.raschet(ryady[t], [s[:5]], comm)"))
    assert sc_posle_sigme(mut) != sc_posle_sigme(razryv_otkr)


# ---- otbor_po_itogu -------------------------------------------------------------------------------------------------------------------------------------------------------------------
SC_OT = [([L, L, W, W, L], 2, K.COMM, [0, 1, 3, 4]), ([L] * 6 + [W, L], 2, K.COMM, [0, 1, 7]), ([L, L, L, W], 2, 0.0, [0, 1]), ([W, W, W], 1, 0.01, [0]), ([L, W, W], 1, K.COMM, [0, 2])]


def sc_otbor(modul):
    return [H56.dni_sdelok(H56.baru(H56.seriya({"AFLT": plan}), T.pravila(maks_signalov=5, otbor_po_itogu={"min_sdelok": m}), comm=comm, es=(0,), modul=modul), 0, "AFLT") for plan, m, comm, _ in SC_OT]


REAL_OT = [x[3] for x in SC_OT]
MUT_OT = {
    "den_D_v_itoge": lambda: kopiya(oi=K.mut(otbor_po_itogu, "do = dni < k", "do = dni <= k")),
    "itog_tolko_po_sostoyavshimsya": lambda: kopiya(oi=K.mut(otbor_po_itogu, "    return dni, res\n", "    keep = []\n    for i in range(len(dni)):\n        if mozhno((dni[keep], res[keep]), int(dni[i]), p.razryv_otkr.otbor_po_itogu.min_sdelok):\n            keep.append(i)\n    return dni[keep], res[keep]\n")),
    "nulevoj_itog_razreshaet": lambda: kopiya(oi=K.mut(otbor_po_itogu, "math.fsum(res[do].tolist()) > 0.0", "math.fsum(res[do].tolist()) >= 0.0")),
    "n_menshe_ili_ravno_m": lambda: kopiya(oi=K.mut(otbor_po_itogu, "int(do.sum()) < m", "int(do.sum()) <= m")),
    "itog_bez_komissii": lambda: kopiya(oi=K.mut(otbor_po_itogu, "float(x[2]) - float(x[3])", "float(x[2])")),
}


def test_otbor_izvestnyj_otvet_na_nastoyashchem_kode():
    assert sc_otbor(razryv_otkr) == REAL_OT


@pytest.mark.parametrize("imya", sorted(MUT_OT))
def test_mutanty_otbor(imya):
    assert sc_otbor(MUT_OT[imya]()) != REAL_OT


# ---- pauza_bumagi ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
STR_PAUZA = "            if not pb.razresheno(k, byli, r.pauza_bumagi):\n                continue\n            byli.append(k)\n"
KALENDAR = ("            cal = lambda j: int(vh.t[d.nach[j]] // vn.SUTKI)\n            if not pb.razresheno(cal(k), [cal(b) for b in byli], r.pauza_bumagi):\n"
            "                continue\n            byli.append(k)\n")


def sc_pauza(modul):
    return [H56.dni_sdelok(H56.baru(H56.seriya({"AFLT": [L] * 8}), T.pravila(maks_signalov=5, pauza_bumagi=k), es=(0,), modul=modul), 0, "AFLT") for k in (1, 2, 3)]


REAL_PAUZA = [[0, 2, 4, 6], [0, 3, 6], [0, 4]]
MUT_PAUZA = {
    "kalendarnye_dni": lambda: K.mut(razryv_otkr, STR_PAUZA, KALENDAR),
    "k_minus_1": lambda: kopiya(pb=K.mut(pauza_bumagi, "k - pauza <= b < k", "k - pauza + 1 <= b < k")),
    "propushchennye_signaly_prodlevayut": lambda: K.mut(razryv_otkr, STR_PAUZA, "            byli.append(k)\n            if not pb.razresheno(k, byli[:-1], r.pauza_bumagi):\n                continue\n"),
}


def test_pauza_izvestnyj_otvet_na_nastoyashchem_kode():
    assert sc_pauza(razryv_otkr) == REAL_PAUZA == [H.pauza_ruchnaya([True] * 8, k) for k in (1, 2, 3)]


@pytest.mark.parametrize("imya", sorted(MUT_PAUZA))
def test_mutanty_pauza(imya):
    assert sc_pauza(MUT_PAUZA[imya]()) != REAL_PAUZA
