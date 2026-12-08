"""K56, мутанты: подложенная ошибка (текстовая замена в модуле, `kontr_pr_k25.mutirovat`) должна ломать известный ответ; на настоящем коде ответ верен. ≥ 3 мутанта на поле:
`ves.na_den` (n до отбора `zapas_do_celi`, предел не действует, n всегда 1, n + 1); `razryv_otkr.cel2` (остаток закрыт на U1, остаток с полным весом — комиссия остатка лишняя, комиссия остатка дважды,
сделка не одна, U2 ищется после бара U1, запас считается до U2); `ves.posle` (день D в своём исходе, «любой из k», нулевой исход как убыток и как прибыль, исход без комиссии). Источник строится заново на каждый прогон."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k49 as T49
import kontr_pr_k55 as H55
import kontr_pr_k56 as H
import test_kontr_pr_k56_cel2 as TC
import test_kontr_pr_k56_na_den as TN
from moex_volatility.kontr.pravila import cel2, razryv_otkr, ves_dnya, ves_na_den, ves_posle, vnutridnevnye


def kopiya(**atr):
    r = K.mut(razryv_otkr, "SILY = (", "SILY = (")
    r.__dict__.update(atr)
    return r


def vd_kopiya(**atr):
    v = K.mut(ves_dnya, "def nuzhen(p):", "def nuzhen(p):")
    v.__dict__.update(atr)
    return v


# ---- ves.na_den ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
def sc_na_den(modul):
    """(1) четыре сигнала, запас отсекает две сделки: (строк у четырёх бумаг, веса первых двух); (2) n = 1…5 в разные дни: вес бумаги AFLT по дням."""
    o3, o16 = T49.otkr(3.0), T49.otkr(1.6)
    porog = ((101.0 - o3) / 2 / o3 * 100.0 + (101.0 - o16) / 2 / o16 * 100.0) / 2
    dni = H.seriya({t: [("L", 3.0 if i < 2 else 1.6)] for i, t in enumerate(H.BUMAGI[:4])})
    a = H.baru(dni, H.p_ves({"na_den": {"byudzhet": 5.0, "predel": 5.0}}, zapas_do_celi=porog), modul=modul)
    b = H.baru(H.seriya(TN.plan_n()), H.p_ves(TN.NA), modul=modul)
    return [len(H.stroki(a, 0, t)) for t in H.BUMAGI[:4]], [H.vesa(a, 0, t) for t in H.BUMAGI[:2]], H.vesa(b, 0, "AFLT")


REAL_N = ([1, 1, 0, 0], [[2.5], [2.5]], [3.0, 2.5, 1.666666667, 1.25, 1.0])
STR_ZAPAS = "            continue\n        ix, px = x, vh.c[x]"
MUT_N = {
    "n_do_otbora_zapas": lambda: K.mut(razryv_otkr, STR_ZAPAS, "            out.append((ie, vh.o[ie] if pe is None else pe, x, vh.c[x], s, 0.0))\n" + STR_ZAPAS),      # отсечённая сделка остаётся в n, но с нулевым весом
    "predel_ne_dejstvuet": lambda: kopiya(vd2=vd_kopiya(vnd=K.mut(ves_na_den, "min(nd.predel, nd.byudzhet / n)", "nd.byudzhet / n"))),
    "n_vsegda_1": lambda: kopiya(vd2=K.mut(ves_dnya,"out[k] = out.get(k, 0) + 1\n    return out\n\n\ndef ishody", "out[k] = 1\n    return out\n\n\ndef ishody")),
    "n_plyus_odin": lambda: kopiya(vd2=vd_kopiya(vnd=K.mut(ves_na_den, "nd.byudzhet / n)", "nd.byudzhet / (n + 1))"))),
}


def test_na_den_izvestnyj_otvet_na_nastoyashchem_kode():
    assert sc_na_den(razryv_otkr) == REAL_N


@pytest.mark.parametrize("imya", sorted(MUT_N))
def test_mutanty_na_den(imya):
    assert sc_na_den(MUT_N[imya]()) != REAL_N


# ---- cel2 -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def sc_cel2(modul):
    """Для двух сценариев (U1 и U2 в разных барах; оба в одном баре) и обоих исполнений: (доход, комиссия по барам, комиссия сделки, число строк, позиция) — округление 12 знаков."""
    out = []
    for imya in ("U1_i_U2_v_raznyh_barah", "U2_v_tom_zhe_bare"):
        for e in (0, 1):
            r = K.baru(T49.ist(TC.dd(TC.SC[imya][0])), TC.p_(0.5, 1.0), modul, es=(e,))
            gro, kom, sd, pos = r[1][e]["AFLT"], r[2][e]["AFLT"], r[3][e]["AFLT"][0], r[0][e]["AFLT"]
            out.append((round(float(gro.sum()), 12), round(float(kom.sum()), 12), round(float(sd[:, 3].sum()), 12), len(sd), tuple(np.round(pos[72:84], 12))))
    return out


def real_cel2():
    out = []
    for imya in ("U1_i_U2_v_raznyh_barah", "U2_v_tom_zhe_bare"):
        for e in (0, 1):
            gro, pos, kom = TC.ozhidanie(e, TC.SC[imya], 0.5)
            out.append((round(gro, 12), round(float(kom.sum()), 12), round(2 * K.COMM, 12), 1, tuple(np.round(pos[72:84], 12))))
    return out


def test_cel2_izvestnyj_otvet_na_nastoyashchem_kode():
    assert sc_cel2(razryv_otkr) == real_cel2()


STR_OST = "b2, p2 = urovni(vh, hit[0], x, s, U2, None, 0) or (x, vh.c[x])"
MUT_C = {
    "ostatok_na_U1": lambda: kopiya(c2=K.mut(cel2, STR_OST, "b2, p2 = hit")),
    "ostatok_s_polnym_vesom": lambda: kopiya(c2=K.mut(cel2, "(ie, pe, b2, p2, s, 1.0 - dolya, True)", "(ie, pe, b2, p2, s, 1.0, True)")),
    "komissiya_ostatka_dvazhdy": lambda: kopiya(vn=K.mut(vnutridnevnye, "tr[-1][3] + kk)", "tr[-1][3] + 2 * kk)")),
    "sdelka_ne_odna": lambda: kopiya(vn=K.mut(vnutridnevnye, "prod = len(vv) > 1 and vv[1]", "prod = False")),
    "U2_posle_bara_U1": lambda: kopiya(c2=K.mut(cel2, STR_OST, "b2, p2 = urovni(vh, hit[0] + 1, x, s, U2, None, 0) or (x, vh.c[x])")),
}


@pytest.mark.parametrize("imya", sorted(MUT_C))
def test_mutanty_cel2(imya):
    assert sc_cel2(MUT_C[imya]()) != real_cel2()


def est_zapas(modul):
    """e = 1, запас до U1 = 1,2045 %, до U2 (x = 1) — около 2,2 %: порог 1,2 — сделка есть, порог 1,5 — нет."""
    return tuple(H55.H.vhod(H55.dd_zapas(98.98, 99.50, 98.80), H55.p_zapas(x, cel2={"dolya": 0.5, "cel": 1.0}), 1, modul=modul) is not None for x in (1.2, 1.5))


def test_mutant_zapas_do_U2_menyaet_otbor():
    assert est_zapas(razryv_otkr) == (True, False)
    assert est_zapas(K.mut(razryv_otkr, "zdc.otkryvat(r.zapas_do_celi, vh.o[ie] if pe is None else pe, U, s)",
                           "zdc.otkryvat(r.zapas_do_celi, vh.o[ie] if pe is None else pe, c2.uroven2(vh.o[f], cp, r.cel2) if r.cel2 is not None else U, s)")) == (True, True)


# ---- ves.posle ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
SC_P = [("ubytok", 1, ["L", "L", "W", "L", "W", "W"], K.COMM), ("ubytok", 2, ["L", "L", "W", "L", "W", "W"], K.COMM), ("ubytok", 1, ["L", "W"], 0.0), ("pribyl", 1, ["L", "W"], 0.0), ("ubytok", 1, ["L", "L"], K.COMM)]


def sc_posle(modul):
    out = []
    for ishod, k, plan, comm in SC_P:
        x = H.baru(H.seriya({"AFLT": plan}), H.p_ves({"mnozhitel": 1.0, "posle": {"ishod": ishod, "dnej": k, "koef": 0.5}}, maks_signalov=5), comm=comm, es=(0,), modul=modul)
        out.append(tuple(float(x[0][0]["AFLT"][(H.D0 + i) * H.NB]) for i in range(len(plan))))
    return out


REAL_P = [(1, .5, .5, 1, .5, 1), (1, 1, .5, 1, 1, 1), (1, 1), (1, 1), (1, .5)]
MUT_P = {
    "den_D_v_svoem_ishode": lambda: kopiya(vd2=vd_kopiya(vpo=K.mut(ves_posle, "pred = dni[i - po.dnej:i] if i >= po.dnej else []", "pred = dni[i - po.dnej + 1:i + 1] if i + 1 >= po.dnej else []"))),
    "lyuboj_iz_k": lambda: kopiya(vd2=vd_kopiya(vpo=K.mut(ves_posle, "all(znak(ishody[x]) for x in pred)", "any(znak(ishody[x]) for x in pred)"))),
    "nulevoj_ishod_ubytok": lambda: kopiya(vd2=vd_kopiya(vpo=K.mut(ves_posle, "(lambda x: x < 0) if po.ishod", "(lambda x: x <= 0) if po.ishod"))),
    "nulevoj_ishod_pribyl": lambda: kopiya(vd2=vd_kopiya(vpo=K.mut(ves_posle, "else (lambda x: x > 0)", "else (lambda x: x >= 0)"))),
    "ishod_bez_komissii": lambda: kopiya(vd2=K.mut(ves_dnya, "(float(x[2]) - float(x[3]))", "float(x[2])")),
}


def test_posle_izvestnyj_otvet_na_nastoyashchem_kode():
    assert sc_posle(razryv_otkr) == REAL_P


@pytest.mark.parametrize("imya", sorted(MUT_P))
def test_mutanty_posle(imya):
    assert sc_posle(MUT_P[imya]()) != REAL_P
