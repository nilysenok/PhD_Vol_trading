"""K49, мутанты: подложенная ошибка (текстовая замена в модуле, `kontr_pr_k25.mutirovat`) должна ломать известный ответ; на настоящем коде ответ верен. Для каждого поля ≥ 2 мутантов:
`ves.po_sile` (σ по окну с днём D, без ограничения сверху, без нижней границы 1, граница `stupen` строгая, стороны порогов перепутаны); `uderzhanie_dnej` (выход по U при открытии за целью, выход на закрытии D+n−1,
цель не с первого бара дня, дни после D+1 не проверяются, новые сигналы при открытой позиции исполняются); `vtoroj_den` (условие по закрытию D+1, цепочка третьего дня, цель D не учитывается, открытие за целью
не отменяет сделку, граница нестрогая, своя сделка D+1 дублируется, `tolko` как `dobavit`, запрет коротких игнорируется)."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k28 as K
import kontr_pr_k48 as T48
import kontr_pr_k49 as T
from moex_volatility.kontr.pravila import razryv_otkr, uderzhanie, ves_po_sile as vps, vnutridnevnye as vn, vtoroj_den, zapret_korotkih as zk

VN, UD = T.VNIZ, T.U_DL
MAKS = {"ves": {"po_sile": {"maks": 1.5}}}


def s_mut(attr, mod, staroe, novoe):
    """Копия `razryv_otkr`, в которой модуль `attr` (`uz`, `vd`, `vps`) заменён мутантной копией `mod`."""
    r = K.mut(razryv_otkr, "SILY = (", "SILY = (")
    setattr(r, attr, K.mut(mod, staroe, novoe))
    return r


def tr(dd, p, modul, e=0, **kw):
    return [tuple(round(float(x), 9) for x in t) for t in T.sd(T.ist(dd, **kw), p, e, modul=modul)]


# ---- сценарии: функция (модуль razryv_otkr) → результат; ожидаемое значение — известный ответ -----------------------------------------------------------------------------------------------------------
def razmery(modul, pr_kw=MAKS, storony=None):
    out = []
    for s, side in (((2.7, -1), (3.0, -1), (3.0, 1)) if storony else ((1.95, -1), (3.0, -1), (3.0, 1))):
        p = T.pravila(pr_kw=pr_kw, okno=20, **({"porog_storon": storony} if storony else {}))
        x = T.sd(T.ist(T.dni20(s, side, T.pl(T.otkr(s, side)))), p, 0, modul=modul)
        out.append(round(x[0][5], 9))
    return out


def uderzh(modul, n, d7, d8=None):
    dn = T.dni(*([d7] + ([d8] if d8 else [])))
    return tr(dn, T.pravila(uderzhanie_dnej=n), modul)


def signaly_pri_pozicii(modul):
    return tr(T.dni(T.pl(93.0), T.pl(88.0)), T.pravila(uderzhanie_dnej=1, porog=0.5), modul)


def vtoroj(modul, dd, **kw):
    return tr(dd, T.pravila(**kw), modul)


def d_cel_den_d():
    d6 = T48.den(VN)
    return [d6[0], (VN, 98.7, VN, VN)] + d6[2:]


def rt(*x):
    return tuple(round(float(v), 9) for v in x)


def test_izvestnye_otvety_na_nastoyashchem_kode():
    assert razmery(razryv_otkr) == [1.3, 1.5, 1.5]
    assert uderzh(razryv_otkr, 1, T.pl(99.5)) == [rt(72, VN, 84, 99.5, 1)]
    assert uderzh(razryv_otkr, 2, T.pl(97.0), T.pl(97.5)) == [rt(72, VN, 107, 97.5, 1)]
    assert signaly_pri_pozicii(razryv_otkr) == [rt(72, VN, 95, 93.0, 1), rt(96, 88.0, 107, 88.0, 1)]
    assert vtoroj(razryv_otkr, T.dni(T.pl(97.0)), vtoroj_den="dobavit") == [rt(72, VN, 83, VN, 1), rt(84, 97.0, 95, 97.0, 1)]


def test_razmery_s_porogom_storon_na_nastoyashchem_kode():
    r = razmery(razryv_otkr, pr_kw={"ves": {"po_sile": {"maks": 1.9}}}, storony={"dlinnye": 2.5, "korotkie": 2.0})
    assert r == [pytest.approx(2.7 / 2.5), pytest.approx(3.0 / 2.5), pytest.approx(3.0 / 2.0)]       # покупка — порог 2,5, продажа — 2,0 (потолок 1,9 не достигнут)


# ---- ves.po_sile -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_mutant_sigma_po_oknu_s_dnem_d():
    m = s_mut("vps", vps, "vn.sigma_dnej(d.cl, OKNO)", "np.r_[vn.sigma_dnej(d.cl, OKNO)[1:], np.nan]")
    dn = T.dni20(1.95, -1, T.pl(T.otkr(1.95)), T.pl(T.otkr(1.95)))                              # D не последний день: σ следующего дня (окно с днём D) уже определена, но другая
    p = T.pravila(pr_kw=MAKS, okno=20)
    assert T.sd(T.ist(dn), p)[0][5] == pytest.approx(1.3) and T.sd(T.ist(dn), p, modul=m)[0][5] != pytest.approx(1.3)
    assert razmery(m) != [1.3, 1.5, 1.5]


def test_mutant_bez_ogranicheniya_sverhu():
    m = s_mut("vps", vps, "min(max(s / por, 1.0), ps.maks)", "max(s / por, 1.0)")
    assert razmery(m)[1] != 1.5 and razmery(m)[1] == pytest.approx(2.0)                          # s / p = 2 без потолка


def test_mutant_bez_nizhnej_granicy_1():
    ps = vps.PoSile(maks=1.5)
    m = K.mut(vps, "min(max(s / por, 1.0), ps.maks)", "min(s / por, ps.maks)")
    assert vps.mnozhitel(ps, 1.0, 1.5) == 1.0 and m.mnozhitel(ps, 1.0, 1.5) != 1.0


def test_mutant_granica_stupen_strogaya():
    ps = vps.PoSile(stupen=vps.Stupen(3.0, 2.0))
    m = K.mut(vps, "ps.stupen.mnozhitel if s >= ps.stupen.ot else 1.0", "ps.stupen.mnozhitel if s > ps.stupen.ot else 1.0")
    assert vps.mnozhitel(ps, 3.0, 1.5) == 2.0 and m.mnozhitel(ps, 3.0, 1.5) == 1.0


def test_mutant_storony_porogov_pereputany():
    m = s_mut("vps", vps, "r.porog_storon.dlinnye if t[4] > 0 else r.porog_storon.korotkie", "r.porog_storon.korotkie if t[4] > 0 else r.porog_storon.dlinnye")
    kw = dict(pr_kw={"ves": {"po_sile": {"maks": 1.9}}}, storony={"dlinnye": 2.5, "korotkie": 2.0})
    assert razmery(m, **kw) != razmery(razryv_otkr, **kw)


def test_mutant_porog_bloka_vmesto_storony():
    m = s_mut("vps", vps, "r.porog if r.porog_storon is None else", "r.porog if True else")
    kw = dict(pr_kw={"ves": {"po_sile": {"maks": 1.9}}}, storony={"dlinnye": 2.5, "korotkie": 2.0})
    assert razmery(m, **kw) != razmery(razryv_otkr, **kw)


def test_mutant_razmer_ne_umnozhaet_komissiyu():
    m = K.mut(vn, "kom[ie] += w * comm", "kom[ie] += comm")
    dn = T.dni20(1.95, -1, T.pl(T.otkr(1.95)))
    p = T.pravila(pr_kw=MAKS, okno=20)
    x = razryv_otkr.baru(T.ist(dn), "S1", p, (0,), ("AFLT",), K.COMM, 0, False, "osnovnaya", {"AFLT": (0, 300)})
    assert x[2][0]["AFLT"].sum() == pytest.approx(2 * 1.3 * K.COMM)                              # вход и выход, каждая × размер
    vh = T.ist(dn).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    assert m.raschet(vh, T.sd(T.ist(dn), p), K.COMM)[2].sum() != pytest.approx(2 * 1.3 * K.COMM)


# ---- uderzhanie_dnej -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_mutant_vyhod_po_u_pri_otkrytii_za_tselyu():
    m = s_mut("uz", uderzhanie, "return hit[0], hit[1], j", "return hit[0], U, j")
    assert uderzh(m, 1, T.pl(99.5)) != [rt(72, VN, 84, 99.5, 1)] and uderzh(m, 1, T.pl(99.5)) == [rt(72, VN, 84, UD, 1)]


def test_mutant_vyhod_na_zakrytii_d_plyus_n_minus_1():
    m = s_mut("uz", uderzhanie, "konec = min(k + n, d.n - 1)", "konec = min(k + n - 1, d.n - 1)")
    assert uderzh(m, 2, T.pl(97.0), T.pl(97.5)) != uderzh(razryv_otkr, 2, T.pl(97.0), T.pl(97.5)) == [rt(72, VN, 107, 97.5, 1)]
    assert uderzh(m, 1, T.pl(97.0)) == [rt(72, VN, 83, VN, 1)] != uderzh(razryv_otkr, 1, T.pl(97.0))


def test_mutant_cel_ne_s_pervogo_bara_dnya():
    m = s_mut("uz", uderzhanie, "urovni(vh, int(d.nach[j]), int(d.kon[j]), s, U, None, 0)", "urovni(vh, int(d.nach[j]) + 1, int(d.kon[j]), s, U, None, 0)")
    assert uderzh(m, 1, T.pl(99.5)) != uderzh(razryv_otkr, 1, T.pl(99.5))


def test_mutant_tolko_den_d_plyus_1_proveryaetsya():
    m = s_mut("uz", uderzhanie, "for j in range(k + 1, konec + 1):", "for j in range(k + 1, k + 2):")
    d8 = T.pl(97.5, b2=(97.5, 98.7, 97.4, 98.0))
    assert uderzh(razryv_otkr, 2, T.pl(97.0), d8) == [rt(72, VN, 98, UD, 1)] and uderzh(m, 2, T.pl(97.0), d8) != uderzh(razryv_otkr, 2, T.pl(97.0), d8)


def test_mutant_novye_signaly_pri_otkrytoj_pozitsii_ispolnyayutsya():
    m = K.mut(razryv_otkr, "if k <= zanyato:", "if False:")
    assert signaly_pri_pozicii(m) != signaly_pri_pozicii(razryv_otkr) and len(signaly_pri_pozicii(m)) == 3


# ---- vtoroj_den ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def dd_zakr_d1():
    """D+1 закрывается выше U, D — ниже; сделка второго дня есть (условие по D)."""
    return T.dni(T.pl(97.0, b11=(97.0, 99.0, 97.0, 98.9)))


def test_mutant_uslovie_po_zakrytiyu_d1():
    m = s_mut("vd", vtoroj_den, "return s * (vh.c[l] - U) < 0", "return s * (vh.c[int(d.kon[k + 1])] - U) < 0")
    ref = [rt(72, VN, 83, VN, 1), rt(84, 97.0, 95, UD, 1)]
    assert vtoroj(razryv_otkr, dd_zakr_d1(), vtoroj_den="dobavit") == ref and vtoroj(m, dd_zakr_d1(), vtoroj_den="dobavit") != ref


def test_mutant_cepochka_tretego_dnya():
    m = s_mut("vd", vtoroj_den, "        if t is not None:\n            out.append(t)", "        if t is not None:\n            out.append(t)\n            kand.append((k + 1, t[0], s, U))")
    dd = T.dni(T.pl(97.0), T.pl(97.0))
    ref = [rt(72, VN, 83, VN, 1), rt(84, 97.0, 95, 97.0, 1)]
    assert vtoroj(razryv_otkr, dd, vtoroj_den="dobavit") == ref
    got = vtoroj(m, dd, vtoroj_den="dobavit")
    assert got != ref and len(got) == 3 and got[2][0] == 96


def test_mutant_cel_dnya_d_ne_uchityvaetsya():
    m = s_mut("vd", vtoroj_den, " and urovni(vh, ie, l, s, U, None, 0) is None", "")
    dd = [K.pl(c) for c in K.ISTORIYA] + [d_cel_den_d(), T.pl(97.0)]
    assert vtoroj(razryv_otkr, dd, vtoroj_den="dobavit") == [rt(72, VN, 73, UD, 1)] and len(vtoroj(m, dd, vtoroj_den="dobavit")) == 2


def test_mutant_otkrytie_za_tselyu_ne_otmenyaet_sdelku():
    m = s_mut("vd", vtoroj_den, "if s * (vh.o[f] - U) >= 0:", "if False:")
    assert vtoroj(razryv_otkr, T.dni(T.pl(99.0)), vtoroj_den="tolko") == [] and len(vtoroj(m, T.dni(T.pl(99.0)), vtoroj_den="tolko")) == 1


def test_mutant_granica_otkrytiya_nestrogaya():
    m = s_mut("vd", vtoroj_den, "if s * (vh.o[f] - U) >= 0:", "if s * (vh.o[f] - U) > 0:")
    assert vtoroj(razryv_otkr, T.dni(T.pl(UD)), vtoroj_den="tolko") == [] and len(vtoroj(m, T.dni(T.pl(UD)), vtoroj_den="tolko")) == 1


def test_mutant_svoya_sdelka_d1_dublirovalas():
    m = s_mut("vd", vtoroj_den, "if k + 1 >= d.n or k + 1 in svoi or not", "if k + 1 >= d.n or not")
    dd = T.dni(T.pl(93.0))
    assert vtoroj(razryv_otkr, dd, porog=0.5, vtoroj_den="dobavit") == vtoroj(razryv_otkr, dd, porog=0.5) and len(vtoroj(m, dd, porog=0.5, vtoroj_den="dobavit")) == 3


def test_mutant_tolko_kak_dobavit():
    m = K.mut(razryv_otkr, 'out = vt if r.vtoroj_den == "tolko" else out + vt', "out = out + vt")
    dd = T.dni(T.pl(97.0))
    assert vtoroj(razryv_otkr, dd, vtoroj_den="tolko") == [rt(84, 97.0, 95, 97.0, 1)] and vtoroj(m, dd, vtoroj_den="tolko") != vtoroj(razryv_otkr, dd, vtoroj_den="tolko")


def test_mutant_zapret_korotkih_ignoriruetsya_vo_vtoroj_den(tmp_path, monkeypatch):
    f = tmp_path / "z.csv"
    f.write_text("data_nachala,data_konca,chto,istochnik\n2030-01-09,2030-01-09,x,y\n", encoding="utf-8")
    monkeypatch.setattr(zk, "FAJL", f)
    zk._chitat.cache_clear()
    datas = list(pd.date_range("2030-01-02", periods=8))
    dd = [K.pl(c) for c in K.ISTORIYA] + [K.pl(T.VVERH), K.pl(104.0)]
    m = s_mut("vd", vtoroj_den, "(s < 0 and zk_ok is not None and not zk_ok[j])", "False")
    kw = dict(vtoroj_den="tolko", zapret_korotkih=True)
    assert tr(dd, T.pravila(**kw), razryv_otkr, datas=datas) == [] and len(tr(dd, T.pravila(**kw), m, datas=datas)) == 1
    zk._chitat.cache_clear()
