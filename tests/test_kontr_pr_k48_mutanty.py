"""K48, мутанты (подложенные ошибки): сценарии с известным ответом (правильный результат доказан тестами `_zapret.py`, `_storony.py`, `_diapazon.py`) обязаны на мутантной копии модуля дать ДРУГОЙ результат;
на настоящем модуле сценарий даёт ожидаемое. Поля: `zapret_korotkih` (5 мутантов), `porog_storon` (3), `filtr_dlinnyh` (7), `diapazon` (8)."""
import math

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k42 as T42
import kontr_pr_k47 as T7
import kontr_pr_k48 as T
import test_kontr_pr_k48_diapazon as TD
import test_kontr_pr_k48_storony as TS
from kontr_pr_k25 import mutirovat
from moex_volatility.kontr.pravila import diapazon, razryv_otkr, storony, vnutridnevnye as vn, zapret_korotkih as zk

PZ = T.S1(zapret_korotkih=True)


def kopiya(**podmena):
    """Копия `razryv_otkr` без изменений в тексте, в которой подменены ссылки на модули (`zk`, `st`, `dg`) на мутантные."""
    m = mutirovat(razryv_otkr, "from . import ili as il", "from . import ili as il")
    for k, v in podmena.items():
        setattr(m, k, v)
    return m


def vn_s(st=None, staroe="from . import oborot, signaly, storony", novoe=None):
    """Копия `vnutridnevnye` (при st — со ссылкой `storony` на мутантный модуль; при `novoe` — с текстовой заменой staroe → novoe)."""
    m = mutirovat(vn, staroe, novoe or staroe)
    if st is not None:
        m.storony = st
    return m


# ---------- zapret_korotkih ----------
def stsenarii_zapret(m):
    out = []
    for X in ("2022-02-23", "2022-02-24", "2022-03-15", "2022-05-31", "2022-06-01"):
        out.append(T.sdelki(T.ist_dat(T.dni_zakr(K.ISTORIYA, T7.kr()), X), PZ, modul=m))
    out.append(T.sdelki(T.ist_dat(T.dni_zakr(K.ISTORIYA, T7.dl()), "2022-03-15"), PZ, modul=m))
    return out


MUT_ZAPRET = {
    "konec_perioda_ne_vklyuchen": ("zk", "(dni >= a) & (dni <= b)", "(dni >= a) & (dni < b)"),
    "nachalo_perioda_ne_vklyucheno": ("zk", "(dni >= a) & (dni <= b)", "(dni > a) & (dni <= b)"),
    "sdvig_na_den": ("zk", "dni = vh.t[d.nach] // vn.SUTKI", "dni = vh.t[d.nach] // vn.SUTKI - 1"),
    "ne_primenyaetsya": ("ro", "if r.zapret_korotkih:", "if False:"),
    "otbirayutsya_dlinnye_vmesto_korotkih": ("ro", "kr = kr & zk.maska(vh, d)", "dl = dl & zk.maska(vh, d)"),
}


def test_zapret_nastoyashchij_modul_dayut_ozhidaemoe():
    s = stsenarii_zapret(razryv_otkr)
    assert [len(x) for x in s] == [1, 0, 0, 0, 1, 1]


@pytest.mark.parametrize("imya", sorted(MUT_ZAPRET))
def test_mutant_zapret_padaet(imya):
    gde, staroe, novoe = MUT_ZAPRET[imya]
    m = kopiya(zk=mutirovat(zk, staroe, novoe)) if gde == "zk" else mutirovat(razryv_otkr, staroe, novoe)
    assert stsenarii_zapret(m) != stsenarii_zapret(razryv_otkr)


# ---------- porog_storon ----------
def stsenarii_porog(m):
    out = []
    for ps in ((TS.Z + 0.1, TS.Z - 0.1), (TS.Z - 0.1, TS.Z + 0.1)):
        p = T.S1(porog_storon={"dlinnye": ps[0], "korotkie": ps[1]}, porog=50.0)
        for O in (TS.VVERH, TS.VNIZ):
            out.append(T.sdelki(K.istochnik(T.dni_zakr(K.ISTORIYA, T.den(O))), p, modul=m))
    ili = {"sila": "polosa_doh", "okno": 5, "porog": 9.0}
    for o in np.linspace(80.0, 140.0, 61):
        ist = K.istochnik(T42.dni_doh(float(o)))
        p = T.S1(porog=9.0, ili=ili, porog_storon={"dlinnye": 1.0, "korotkie": 2.0})
        out.append(T.sdelki(ist, p, modul=m))
    return out


MUT_PS = {
    "storony_perepytany": ("return s(r.porog_storon.dlinnye)[0], s(r.porog_storon.korotkie)[1]", "return s(r.porog_storon.korotkie)[0], s(r.porog_storon.dlinnye)[1]"),
    "porog_bloka_ne_zamenyaetsya": ("replace(r, porog=porog, porog_storon=None, ili=i)", "replace(r, porog_storon=None, ili=i)"),
    "porog_ili_ne_zamenyaetsya": ("i = None if r.ili is None else replace(r.ili, porog=porog)", "i = r.ili"),
}


def test_porog_storon_nastoyashchij_modul_dayut_ozhidaemoe():
    s = stsenarii_porog(razryv_otkr)
    assert [[x[4] for x in a] for a in s[:4]] == [[-1], [], [], [1]]                  # порог (длинные, короткие) = (Z+0,1; Z−0,1): продажа есть, покупки нет; наоборот — зеркально
    assert sum(1 for a in s[4:] if a) >= 2


@pytest.mark.parametrize("imya", sorted(MUT_PS))
def test_mutant_porog_storon_padaet(imya):
    staroe, novoe = MUT_PS[imya]
    m = kopiya(st=mutirovat(storony, staroe, novoe))
    assert stsenarii_porog(m) != stsenarii_porog(razryv_otkr)


# ---------- filtr_dlinnyh ----------
def stsenarii_filtr(mv):
    """Сделки через допуск `mv.dopusk` (mv — копия `vnutridnevnye`): trend (в т. ч. закрытие D = 130, равенство, продажа при запрете покупки), rynok (в т. ч. индекс D = 5000)."""
    out = [TS.trend(TS.H_VYSHE, T7.dl(b11=(95.2, 131.0, 95.1, 130.0)), vn_mod=mv), TS.trend(TS.H_NIZHE, T7.dl(), vn_mod=mv), TS.trend(TS.H_NIZHE, T7.kr(), vn_mod=mv),
           TS.trend(TS.H_RAVNO, T7.dl(), vn_mod=mv), TS.trend(TS.H_VYSHE, T7.dl(b11=(95.2, 95.4, 80.0, 80.0)), vn_mod=mv)]
    for ind in (TS.IND_VYSHE, TS.IND_NIZHE, TS.IND_VYSHE[:-1] + [5000.0], TS.IND_NIZHE[:-1] + [5000.0]):
        out += [TS.rynok(ind, T7.dl(), vn_mod=mv), TS.rynok(ind, T7.kr(), vn_mod=mv)]
    return out


MUT_STORONY = {
    "trend_okno_vklyuchaet_den_D": ("vn.okna(d.cl, f.okno).mean(axis=1)", "vn.okna(np.r_[d.cl[1:], d.cl[-1]], f.okno).mean(axis=1)"),
    "trend_okno_sdvinuto_nazad": ("vn.okna(d.cl, f.okno).mean(axis=1)", "vn.okna(np.r_[np.nan, d.cl[:-1]], f.okno).mean(axis=1)"),
    "trend_nestrogoe_sravnenie": ("[:-1]] > vn.okna", "[:-1]] >= vn.okna"),
    "rynok_nizhe_vmesto_vyshe": ('rezhim="vyshe"', 'rezhim="nizhe"'),
}
MUT_VN = {
    "filtr_na_obe_storony": ("ok_l = ok_l & storony.filtr(ist, vh, p, den)", "ok_l = ok_l & storony.filtr(ist, vh, p, den)\n        ok_s = ok_s & storony.filtr(ist, vh, p, den)"),
    "filtr_na_prodazhi_vmesto_pokupok": ("ok_l = ok_l & storony.filtr(ist, vh, p, den)", "ok_s = ok_s & storony.filtr(ist, vh, p, den)"),
    "filtr_ne_primenyaetsya": ("if p.razryv_otkr is not None and p.razryv_otkr.filtr_dlinnyh is not None:", "if False:"),
}


def test_filtr_nastoyashchij_modul_dayut_ozhidaemoe():
    s = stsenarii_filtr(vn)
    assert [len(x) for x in s[:5]] == [1, 0, 1, 0, 1]
    assert [len(x) for x in s[5:]] == [1, 1, 0, 1, 1, 1, 0, 1]                        # rynok: покупка и продажа при индексе выше / ниже средней (день D индекса не влияет)


@pytest.mark.parametrize("imya", sorted(MUT_STORONY))
def test_mutant_filtr_storony_padaet(imya):
    staroe, novoe = MUT_STORONY[imya]
    assert stsenarii_filtr(vn_s(mutirovat(storony, staroe, novoe))) != stsenarii_filtr(vn)


@pytest.mark.parametrize("imya", sorted(MUT_VN))
def test_mutant_filtr_dopusk_padaet(imya):
    staroe, novoe = MUT_VN[imya]
    assert stsenarii_filtr(vn_s(staroe=staroe, novoe=novoe)) != stsenarii_filtr(vn)


# ---------- diapazon ----------
def stsenarii_diapazon(m):
    c = [x[0][3] for x in TD.istoriya()]
    z = abs(math.log(104.0 / c[-1])) / TD.sigma20(c)
    zd = abs(math.log(97.0 / c[-1])) / TD.sigma20(c)
    sd = lambda O, p, dni=None: T.sdelki(K.istochnik((TD.istoriya() if dni is None else dni) + [T.den(O)]), p, modul=m)
    ploskaya, malo = [TD.den_hl(100.0, 101.0, 99.0)] * TD.N, [TD.den_hl(100.0, 101.0, 99.0)] * 6
    return [sd(104.0, T.diap()), sd(97.0, T.diap()), sd(103.0, T.diap()), sd(98.0, T.diap()), sd(103.0001, T.diap()), sd(97.9999, T.diap()), sd(104.0, T.diap(okno=6)), sd(97.0, T.diap(okno=6)),
            sd(104.0, T.diap(porog=z * 0.999)), sd(104.0, T.diap(porog=z * 1.001)), sd(97.0, T.diap(porog=zd * 0.999)), sd(97.0, T.diap(porog=zd * 1.001)), sd(104.0, T.diap(porog=1.0), ploskaya),
            sd(104.0, T.diap(porog=0.0), ploskaya), sd(104.0, T.diap(porog=0.0), malo)]


MUT_DIAP = {
    "okno_vklyuchaet_den_D_maksimum": ("np.maximum.reduceat(vh.h, d.nach), r.okno", "np.r_[np.maximum.reduceat(vh.h, d.nach)[1:], np.maximum.reduceat(vh.h, d.nach)[-1]], r.okno"),
    "okno_vklyuchaet_den_D_minimum": ("np.minimum.reduceat(vh.l, d.nach), r.okno", "np.r_[np.minimum.reduceat(vh.l, d.nach)[1:], np.minimum.reduceat(vh.l, d.nach)[-1]], r.okno"),
    "okno_sdvinuto_nazad": ("np.maximum.reduceat(vh.h, d.nach), r.okno", "np.r_[np.nan, np.maximum.reduceat(vh.h, d.nach)[:-1]], r.okno"),
    "granica_nestrogaya": ("dl, kr = O < lmin, O > hmax", "dl, kr = O <= lmin, O >= hmax"),
    "storony_perepytany": ("dl, kr = O < lmin, O > hmax", "dl, kr = O > hmax, O < lmin"),
    "sigma_po_okno_diapazona": ("vn.sigma_dnej(d.cl, SIGMA_OKNO)", "vn.sigma_dnej(d.cl, r.okno)"),
    "porog_nol_trebuet_sigma": ("if r.porog > 0:", "if True:"),
    "razmer_bez_modulya": ("np.abs(np.log(O / np.r_[np.nan, d.cl[:-1]]))", "np.log(O / np.r_[np.nan, d.cl[:-1]])"),
}


def test_diapazon_nastoyashchij_modul_dayut_ozhidaemoe():
    s = stsenarii_diapazon(razryv_otkr)
    assert [len(x) for x in s] == [1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1]


@pytest.mark.parametrize("imya", sorted(MUT_DIAP))
def test_mutant_diapazon_padaet(imya):
    staroe, novoe = MUT_DIAP[imya]
    m = kopiya(dg=mutirovat(diapazon, staroe, novoe))
    assert stsenarii_diapazon(m) != stsenarii_diapazon(razryv_otkr)
