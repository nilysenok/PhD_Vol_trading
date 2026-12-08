"""K61, мутанты (подложенные ошибки): каждая правка текста кода меняет наблюдаемый результат сценария хотя бы на одной проверке — тест падает на мутанте и проходит на настоящем коде.
`dobor`: добор в баре входа, добор позже бара 16:00, два добора, L и цель в одном баре, уровень от открытия дня вместо E, всегда по уровню (без «открытие за уровнем»), без комиссии добавленной части,
позиция добавленной части затирает основную, добавленная часть — отдельная сделка, бар входа сделки заменён баром добора; `tolpa`: во все дни, слабейшие вместо сильнейших, запас до выбора, ранг по разрыву в цене
вместо |z|, ничья по порядку состава вместо алфавита."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k49 as T49
import kontr_pr_k51 as T
import kontr_pr_k61 as H
from moex_volatility.kontr.pravila import dobor, razryv_otkr, tolpa, vnutridnevnye as vn

VN, U = T49.VNIZ, T49.U_DL
L = H.uroven(0.5)
DOB = {"shag": 0.5, "dolya": 0.3}
B = H.BUMAGI


def bar(o=None, h=None, l=None, c=None):
    o = VN if o is None else o
    return (o, o if h is None else h, o if l is None else l, o if c is None else c)


def dnya():
    """Дни D (n баров в дне): касание, открытие за уровнем, бар входа, 16:00 / 16:10, два касания, L и цель в одном баре, цель раньше L, E ≠ O (e = 1)."""
    E = VN - 0.5
    L1 = E - 0.5 * H.G
    return [(H.den(b2=bar(l=L - 0.1)), None), (H.den(b2=bar(o=L - 1.0, l=L - 2.0, h=L - 0.5, c=L - 1.5)), None), (H.den(b0=bar(l=L - 1.0), b1=bar(l=L - 1.0)), None),
            (H.den(n=40, b37=bar(l=L - 0.1)), 40), (H.den(n=40, b38=bar(l=L - 0.1)), 40), (H.den(b2=bar(l=L - 0.1), b3=bar(l=L - 5.0)), None),
            (H.den(b3=bar(h=U + 0.1, l=L - 0.1)), None), (H.den(b2=bar(h=U + 0.1), b3=bar(l=L - 0.1)), None),
            (H.den(b1=bar(o=E, h=E, l=E, c=E), b2=bar(o=E, h=E, l=(L1 + L) / 2, c=E), b3=bar(o=E, h=E, l=L1 - 0.01, c=E)), None)]


def stsenarij_dobor(modul):
    out = []
    for d, n in dnya():
        for e in (0, 1):
            out.append([tuple(float(y) for y in s) for s in H.sdelki(H.dni(d, n), H.pravila(DOB), e, modul)])
    return out


def stsenarij_raschet(vn_mod):
    """(pos, gross, kom, сделки) мутантного `raschet` по сделкам настоящего кода: касание на баре 2."""
    d = H.dni(H.den(b2=bar(l=L - 0.1, c=VN - 0.3)))
    vh = K.istochnik(d).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    x = vn_mod.raschet(vh, H.sdelki(d, H.pravila(DOB), 0), K.COMM)
    return [a.tolist() for a in x]


def mut_dobor(staroe, novoe):
    """Копия `razryv_otkr` с мутантной копией `dobor` (правка текста `dobor.py`)."""
    return H.kopiya(razryv_otkr, db=H.kopiya(dobor, staroe, novoe))


RAZR = "out.append((dbr[0], dbr[1], ix, px, s, r.dobor.dolya, True))"
DOBOR_MUTANTY = {
    "v_bare_vhoda": mut_dobor("range(ie + 1,", "range(ie,"),
    "pozzhe_16_00": mut_dobor("min(x, posl, x if hit is None else hit[0] - 1)", "min(x, x if hit is None else hit[0] - 1)"),
    "dva_dobora": H.kopiya(razryv_otkr, RAZR, RAZR + "\n            " + RAZR),
    "cel_i_L_v_odnom_bare": mut_dobor("hit[0] - 1", "hit[0]"),
    "uroven_ot_otkrytiya_dnya": H.kopiya(razryv_otkr, "vh.o[ie] if pe is None else pe, abs(vh.o[f] - cp), s, hit, r.dobor)", "vh.o[f], abs(vh.o[f] - cp), s, hit, r.dobor)"),
    "vsegda_po_urovnyu": mut_dobor("return b, (vh.o[b] if s * (vh.o[b] - L) <= 0 else L)", "return b, L"),
}
RASCHET_MUTANTY = {
    "bez_komissii_dobavlennoj_chasti": ("kom[ie] += w * comm", "kom[ie] += 0.0 if prod else w * comm"),
    "bez_komissii_vyhoda_chasti": ("kom[ix] += w * comm", "kom[ix] += 0.0 if prod else w * comm"),
    "pozitsiya_zatiraet": ("pos[ie:(n if ix is None else ix)] += w * s", "pos[ie:(n if ix is None else ix)] = w * s"),
    "chast_otdelnaya_sdelka": ("tr[-1] = (tr[-1][0], float(s), tr[-1][2] + g, tr[-1][3] + kk)", "tr.append((ie, float(s), g, kk))"),
    "bar_vhoda_po_dobavlennoj_chasti": ("tr[-1] = (tr[-1][0], float(s)", "tr[-1] = (ie, float(s)"),
}


def test_nastoyashchij_kod_daet_izvestnye_otvety():
    real = stsenarij_dobor(razryv_otkr)
    assert real[0][1][:2] == (H.BAR_D + 2, L) and [len(x) for x in real] == [2, 2, 2, 2, 2, 1, 2, 2, 1, 1, 2, 2, 1, 1, 1, 1, 2, 2]
    r = stsenarij_raschet(vn)
    assert len(r[3]) == 1 and r[3][0][0] == H.BAR_D and max(r[0]) == pytest.approx(1.3)


@pytest.mark.parametrize("imya", sorted(DOBOR_MUTANTY))
def test_mutant_dobor_padaet(imya):
    assert stsenarij_dobor(DOBOR_MUTANTY[imya]) != stsenarij_dobor(razryv_otkr)


@pytest.mark.parametrize("imya", sorted(RASCHET_MUTANTY))
def test_mutant_raschet_dobavlennoj_chasti_padaet(imya):
    assert stsenarij_raschet(H.kopiya(vn, *RASCHET_MUTANTY[imya])) != stsenarij_raschet(vn)


# ---- tolpa ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def p(**kw):
    return T49.pravila(**{**T.blok20(), "maks_signalov": 5, **kw})


def stsenarij_tolpa(modul):
    z = H.tikery_po_z([3.1, 3.5, 2.9, 3.3, 3.0, 3.4, 3.2])
    tie = {t: 3.0 for t in B[:7]}
    z2, amp2 = H.tikery_po_z([2.0, 1.6, 1.7, 1.8, 1.9, 1.6, 1.7, 3.0]), {B[0]: 6.0, B[7]: 0.2}
    out = []
    for e in (0, 1):
        out += [H.torg(H.mir(z), p(tolpa={"brat": 2}), e, modul), H.torg(H.mir(dict(list(z.items())[:3])), p(tolpa={"brat": 1}), e, modul),       # людный и обычный день
                H.torg(H.mir(tie), p(tolpa={"brat": 2}), e, modul), H.torg(H.mir(z2, amp2), p(tolpa={"brat": 1}), e, modul),
                H.torg(H.mir(z2, amp2), p(tolpa={"brat": 1}, zapas_do_celi=0.5), e, modul), H.torg(H.mir(z2, amp2), p(tolpa={"brat": 2}, zapas_do_celi=0.5), e, modul)]
    return out


def mut_tolpa(staroe, novoe, **zamena):
    return H.kopiya(razryv_otkr, tl=H.kopiya(tolpa, staroe, novoe), **zamena)


PRIVYAZKA = "ok = ok | tl.maska(vh, r, p.napravleniya)"
ZAPAS = "sv[t] = (vh, d, m)"
TOLPA_MUTANTY = {
    "slabejshie_vmesto_silnejshih": mut_tolpa("sorted(a)[:brat]", "sorted(a, reverse=True)[:brat]"),
    "rang_po_razmeru_razryva": mut_tolpa(" / vn.sigma_dnej(d.cl, OKNO)", ""),
    "nichya_po_obratnomu_alfavitu": mut_tolpa("sorted(a)[:brat]", "sorted(a, key=lambda q: (q[0], tuple(-ord(c) for c in q[1])))[:brat]"),
    "zapas_do_vybora": H.kopiya(razryv_otkr, ZAPAS, "sv[t] = (vh, d, m & (0.5 * np.abs(np.r_[np.nan, d.cl[:-1]] - vh.o[d.nach]) / vh.o[d.nach] * 100.0 >= (0.0 if r.zapas_do_celi is None else r.zapas_do_celi)))"),
}


def test_mutant_tolpa_vo_vse_dni_padaet():
    mut = H.kopiya(razryv_otkr, PRIVYAZKA, "ok = tl.maska(vh, r, p.napravleniya)", tl=H.kopiya(tolpa, "if chislo.get(den, 0) > maks:", "if True:"))
    assert stsenarij_tolpa(mut) != stsenarij_tolpa(razryv_otkr)


@pytest.mark.parametrize("imya", sorted(TOLPA_MUTANTY))
def test_mutant_tolpa_padaet(imya):
    assert stsenarij_tolpa(TOLPA_MUTANTY[imya]) != stsenarij_tolpa(razryv_otkr)


def test_stsenarij_tolpa_nastoyashchij_kod_izvestnyj_otvet():
    real = stsenarij_tolpa(razryv_otkr)
    assert real[0] == {B[1]: 1.0, B[5]: 1.0} and real[1] == {B[0]: 1.0, B[1]: 1.0, B[2]: 1.0} and real[2] == {t: 1.0 for t in sorted(B[:7])[:2]}
    assert real[3] == {B[7]: 1.0} and real[4] == {} and real[5] == {B[0]: 1.0}
