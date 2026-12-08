"""K60, мутанты (подложенные ошибки): каждая правка текста кода меняет наблюдаемый результат сценария хотя бы на одной проверке — тест падает на мутанте и проходит на настоящем коде.
`sklonnost`: день D в окне, меньше `okno` пар допускается, знак «≥ c», граница строгая; `bez_bumag`: исключение до счёта `maks_signalov`, только покупки, инверсия списка, только первый тикер;
`filtr_korotkih`: фильтр и на длинные, день D в средней, `znak` перепутан, нестрогое сравнение, режим индекса потерян."""
import pytest

import kontr_pr_k51 as T
import kontr_pr_k60 as H
from moex_volatility.kontr.pravila import bez_bumag as bb, dopusk_k60, filtr_korotkih as fk, razryv_otkr, sklonnost as sk, storony as st, vnutridnevnye as vn
import kontr_pr_k28 as K

HIST = [100.0 if i % 2 == 0 else 101.0 for i in range(24)]
NIZHE = HIST[:19] + [100.0, 102.0, 101.0, 100.0, 99.0]
RAVNO = HIST[:19] + [99.0, 101.0, 98.0, 102.0, 100.0]
IND_VNIZ = [1000.0 - 10.0 * i for i in range(25)]
IND_VVERH = [1000.0 + 10.0 * i for i in range(25)]
MAKS = {"okno": 20, "maks": 0.0}


def sklonnost_p(maks, okno=20):
    return H.pravila(sklonnost={"okno": okno, "maks": maks})


def stsenarij_sklonnost(dk):
    """Решения при ρ = −1 / +1, окне 24 (нет пар), границе maks = ρ и чуть ниже, разных закрытиях дня D."""
    otr, plus = H.dni_gv(*H.seriya_gv(24, k=-0.7))[0], H.dni_gv(*H.seriya_gv(24, k=0.7))[0]
    g, v = H.seriya_gv(24, seed=11)
    sluchajnyj = H.dni_gv(g, v)[0]
    vh = K.istochnik(sluchajnyj).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    r = float(sk.rho(vh, vn.Dni(vh), 20)[-1])
    out = []
    for e in (0, 1):
        out += [H.storona(otr, sklonnost_p(0.0), e, dk=dk), H.storona(plus, sklonnost_p(0.0), e, dk=dk), H.storona(otr, sklonnost_p(0.0, 24), e, dk=dk)]
        out += [H.storona(sluchajnyj, sklonnost_p(m), e, dk=dk) for m in (r, r + 1e-9, r - 1e-9)]
        out += [H.storona(H.dni_gv(g, v, c_d=c)[0], sklonnost_p(r + 1e-9), e, dk=dk) for c in (50.0, 500.0)]
    return out


def stsenarij_bez_bumag(dk):
    out = []
    for e in (0, 1):
        for storona in (-1, 1):
            dni = H.dni_zakr(HIST, storona=storona)
            out += [H.storona(dni, H.pravila(bez_bumag=sp), e, dk=dk) for sp in (["AFLT"], ["LKOH"], ["LKOH", "AFLT"], ["AFLT", "LKOH"])]
    return out


def stsenarij_maks_signalov(modul):
    return [T.sd17(T.dni17(H.Z17), T.pravila(maks_signalov=m, bez_bumag=["AFLT"]), e=e, modul=modul) for m in (2, 3) for e in (0, 1)]


def stsenarij_filtr(dk):
    p = lambda vid, znak: H.pravila(filtr_korotkih={"vid": vid, "okno": 5, "znak": znak})
    out = []
    for e in (0, 1):
        for zakr in (HIST, NIZHE, RAVNO):
            for znak in ("nizhe", "vyshe"):
                out += [H.storona(H.dni_zakr(zakr, storona=s), p("trend", znak), e, dk=dk) for s in (1, -1)]
                out += [H.storona(H.dni_zakr(zakr, storona=1, c_d=c), p("trend", znak), e, dk=dk) for c in (1.0, 1e6)]
        for znak in ("nizhe", "vyshe"):
            out += [H.storona(H.dni_zakr(HIST, storona=s), p("rynok", znak), e, dk=dk, ind=ind) for s in (1, -1) for ind in (IND_VNIZ, IND_VVERH)]
    return out


def dk_s(sk_m):
    return H.kopiya(dopusk_k60, sklonnost=sk_m)


def dk_bb(bb_m):
    return H.kopiya(dopusk_k60, bez_bumag=bb_m)


def dk_fk(fk_m):
    return H.kopiya(dopusk_k60, filtr_korotkih=fk_m)


def sk_k(staroe, novoe):
    return dk_s(H.kopiya(sk, staroe, novoe))


def fk_k(staroe, novoe):
    return dk_fk(H.kopiya(fk, staroe, novoe, st=st))


def st_k(staroe, novoe):
    return dk_fk(H.kopiya(fk, st=H.kopiya(st, staroe, novoe)))


MUT_SK = {
    "den_D_v_okne": ("a, b = vn.okna(g, okno), vn.okna(dv, okno)", "a, b = vn.okna(np.r_[g[1:], np.nan], okno), vn.okna(np.r_[dv[1:], np.nan], okno)"),
    "menshe_okno_par_dopuskaetsya": ("g = kvantil.razryv(vh, d)", "g = np.nan_to_num(kvantil.razryv(vh, d))"),
    "znak_bolshe_ili_ravno": ("rho(vh, d, s.okno) <= s.maks", "rho(vh, d, s.okno) >= s.maks"),
    "granica_strogaya": ("rho(vh, d, s.okno) <= s.maks", "rho(vh, d, s.okno) < s.maks"),
}
MUT_BB = {
    "tolko_pokupki": (dopusk_k60, "return np.zeros_like(ok_l), np.zeros_like(ok_s)", "return np.zeros_like(ok_l), ok_s"),
}
MUT_BB_SPISOK = {
    "inversiya_spiska": ("tiker in r.bez_bumag", "tiker not in r.bez_bumag"),
    "tolko_pervyj_tiker": ("tiker in r.bez_bumag", "tiker == r.bez_bumag[0]"),
}
MUT_FK = {
    "filtr_i_na_dlinnye": (dopusk_k60, "ok_s = ok_s & filtr_korotkih.maska(ist, vh, p, den)", "ok_l, ok_s = ok_l & filtr_korotkih.maska(ist, vh, p, den), ok_s & filtr_korotkih.maska(ist, vh, p, den)"),
}
MUT_FK_ZNAK = {"znak_pereputan": ("nizhe=f.znak == \"nizhe\"", "nizhe=f.znak != \"nizhe\"")}
MUT_ST = {
    "den_D_v_srednej": ("vn.okna(d.cl, f.okno).mean(axis=1)", "vn.okna(np.r_[d.cl[1:], d.cl[-1]], f.okno).mean(axis=1)"),
    "nestrogoe_sravnenie": ("[:-1]] > vn.okna", "[:-1]] >= vn.okna"),
    "rynok_nizhe_ne_primenyaetsya": ('ns.rynok.rezhim = "nizhe"', 'ns.rynok.rezhim = "vyshe"'),
}


def test_nastoyashchij_kod_dayut_ozhidaemoe():
    """Известные ответы настоящего кода (оба исполнения подряд): склонность — ρ = −1 есть, +1 нет, окно 24 нет; граница включена; закрытие D не влияет; список; фильтр по знакам."""
    s = stsenarij_sklonnost(dopusk_k60)
    assert s[:3] == [1.0, None, None] and s[3:6] == [1.0, 1.0, None] and s[6:8] == [1.0, 1.0] and s[8:] == s[:8]
    b = stsenarij_bez_bumag(dopusk_k60)
    assert b[:4] == [None, 1.0, None, None] and b[4:8] == [None, -1.0, None, None]                # длинный, затем короткий сигнал: исключённая AFLT не торгует ни в одну сторону
    assert stsenarij_maks_signalov(razryv_otkr)[:2] == [{}, {}] and stsenarij_maks_signalov(razryv_otkr)[2:4] == [{"LKOH": 1.0, "SBER": 1.0}] * 2
    f = stsenarij_filtr(dopusk_k60)
    assert f[:4] == [None, 1.0, None, None]                                                      # HIST, nizhe: короткая блокирована, длинная есть; закрытия D не влияют


@pytest.mark.parametrize("imya", sorted(MUT_SK))
def test_mutant_sklonnost_padaet(imya):
    assert stsenarij_sklonnost(sk_k(*MUT_SK[imya])) != stsenarij_sklonnost(dopusk_k60)


@pytest.mark.parametrize("imya", sorted(MUT_BB))
def test_mutant_bez_bumag_dopusk_padaet(imya):
    modul, staroe, novoe = MUT_BB[imya]
    assert stsenarij_bez_bumag(H.kopiya(modul, staroe, novoe)) != stsenarij_bez_bumag(dopusk_k60)


@pytest.mark.parametrize("imya", sorted(MUT_BB_SPISOK))
def test_mutant_bez_bumag_spisok_padaet(imya):
    assert stsenarij_bez_bumag(dk_bb(H.kopiya(bb, *MUT_BB_SPISOK[imya]))) != stsenarij_bez_bumag(dopusk_k60)


def test_mutant_isklyuchenie_do_scheta_maks_signalov_padaet():
    mut = H.kopiya(razryv_otkr, "for t in (b for b in BUMAGI if b in est):", "for t in (b for b in BUMAGI if b in est and b not in (p.razryv_otkr.bez_bumag or ())):")
    assert stsenarij_maks_signalov(mut) != stsenarij_maks_signalov(razryv_otkr)


@pytest.mark.parametrize("imya", sorted(MUT_FK))
def test_mutant_filtr_korotkih_dopusk_padaet(imya):
    modul, staroe, novoe = MUT_FK[imya]
    assert stsenarij_filtr(H.kopiya(modul, staroe, novoe)) != stsenarij_filtr(dopusk_k60)


@pytest.mark.parametrize("imya", sorted(MUT_FK_ZNAK))
def test_mutant_filtr_korotkih_znak_padaet(imya):
    assert stsenarij_filtr(fk_k(*MUT_FK_ZNAK[imya])) != stsenarij_filtr(dopusk_k60)


@pytest.mark.parametrize("imya", sorted(MUT_ST))
def test_mutant_obshchej_funkcii_filtra_padaet(imya):
    assert stsenarij_filtr(st_k(*MUT_ST[imya])) != stsenarij_filtr(dopusk_k60)
