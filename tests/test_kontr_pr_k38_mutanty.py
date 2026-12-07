"""K38: мутанты полей `razryv_otkr.otn_10` и `otbor.oborot` (подмена текста модуля; замена обязана найтись ровно один раз). Для каждого мутанта сценарий с известным ответом (правильный результат доказан
тестами `_otn10.py`, `_oborot.py`) обязан дать на мутанте ДРУГОЙ результат."""
import math

import pytest

import kontr_pr_k28 as K
import kontr_pr_k37 as H
import kontr_pr_k38 as T
import test_kontr_pr_k38_oborot as O
from moex_volatility.kontr.pravila import oborot, pokazateli_schet, razryv_indeks, razryv_otkr, signaly, vnutridnevnye as vn

P = 101.0 * math.exp(-0.03)
U = P * math.exp(0.015)


def mut_ri(staroe, novoe):
    """Копия `razryv_otkr`, которая ходит в мутантную копию `razryv_indeks`."""
    m = H.mut(razryv_otkr, "from .shirota import BUMAGI", "from .shirota import BUMAGI")
    m.ri = H.mut(razryv_indeks, staroe, novoe)
    return m


def sc10(modul):
    """Сценарии `otn_10` с известным ответом: сигнал / нет сигнала, обе стороны, оба исполнения, нет баров 10:00, индекс с растущей историей, уровень цели."""
    out = []
    for g, gi, e in ((-0.03, 0.0, 0), (-0.03, 0.0, 1), (-0.03, -0.03, 0), (0.03, 0.0, 0), (0.03, 0.03, 1), (0.01, 0.05, 0)):
        ist, n = T.ist_otn(g, gi)
        out.append(H.sdelki17(ist, T.variant38(T.OTN).S1, ("AFLT",), n=n, modul=modul)[e]["AFLT"].tolist())
    for ub in (lambda df: T.df_bez_bara(df, 6, 600),):
        for kw in ({"df_b": ub}, {"df_i": ub}):
            ist, n = T.ist_otn(-0.03, 0.0, **kw)
            out.append(H.sdelki17(ist, T.variant38(T.OTN).S1, ("AFLT",), n=n, modul=modul)[0]["AFLT"].tolist())
            out.append([1] if T.signal10(ist, modul=modul)[0][6] else [])                              # сигнал самого дня D (сделка без бара 10:00 пропускается и так)
    ind_hist = [K.pl(x) for x in (1000.0, 1000.0, 1000.0, 1000.0, 1010.0, 1020.0)]
    i_d = 1020.0 * math.exp(-0.03)
    ist = signaly.Istochnik(lambda tf: {"AFLT": K.df_iz(T.dni_otn(-0.03))}, lambda tf: K.df_iz(ind_hist + [[(1020.0,) * 4] + [(i_d,) * 4] * 11] + [K.pl(i_d)]), None)
    out.append(H.sdelki17(ist, T.variant38(T.OTN).S1, ("AFLT",), n=len(K.df_iz(T.dni_otn(-0.03))), modul=modul)[0]["AFLT"].tolist())
    for e, bary in ((0, [(101.0,) * 4, (P, U * 1.01, P, P)] + [(P,) * 4] * 10), (0, [(101.0,) * 4, (P,) * 4, (P, U * 1.0001, P, P)] + [(P,) * 4] * 9),
                    (1, [(101.0,) * 4, (P,) * 4, (P, U * 1.0001, P, P)] + [(P,) * 4] * 9), (1, [(101.0,) * 4, (P,) * 4, (P,) * 4, (P, U * 1.0001, P, P)] + [(P,) * 4] * 8),
                    (0, [(101.0,) * 4, (P,) * 4, (P, P * 1.0152, P, P)] + [(P,) * 4] * 9)):
        ist, n = T.ist_otn(-0.03, 0.0, bary=bary)
        out.append(H.sdelki17(ist, T.variant38({**T.OTN, "cel": 0.5}).S1, ("AFLT",), n=n, modul=modul)[e]["AFLT"].tolist())
    return out


MUTANTY_OTN = {
    "vhod_na_pervom_bare": lambda: H.mut(razryv_otkr, "            f = int(b10[k])\n", "            f = f\n"),
    "cel_s_bara_vhoda": lambda: H.mut(razryv_otkr, "b >= ie + sdvig_U", "b >= ie"),
    "znak_g_otn_v_urovne": lambda: H.mut(razryv_otkr, "math.exp(-r.cel * g10[k])", "math.exp(r.cel * g10[k])"),
    "uroven_ot_zakrytiya_prezhnego_dnya": lambda: H.mut(razryv_otkr, "vh.o[f] * math.exp(-r.cel * g10[k])", "vh.o[f] + r.cel * (cp - vh.o[f])"),
    "g_inst_so_znakom_plyus": lambda: mut_ri("np.log(p[1:] / d.cl[:-1]) - np.log(i0[1:] / ci[1:])", "np.log(p[1:] / d.cl[:-1]) + np.log(i0[1:] / ci[1:])"),
    "zakrytie_dnya_D_vmesto_predydushchego": lambda: mut_ri("di.cl[j - 1]", "di.cl[j]"),
    "otkrytie_pervogo_bara_bumagi": lambda: mut_ri("vh.o[b], np.nan)", "vh.o[d.nach], np.nan)"),
    "otkrytie_pervogo_bara_indeksa": lambda: mut_ri("ind.o[bi], np.nan)", "ind.o[di.nach[j]], np.nan)"),
    "net_bara_bumagi_ne_proveryaetsya": lambda: mut_ri(" & (bi >= 0) & (b >= 0) & (j >= 1)", " & (bi >= 0) & (j >= 1)"),
    "net_bara_indeksa_ne_proveryaetsya": lambda: mut_ri(" & (bi >= 0) & (b >= 0) & (j >= 1)", " & (b >= 0) & (j >= 1)"),
}


@pytest.mark.parametrize("imya", sorted(MUTANTY_OTN))
def test_mutant_otn_10_pojman(imya):
    pravil = sc10(razryv_otkr)
    assert [len(x) for x in pravil] == [1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]     # (0,01; 0,05): g^отн = −4 % — сигнал есть (правила знака K37 у `otn_10` нет)
    assert sc10(MUTANTY_OTN[imya]()) != pravil


# ---- oborot ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def sc_ob(monkeypatch, mo=None, mvn=None, mps=None):
    """Допуск по обороту на 17 бумагах: ранги `verh` / `niz`, VTBR, окно, текущий день, недопущенные; мутантные модули подставляются в `vnutridnevnye.oborot`, `pokazateli_schet.oborot`."""
    if mo is not None:
        monkeypatch.setattr(vn, "oborot", mo)
        monkeypatch.setattr(pokazateli_schet, "oborot", mo)
    if mvn is not None:
        monkeypatch.setattr(razryv_otkr, "vn", mvn)
    out = []
    ist, k = T.ist17(O.OB, O.KF)
    for ob in (T.ob_(60, 3, "verh"), T.ob_(60, 3, "niz"), T.ob_(60, 1, "niz"), T.ob_(60, 16, "verh")):
        out.append(T.torgovye(ist, k, ob))
    ist, k = T.ist17(O.OB, O.KF, porcha=lambda t: {"vol_hist": lambda d: 1e9 if 6 <= d < 26 else O.OB["AFLT"]} if t == "AFLT" else {})
    out.append(T.torgovye(ist, k, T.ob_(60, 3, "verh")))                                                  # медиана, не среднее
    ist, k = T.ist17(O.OB, O.KF, porcha=lambda t: {"bez_dnej": 7} if t in ("AFLT", "ALRS") else {})
    out.append(T.torgovye(ist, k, T.ob_(60, 16, "verh")))                                                 # недопущенные
    ob2 = {t: 500.0 for t in T.BUMAGI} | {"AFLT": 1000.0, "ALRS": 1002.5}
    ist, k = T.ist17(ob2, O.KF, porcha=lambda t: {"den_vol": 1e12} if t == "AFLT" else {})
    out.append(T.torgovye(ist, k, T.ob_(60, 1, "verh")))                                                  # текущий день
    out.append(O.dnevnoj_torgovye(T.ob_(60, 3, "verh"), pokazateli_schet._baru if mps is None else mps._baru))     # дневной движок
    return out


MUTANTY_OB = {
    "verh_niz_naoborot": ("o", "znak = -1.0 if o.storona == \"verh\" else 1.0", "znak = 1.0 if o.storona == \"verh\" else -1.0"),
    "tekushchij_den_v_okne": ("o", "dni, side=\"left\")", "dni, side=\"right\")"),
    "granica_ranga_vklyuchena": ("o", "(rang < o.n)", "(rang <= o.n)"),
    "nedopushchennye_v_range": ("o", "np.isfinite(mera) & (rang < o.n)", "(rang < o.n)"),
    "bez_mnozhitelya_vtbr": ("o", "k = MNOZHITEL.get(t, 1.0)\n", "k = 1.0\n"),
    "srednee_vmesto_mediany": ("o", "np.median(w, axis=1)", "np.mean(w, axis=1)"),
    "dopusk_ne_primenen_razryv": ("vn", "rn = rn & oborot.maska(ist, p, tiker, vh.t, den)", "rn = rn"),
    "dopusk_ne_primenen_dnevnoj": ("ps", "dop = oborot.k_maske(ist, p, bumagi, [vh[t].t for t in bumagi], dop, den)", "dop = dop"),
}


@pytest.mark.parametrize("imya", sorted(MUTANTY_OB))
def test_mutant_oborot_pojman(imya, monkeypatch):
    kuda, staroe, novoe = MUTANTY_OB[imya]
    with monkeypatch.context() as mc:
        pravil = sc_ob(mc)
    assert pravil == [O.ozhid(3, "verh"), O.ozhid(3, "niz"), ["VTBR"], O.ozhid(16, "verh"), O.ozhid(3, "verh"), sorted(set(T.BUMAGI) - {"AFLT", "ALRS"}), ["ALRS"], O.ozhid(3, "verh")]
    mod = {"o": oborot, "vn": vn, "ps": pokazateli_schet}[kuda]
    m = H.mut(mod, staroe, novoe)
    with monkeypatch.context() as mc:
        mut = sc_ob(mc, mo=m if kuda == "o" else None, mvn=m if kuda == "vn" else None, mps=m if kuda == "ps" else None)
    assert mut != pravil
