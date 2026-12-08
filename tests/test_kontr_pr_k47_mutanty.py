"""K47, мутанты (подложенные ошибки): сценарии с известным ответом (правильный результат доказан тестами `_limit.py`, `_kalendar.py`) обязаны на мутантной копии модуля дать ДРУГОЙ результат;
на настоящем модуле сценарий даёт ожидаемое. Поля: `limit` (7 мутантов), `pereryv` (4), `bez_otsechki` (3), `napravleniya` (1)."""
import pandas as pd
import pytest

import kontr_pr_k28 as K
import kontr_pr_k47 as T
from kontr_pr_k25 import mutirovat
from moex_volatility.kontr.pravila import kalendar, limit_razryva, razryv_otkr, vnutridnevnye as vn

TOUCH0 = (95.0, 95.5, 93.0, 94.0)
TOUCH2 = (94.2, 94.3, 93.0, 93.2)
NE = (95.0, 99.0, 93.0, 97.0)           # касание L и цели, закрытие под целью
L25 = T.L_DL[0.25]
OBYCHNYE, PEREKHOD = list(K.daty(7)), list(pd.bdate_range("2015-01-02", periods=7))
PRAZDNIK = OBYCHNYE[:6] + [pd.Timestamp("2015-01-14")]


def lim(**kw):
    return T.pravila(limit={"dolya": 0.25, "srok": None, **kw})


def kopiya(**podmena):
    """Копия `razryv_otkr` без изменений в тексте, в которой подменены ссылки на модули (`lr` — `limit_razryva`, `kl` — `kalendar`) на мутантные."""
    m = mutirovat(razryv_otkr, "from . import ili", "from . import ili")
    for k, v in podmena.items():
        setattr(m, k, v)
    return m


def stsenarii_limit(m):
    sd = lambda den, p, e=0: T.sd_den(den, p, e, modul=m)
    return [sd(T.dl(b0=TOUCH0), lim()), sd(T.dl(b0=TOUCH0, b2=TOUCH2), lim(), 1), sd(T.dl(b0=TOUCH0), lim(), 1),
            sd(T.dl(b1=(92.0, 94.0, 91.5, 93.0)), lim()), sd(T.dl(b2=TOUCH2), lim(srok=2)), sd(T.dl(b2=TOUCH2), lim(srok=2), 1), sd(T.dl(b2=TOUCH2), lim(srok=1), 1),
            sd(T.dl(b0=NE, b1=(97.0, 98.5, 96.5, 97.5)), lim()), sd(T.dl(b0=(95.0, 99.0, 93.0, 98.5)), lim()), sd(T.dl(b0=(95.0, 95.5, L25, 94.0)), lim()),
            sd(T.kr(b0=(107.0, 111.0, 106.5, 108.0)), lim(dolya=0.5)), sd(T.kr(b2=(111.0, 111.5, 110.5, 110.8)), lim(dolya=0.5))]


def stsenarii_kalendar(m):
    out = []
    for datas in (OBYCHNYE, PEREKHOD, PRAZDNIK):
        for pr in ("bez", "tolko"):
            out.append(T.sdelki(T.ist_datami(T.T42.dni(T.dl()), datas), T.pravila(pereryv=pr), 0, modul=m))
    vk = {"dividendy": True}
    for last_cum in (5, 4):
        s = T.ist_datami(T.T42.dni(T.dl()), sob=K.vyplaty((last_cum, 1.0)))
        out.append(T.sdelki(s, T.pravila(bez_otsechki=True, var_kw=vk), 0, div=True, modul=m))
    return out


def stsenarii_napravleniya(m):
    p = T.pravila(napr="korotkie")
    return [T.sd_den(T.dl(), p, 0, modul=m), T.sd_den(T.kr(), p, 0, modul=m)]


MUT_LIMIT = {
    "ispolnenie_v_pervom_bare_pri_sleduyushchem": ("w0 = f + e", "w0 = f"),
    "srok_ot_nachala_dnya": ("min(x, w0 + lm.srok - 1)", "min(x, f + lm.srok - 1)"),
    "vsegda_po_L_dazhe_pri_gape": ("pe = vh.o[b]", "pe = L"),
    "kasanie_strogoe": ("(vh.l[b] <= L) if s > 0 else (vh.h[b] >= L)", "(vh.l[b] < L) if s > 0 else (vh.h[b] > L)"),
    "cel_v_bare_po_kasaniyu": ("U is not None and s * (vh.c[b] - U) >= 0", "U is not None and ((vh.h[b] >= U) if s > 0 else (vh.l[b] <= U))"),
    "storona_ceny_perepytana": ("o * (1.0 - s * lm.dolya * abs(g))", "o * (1.0 + s * lm.dolya * abs(g))"),
    "otkrytie_za_L_ne_uchityvaetsya": ("if s * (vh.o[b] - L) <= 0:", "if False:"),
}
MUT_KAL = {
    "pereryv_ne_strogij": ("np.diff(dni) > 1", "np.diff(dni) >= 1"),
    "pereryv_dva_dnya_ne_schitayutsya": ("np.diff(dni) > 1", "np.diff(dni) > 2"),
    "bez_i_tolko_perepytany": ("ok &= ~p if r.pereryv == \"bez\" else p", "ok &= p if r.pereryv == \"bez\" else ~p"),
    "pereryv_ne_primenyaetsya": ("if r.pereryv is not None:", "if False:"),
    "otsechka_sdvig_na_den": ("return vh.dv[d.nach] != 0.0", "return np.r_[False, vh.dv[d.nach][:-1] != 0.0]"),
    "otsechka_sdvig_na_den_nazad": ("return vh.dv[d.nach] != 0.0", "return np.r_[vh.dv[d.nach][1:] != 0.0, False]"),
    "bez_otsechki_ne_primenyaetsya": ("if r.bez_otsechki:", "if False:"),
}


def test_nastoyashchij_modul_dayut_ozhidaemoe():
    L = pytest.approx(L25)
    s = stsenarii_limit(razryv_otkr)
    assert s[0] == [(T.D0, L, T.D0 + 11, pytest.approx(95.3), 1)] and s[2] == [] and s[3][0][:2] == (T.D0 + 1, pytest.approx(92.0)) and s[4] == [] and s[6] == []
    assert s[8] == [(T.D0, L, T.D0, 98.0, 1)] and s[9][0][:2] == (T.D0, L)
    k = stsenarii_kalendar(razryv_otkr)
    assert [bool(x) for x in k] == [True, False, False, True, False, True, False, True]
    assert [bool(x) for x in stsenarii_napravleniya(razryv_otkr)] == [False, True]


@pytest.mark.parametrize("imya", sorted(MUT_LIMIT))
def test_mutant_limit_padaet(imya):
    m = kopiya(lr=mutirovat(limit_razryva, *MUT_LIMIT[imya]))
    assert stsenarii_limit(m) != stsenarii_limit(razryv_otkr)


@pytest.mark.parametrize("imya", sorted(MUT_KAL))
def test_mutant_kalendar_padaet(imya):
    m = kopiya(kl=mutirovat(kalendar, *MUT_KAL[imya]))
    assert stsenarii_kalendar(m) != stsenarii_kalendar(razryv_otkr)


def test_mutant_cel_v_bare_vhoda_sdvig_celi_padaet():
    m = mutirovat(razryv_otkr, "            sdvig_U = 1\n            if v_bare:", "            sdvig_U = 0\n            if v_bare:")
    assert stsenarii_limit(m) != stsenarii_limit(razryv_otkr)


def test_mutant_napravleniya_korotkie_ne_ubiraet_dlinnye_padaet():
    m = mutirovat(razryv_otkr, 'dl & (p.napravleniya != "korotkie")', "dl")
    assert stsenarii_napravleniya(m) != stsenarii_napravleniya(razryv_otkr)
