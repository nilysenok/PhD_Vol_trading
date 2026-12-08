"""K51, мутанты: подложенная ошибка (текстовая замена в модуле, `kontr_pr_k25.mutirovat`) должна ломать известный ответ; на настоящем коде ответ верен. Для каждого поля ≥ 2 мутантов:
`ves.storony` (стороны перепутаны, обе стороны по `dlinnye`, комиссия не умножена); `cel_posle` (выход по уровню при открытии за новым уровнем, новый уровень с начала дня, смена со следующего бара, `cel_posle.cel` не используется);
`oborot_rang` (день D в окне, `hudshie` считает наибольшие, `luchshie` считает наименьшие, оборот VTBR без поправки K38b); `mediana_maks` (медиана по закрытию первого бара, сравнение без модуля, бумага без σ считается нулём).
Мутанты `oborot_rang`, `mediana_maks` подменяют модуль в пакете (его подключает `vnutridnevnye.dopusk` при вызове); источник строится заново на каждый прогон (кэш рядов не делится)."""
import pytest

import kontr_pr_k28 as K
import kontr_pr_k50 as T50
import kontr_pr_k51 as T
from moex_volatility.kontr import pravila as paket
from moex_volatility.kontr.pravila import cel_posle, mediana_razryva, oborot_rang, razryv_otkr, ves_storon, vnutridnevnye as vn

VN, VV = T50.VN, T50.T.VVERH
ST = {"dlinnye": 0.5, "korotkie": 1.5}
CP = {"vremya": "10:50", "cel": 0.25}
UN_DL = VN + 0.25 * (101.0 - VN)


def kopiya(**atr):
    """Копия `razryv_otkr`, в которой модули-атрибуты заменены (имя в `razryv_otkr` → модуль)."""
    r = K.mut(razryv_otkr, "SILY = (", "SILY = (")
    for k, v in atr.items():
        setattr(r, k, v)
    return r


# ---- ves.storony ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
DL = T50.dd_(T50.den(VN, b1=(VN, 99.0, VN, VN)))
KR = T50.dd_(T50.den(VV, b0=(VV,) * 4, b1=(VV, VV, 103.0, VV)))


def razmer(modul, dd):
    """(доход, комиссия) бумаги за день при `ves.storony` — в долях дохода и комиссии без поля."""
    ref = T.baru17(T50.T.ist(dd), T50.T.pravila(), None, ("AFLT",), (0,))
    x = T.baru17(T50.T.ist(dd), T50.T.pravila(pr_kw={"ves": {"storony": ST}}), modul, ("AFLT",), (0,))
    return round(x[1][0]["AFLT"].sum() / ref[1][0]["AFLT"].sum(), 9), round(x[2][0]["AFLT"].sum() / ref[2][0]["AFLT"].sum(), 9)


def test_izvestnye_otvety_na_nastoyashchem_kode():
    assert razmer(razryv_otkr, DL) == (0.5, 0.5) and razmer(razryv_otkr, KR) == (1.5, 1.5)
    assert T.sd17(T.dni17({t: -3.0 for t in T.BUMAGI}), T.pravila(oborot_rang={"okno": 5, "luchshie": 3}), BAZA) == {"TATN": 1.0, "SBER": 1.0, "RTKM": 1.0}
    assert T50.tr(T50.dd_(T50.den(VN, b6=(97.5, 97.6, VN, VN))), T50.T.pravila(cel_posle=CP), 0) == [T50.rt(72, VN, 78, 97.5, 1)]


def test_mutant_storony_pereputany():
    m = kopiya(vst=K.mut(ves_storon, "return st.dlinnye if s > 0 else st.korotkie", "return st.korotkie if s > 0 else st.dlinnye"))
    assert razmer(m, DL) == (1.5, 1.5) != razmer(razryv_otkr, DL)


def test_mutant_obe_storony_po_dlinnye():
    m = kopiya(vst=K.mut(ves_storon, "return st.dlinnye if s > 0 else st.korotkie", "return st.dlinnye"))
    assert razmer(m, KR) == (0.5, 0.5) != razmer(razryv_otkr, KR)


def test_mutant_komissiya_ne_umnozhena():
    m = kopiya(vn=K.mut(vn, "kom[ie] += w * comm", "kom[ie] += comm"))
    assert razmer(m, DL)[1] != razmer(razryv_otkr, DL)[1] == 0.5 and razmer(m, DL)[0] == 0.5


# ---- cel_posle -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def tr(modul, **bary):
    return T50.tr(T50.dd_(T50.den(VN, **bary)), T50.T.pravila(cel_posle=CP), 0, modul=modul)


OTKR = dict(b6=(97.5, 97.6, VN, VN))                         # бар смены открылся за новым уровнем — выход по открытию 97,5
DO = dict(b5=(VN, 97.5, VN, VN), b6=(VN, 97.4, VN, VN))      # до бара смены high выше нового уровня, но ниже прежнего; на баре смены — выше нового: выход на баре смены по новому уровню


def test_mutant_vyhod_po_urovnyu_vmesto_otkrytiya():
    m = K.mut(razryv_otkr, "return b, (vh.o[b] if s * (vh.o[b] - U) >= 0 else U)", "return b, U")
    assert tr(razryv_otkr, **OTKR) == [T50.rt(72, VN, 78, 97.5, 1)] and tr(m, **OTKR) == [T50.rt(72, VN, 78, UN_DL, 1)]


def test_mutant_novyj_uroven_s_nachala_dnya():
    m = kopiya(cpo=K.mut(cel_posle, "return int(d.nach[k] + i[0]) if len(i) else None", "return int(d.nach[k])"))
    assert tr(razryv_otkr, **DO) == [T50.rt(72, VN, 78, UN_DL, 1)] and tr(m, **DO) == [T50.rt(72, VN, 77, UN_DL, 1)]


def test_mutant_smena_so_sleduyushchego_bara():
    m = kopiya(cpo=K.mut(cel_posle, ">= vn.vremya(vremya)", "> vn.vremya(vremya)"))
    assert tr(m, **DO) != tr(razryv_otkr, **DO)                                                         # на баре смены (10:50) уровень ещё прежний


def test_mutant_cel_posle_ne_ispolzuetsya():
    m = kopiya(cpo=K.mut(cel_posle, "O + c.cel * (cp - O)", "O + 0.5 * (cp - O)"))
    assert tr(m, **DO) != tr(razryv_otkr, **DO)


# ---- oborot_rang ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def BAZA(t, d, b):
    return 1e5 * (T.BUMAGI.index(t) + 1)


def rang(monkeypatch, modul, obem=BAZA, **pole):
    monkeypatch.setattr(paket, "oborot_rang", modul)
    return set(T.sd17(T.dni17({t: -3.0 for t in T.BUMAGI}), T.pravila(oborot_rang={"okno": 5, **pole}), obem))


def test_mutant_den_d_v_okne(monkeypatch):
    m = K.mut(oborot_rang, "w = vn.okna(np.r_[oborot_, np.nan], okno)", "w = vn.okna(np.r_[oborot_[1:], np.nan, np.nan], okno)")
    ob = lambda t, d, b: 1e12 if (t == "AFLT" and d == 24) else BAZA(t, d, b)
    assert rang(monkeypatch, oborot_rang, ob, luchshie=3) == {"TATN", "SBER", "RTKM"} and rang(monkeypatch, m, ob, luchshie=3) != {"TATN", "SBER", "RTKM"}


def test_mutant_hudshie_schitaet_naibolshie(monkeypatch):
    m = K.mut(oborot_rang, 'storona = "verh" if o.luchshie is not None else "niz"', 'storona = "verh"')
    assert rang(monkeypatch, oborot_rang, hudshie=3) == {"VTBR", "AFLT", "ALRS"} and rang(monkeypatch, m, hudshie=3) == {"TATN", "SBER", "RTKM"}


def test_mutant_luchshie_schitaet_naimenshie(monkeypatch):
    m = K.mut(oborot_rang, 'storona = "verh" if o.luchshie is not None else "niz"', 'storona = "niz"')
    assert rang(monkeypatch, m, luchshie=3) == {"VTBR", "AFLT", "ALRS"} != rang(monkeypatch, oborot_rang, luchshie=3)


def test_mutant_vtbr_bez_popravki_k38b(monkeypatch):
    m = K.mut(oborot_rang, "k = oborot.MNOZHITEL.get(tiker, 1.0)", "k = 1.0")
    assert "VTBR" not in rang(monkeypatch, oborot_rang, luchshie=3) and "VTBR" in rang(monkeypatch, m, luchshie=3)


# ---- mediana_maks --------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def mediana(monkeypatch, modul, z, k=1.0, **kw):
    monkeypatch.setattr(paket, "mediana_razryva", modul)
    return set(T.sd17(T.dni17(z, **kw), T.pravila(mediana_maks=k)))


DEVYAT = {t: -3.0 for t in T.BUMAGI[:9]}


def test_mutant_mediana_po_zakrytiyu_pervogo_bara(monkeypatch):
    m = K.mut(mediana_razryva, "np.log(vh.o[d.nach] / np.r_[np.nan, d.cl[:-1]])", "np.log(vh.c[d.nach] / np.r_[np.nan, d.cl[:-1]])")
    zakr = {"pervyj": {t: 101.0 for t in T.BUMAGI}}                                                      # первый бар открылся с разрывом −3σ, а закрылся у вчерашнего закрытия
    assert mediana(monkeypatch, mediana_razryva, DEVYAT, **zakr) == set() and mediana(monkeypatch, m, DEVYAT, **zakr) == set(DEVYAT)


def test_mutant_sravnenie_bez_modulya(monkeypatch):
    m = K.mut(mediana_razryva, "np.abs(m[np.searchsorted(sutki, vh.t // vn.SUTKI)])", "m[np.searchsorted(sutki, vh.t // vn.SUTKI)]")
    assert mediana(monkeypatch, mediana_razryva, DEVYAT) == set() and mediana(monkeypatch, m, DEVYAT) == set(DEVYAT)                # m = −3 ≤ 1 без модуля


def test_mutant_bumaga_bez_sigma_schitaetsya_nulyom(monkeypatch):
    m = K.mut(mediana_razryva, "[np.median(x[np.isfinite(x)]) for x in z[est_z]]", "[np.median(np.where(np.isfinite(x), x, 0.0)) for x in z[est_z]]")
    z = {t: -3.0 for t in T.BUMAGI[:8]}
    assert mediana(monkeypatch, mediana_razryva, z, ploskie=("SBER",)) == set() and mediana(monkeypatch, m, z, ploskie=("SBER",)) == set(z)         # без неё 16 значений: медиана −1,5
