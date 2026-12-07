"""K38, поле `otbor.oborot`: известные ответы на 17 бумагах (оборот ∝ объёму бара): ранг `verh` / `niz`, равная мера — раньше в порядке 17 бумаг, медиана (не среднее), рублёвый оборот у VTBR
(цена в данных ×5000), нет полного окна — бумага не допущена и в ранге не участвует (граница окна — 60 прошлых дней включительно), текущий день в меру не входит; дневной движок (`pokazateli_schet._baru`).
У всех 17 бумаг в день D = 66 разрыв z = −3 — сигнал есть, допуск решает только оборот."""
import types

import numpy as np
import pandas as pd
import pytest

import kontr_pr_k28 as K
import kontr_pr_k38 as T
from moex_volatility.kontr.pravila import oborot, pokazateli_schet, signaly, variant

# реальный оборот (множитель m): AFLT … TATN — 2…17, VTBR — 1 (самый малый), цена VTBR в данных ×5000
M = {t: (i + 2 if t != "VTBR" else 1) for i, t in enumerate(T.BUMAGI)}
OB = {t: 1000.0 * m for t, m in M.items()}
KF = {"VTBR": 5000.0}


def ozhid(n, storona):
    return sorted(sorted(T.BUMAGI, key=lambda t: (-M[t] if storona == "verh" else M[t], T.BUMAGI.index(t)))[:n])


@pytest.mark.parametrize("n", [1, 3, 8, 16])
@pytest.mark.parametrize("storona", ["verh", "niz"])
def test_rang_verh_niz_na_postroennom_primere(n, storona):
    ist, k = T.ist17(OB, KF)
    assert T.torgovye(ist, k, T.ob_(60, n, storona)) == ozhid(n, storona)
    assert T.torgovye(ist, k, None) == sorted(T.BUMAGI)                                         # контроль: без отбора торгуют все 17


def test_vtbr_v_rublyah_a_ne_syroj_oborot():
    """У VTBR цена ×5000: сырой оборот закрытие × объём был бы наибольшим; рублёвый — наименьший (`niz`, n = 1 → только VTBR; `verh`, n = 16 → все, кроме VTBR)."""
    ist, k = T.ist17(OB, KF)
    assert T.torgovye(ist, k, T.ob_(60, 1, "niz")) == ["VTBR"]
    assert "VTBR" not in T.torgovye(ist, k, T.ob_(60, 16, "verh"))


def test_ravnaya_mera_ranzhiruet_po_poryadku_bumag():
    ist, k = T.ist17({t: 1000.0 for t in T.BUMAGI}, KF)                                         # цена VTBR ×5000: рублёвый оборот у всех равен
    assert T.torgovye(ist, k, T.ob_(60, 2, "verh")) == list(T.BUMAGI[:2])
    assert T.torgovye(ist, k, T.ob_(60, 2, "niz")) == list(T.BUMAGI[:2])


def test_mediana_a_ne_srednee():
    """У AFLT 20 из 60 последних дней — огромный объём: среднее было бы наибольшим, медиана — по обычным дням (AFLT остаётся в числе малых)."""
    vol = lambda k: 1e9 if 6 <= k < 26 else OB["AFLT"]
    ist, k = T.ist17(OB, KF, porcha=lambda t: {"vol_hist": vol} if t == "AFLT" else {})
    assert "AFLT" not in T.torgovye(ist, k, T.ob_(60, 3, "verh"))
    assert "AFLT" in T.torgovye(ist, k, T.ob_(60, 3, "niz"))


@pytest.mark.parametrize("bez,dopushchena", [(6, True), (7, False)])
def test_polnoe_okno_granica_vklyuchena(bez, dopushchena):
    """AFLT с самым большим объёмом (`verh`) и самым малым (`niz`): 60 прошлых дней — допущена, 59 — нет и в ранге не участвует (остальные бумаги ранжируются без неё)."""
    ob = {**OB, "AFLT": 1e6}
    ist, k = T.ist17(ob, KF, porcha=lambda t: {"bez_dnej": bez} if t == "AFLT" else {})
    assert ("AFLT" in T.torgovye(ist, k, T.ob_(60, 1, "verh"))) is dopushchena
    ist, k = T.ist17({**OB, "AFLT": 1.0}, KF, porcha=lambda t: {"bez_dnej": bez} if t == "AFLT" else {})
    assert ("AFLT" in T.torgovye(ist, k, T.ob_(60, 1, "niz"))) is dopushchena
    if not dopushchena:
        assert T.torgovye(ist, k, T.ob_(60, 1, "niz")) == ["VTBR"]                               # без AFLT самый малый — VTBR


def test_tekushchij_den_v_meru_ne_vhodit():
    """Объём дня D у AFLT — гигантский: ранг не меняется (AFLT не в `verh` 3); у самой крупной бумаги нулевой — остаётся в `verh`."""
    ist, k = T.ist17(OB, KF, porcha=lambda t: {"den_vol": 1e12} if t == "AFLT" else {"den_vol": 0.0} if t == "TATN" else {})
    assert T.torgovye(ist, k, T.ob_(60, 3, "verh")) == ozhid(3, "verh")


def test_okno_beret_rovno_okno_proshlyh_dnej():
    """Огромный объём у AFLT в днях 0…33: в окне 60 (дни 6…65) таких 28 из 60 — медиана обычная, AFLT не в `verh` 1; в окне 66 (дни 0…65) — 34 из 66, медиана огромная, AFLT — в `verh` 1."""
    ist, k = T.ist17(OB, KF, porcha=lambda t: {"vol_hist": lambda d: 1e9 if d < 34 else OB["AFLT"]} if t == "AFLT" else {})
    assert "AFLT" not in T.torgovye(ist, k, T.ob_(60, 1, "verh"))
    assert T.torgovye(ist, k, T.ob_(66, 1, "verh")) == ["AFLT"]


def df_den(vol, n=130, signal=100):
    """Дневной ряд: закрытия чередуются 100 / 101, на баре `signal` — 90 (длинный сигнал z цены), объём — vol."""
    c = np.array([100.0 + (i % 2) for i in range(n)])
    c[signal] = 90.0
    d = pd.bdate_range("2020-01-01", periods=n)
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"datetime": d, "open": o, "high": np.maximum(o, c) + 0.01, "low": np.minimum(o, c) - 0.01, "close": c, "volume": vol, "sessiya": "den"})


def dnevnoj_torgovye(ob, baru=pokazateli_schet._baru):
    """Дневной движок (`baru` = `pokazateli_schet._baru` либо мутантная копия): база S1 — z цены (окно 20, порог 2,0), бар 100 с закрытием 90; тикеры со сделкой при `otbor.oborot` = ob."""
    dfs = {t: df_den(OB[t]).assign(**({c: df_den(OB[t])[c] * 5000 for c in ("open", "high", "low", "close")} if t == "VTBR" else {})) for t in T.BUMAGI}
    ist = signaly.Istochnik(lambda tf: dfs, lambda tf: None, None)
    vyh = {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 5}
    per = types.SimpleNamespace(konec=pd.Timestamp("2020-12-31"), nachalo=pd.Timestamp("2020-01-01"), nachalo_okna=None)
    p = variant.iz_slovarya({"id": "k38_d", "S1": {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": vyh, **({"otbor": {"oborot": ob}} if ob else {})}, "S2": {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": vyh}}).S1
    sdel = baru(ist, "S1", p, (0,), per, T.BUMAGI, T.COMM, False, 0, pd.Timestamp("2020-01-01"), den="fajl")[3][0]
    return sorted(t for t, a in sdel.items() if sum(len(x) for x in a))


def test_dnevnoj_dvizhok_oborot():
    """Дневной движок (`pokazateli_schet._baru`): допущены 3 бумаги с наибольшим оборотом / 2 с наименьшим (VTBR — рублёвый оборот); без отбора торгуют все 17."""
    for ob, ozh in ((T.ob_(60, 3, "verh"), ozhid(3, "verh")), (T.ob_(60, 2, "niz"), ozhid(2, "niz")), (None, sorted(T.BUMAGI))):
        assert dnevnoj_torgovye(ob) == ozh, ob


def test_dopuskayutsya_tolko_s_polnym_oknom_i_nedopushchennye_zanimayut_rang():
    """n = 16, `verh`, у AFLT и ALRS короткая история (59 дней): допущены остальные 15; недопущенные в ранге не участвуют (нулевой оборот не ставит их последними среди допущенных)."""
    ist, k = T.ist17(OB, KF, porcha=lambda t: {"bez_dnej": 7} if t in ("AFLT", "ALRS") else {})
    assert T.torgovye(ist, k, T.ob_(60, 16, "verh")) == sorted(set(T.BUMAGI) - {"AFLT", "ALRS"})


def test_tekushchij_den_na_granice_ranga():
    """Мера AFLT на 0,25 % ниже, чем у ALRS (объём 1000 против 1002,5 при равных ценах): `verh` 1 — ALRS. Объём дня D у AFLT огромный: если бы он входил в окно (60 дней 7…66), медиана AFLT стала бы 101V против 100,5V — AFLT обогнала бы ALRS."""
    ob = {t: 500.0 for t in T.BUMAGI} | {"AFLT": 1000.0, "ALRS": 1002.5}
    ist, k = T.ist17(ob, KF, porcha=lambda t: {"den_vol": 1e12} if t == "AFLT" else {})
    assert T.torgovye(ist, k, T.ob_(60, 1, "verh")) == ["ALRS"]


def test_mera_dnej_nezavisimaya_formula():
    """Мера на последний день ряда (хвост, день 67) = медиана оборота в рублях по 60 дням 7…66: закрытие × объём дня (12 баров по OB) — у VTBR цену делим на множитель 5000."""
    ist, k = T.ist17(OB, KF)
    vyh = {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 5}
    p = variant.iz_slovarya({"id": "k38_m", "S1": {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": vyh, "otbor": {"oborot": T.ob_(60, 3)}},
                             "S2": {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": vyh}, "den": "osnovnaya"}).S1
    dni = np.array([ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya").t[-1] // oborot.SUTKI])
    mera = oborot.mera_dnej(ist, p, "osnovnaya", dni)[0]
    cd = 101.0 * np.exp(-3 * T.SIGMA)
    c = np.array(T.istoriya_o() + [cd, cd])
    for i, t in enumerate(T.BUMAGI):
        assert mera[i] == pytest.approx(np.median(c[7:67]) * OB[t] * K.NB, rel=1e-12), t
