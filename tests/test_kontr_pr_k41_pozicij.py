"""K41, поле `maks_pozicij` (дневной движок, 17 бумаг; синтетика `kontr_pr_k41`): известные ответы — 4 претендента при m = 3 (берутся три сильнейших, сила — по модулю), место освобождается
после выхода (граница: выход на закрытии дня D−1 освобождает место на D, выход на закрытии D — нет), отклонённая сделка не возвращается, порядок бумаг и равная сила, отбор одинаков при обоих
исполнениях, у допущенных бумаг ряды те же, что без предела, у отклонённых — нули; сделка с общим баром (выход и вход на одном баре) и дивиденд отклонённой сделки (прямой тест `primenit`);
ошибки загрузки; `ves` вместе с `maks_pozicij`."""
import numpy as np
import pytest

import kontr_pr_k41 as T
from moex_volatility.kontr.pravila import maks_pozicij as mp, variant

A4 = {"AFLT": {100: 90.0}, "ALRS": {100: 92.0}, "HYDR": {100: 94.0}, "IRAO": {100: 96.0}}      # |z|: 4,156 > 4,110 > 4,020 > 3,810
OSV = {"AFLT": {100: 90.0}, "ALRS": {100: 92.0}, "HYDR": {100: 94.0}, "IRAO": {105: 90.0}, "LKOH": {106: 90.0}}


def itog(dips, m, es=(0, 1), bumagi=T.BUMAGI, tikery=T.BUMAGI):
    return T.baru(T.istochnik(dips, tikery), T.pravila(m), es, bumagi)


@pytest.mark.parametrize("e", [0, 1])
def test_chetyre_pretendenta_m3_berutsya_tri_silnejshih(e):
    x = itog(A4, 3)
    assert T.torgovali(x, e) == ["AFLT", "ALRS", "HYDR"]                       # слабейший (IRAO) отклонён
    assert T.torgovali(itog(A4, None), e) == ["AFLT", "ALRS", "HYDR", "IRAO"]   # контроль: без предела торгуют все четыре
    assert T.torgovali(itog(A4, 4), e) == ["AFLT", "ALRS", "HYDR", "IRAO"]      # m = числу претендентов — отклонённых нет


def test_sila_po_modulyu_korotkaya_silnee_dlinnyh():
    """AFLT — рывок вверх (короткая, z = +4,22): по модулю сильнее трёх длинных (−4,16 … −4,02); со знаком он бы стоял по очереди z, а не |z|."""
    dips = {"AFLT": {100: 121.0}, "ALRS": {100: 90.0}, "HYDR": {100: 92.0}, "IRAO": {100: 94.0}}
    for e in (0, 1):
        assert T.torgovali(itog(dips, 3), e) == ["AFLT", "ALRS", "HYDR"]
        assert T.torgovali(itog(dips, 1), e) == ["AFLT"]
        assert T.sdelki(itog(dips, 1), e)["AFLT"][0, 1] == -1.0                 # короткая сделка


@pytest.mark.parametrize("e", [0, 1])
def test_zanyatoe_mesto_osvobozhdaetsya_posle_vyhoda_i_otklonyonnaya_ne_vozvrashchaetsya(e):
    """Три сделки открыты на барах 100…105 (выход по закрытию 105 при e = 0; решение о выходе на закрытии 105 при e = 1). IRAO сигналит на баре 105 (день выхода — место ещё занято
    на закрытии 104) — отклонена; LKOH на баре 106 — место свободно — допущена. IRAO позже не торгует (контроль: без предела торгует)."""
    x = itog(OSV, 3)
    assert T.torgovali(x, e) == ["AFLT", "ALRS", "HYDR", "LKOH"]
    assert T.torgovali(itog(OSV, None), e) == ["AFLT", "ALRS", "HYDR", "IRAO", "LKOH"]
    assert not x[0][e]["IRAO"].any() and not x[1][e]["IRAO"].any() and not x[2][e]["IRAO"].any()      # позиция, доход, комиссия отклонённой — нули


@pytest.mark.parametrize("e", [0, 1])
def test_otklonyonnaya_ne_vozvrashchaetsya_pri_dlyashchemsya_signale(e):
    """У IRAO закрытие 96 держится на барах 100…104: автомат в этой сделке (сигналы 101…104 при открытой позиции входов не дают); отклонена целиком — повторного входа по той же сделке нет."""
    dips = {**A4, "IRAO": {b: 96.0 for b in range(100, 105)}}
    x = itog(dips, 3)
    assert T.torgovali(x, e) == ["AFLT", "ALRS", "HYDR"] and not x[0][e]["IRAO"].any()


@pytest.mark.parametrize("e", [0, 1])
def test_dopushchennye_kak_bez_predela_otklonyonnye_nuli(e):
    b, x = itog(OSV, None), itog(OSV, 3)
    for t in T.BUMAGI:
        for i in range(3):
            if t != "IRAO":
                assert np.array_equal(x[i][e][t], b[i][e][t]), (t, i)           # независимые бумаги: допущенные — побайтно как без предела
    assert [len(a) for a in T.sdelki(x, e).values() if len(a)] == [1, 1, 1, 1]
    assert sum(len(a) for a in T.sdelki(x, e).values()) < sum(len(a) for a in T.sdelki(b, e).values())


def test_poryadok_bumag_ne_vliyaet():
    pryamo = itog(OSV, 3)
    obratno = itog(OSV, 3, bumagi=tuple(reversed(T.BUMAGI)), tikery=tuple(reversed(T.BUMAGI)))
    for e in (0, 1):
        for i in range(3):
            assert all(np.array_equal(pryamo[i][e][t], obratno[i][e][t]) for t in T.BUMAGI)
        assert T.torgovali(pryamo, e) == T.torgovali(obratno, e)


def test_ravnaya_sila_po_imeni_bumagi():
    """AFLT и ALRS с одинаковым рядом (равная сила), IRAO слабее: m = 1 — AFLT (имя раньше), в любом порядке бумаг; m = 2 — обе."""
    dips = {"ALRS": {100: 90.0}, "AFLT": {100: 90.0}, "IRAO": {100: 96.0}}
    for bu in (T.BUMAGI, tuple(reversed(T.BUMAGI))):
        assert T.torgovali(itog(dips, 1, bumagi=bu), 0) == ["AFLT"]
        assert T.torgovali(itog(dips, 2, bumagi=bu), 0) == ["AFLT", "ALRS"]


def test_otbor_odinakov_pri_oboih_ispolneniyah():
    """Решение на закрытии дня сигнала: те же допущенные при «закрытие t» и «следующий бар» (в обоих сценариях); входы — на барах s и s + 1."""
    for dips in (A4, OSV):
        x = itog(dips, 3)
        assert T.torgovali(x, 0) == T.torgovali(x, 1)
        a0, a1 = T.sdelki(x, 0), T.sdelki(x, 1)
        assert {t: (a[:, 0] + 1).tolist() for t, a in a0.items() if len(a)} == {t: a[:, 0].tolist() for t, a in a1.items() if len(a)}


def test_m_ne_men_chisla_signalov_nichego_ne_menyaet():
    assert [a.tolist() for a in T.sdelki(itog(OSV, 17), 0).values()] == [a.tolist() for a in T.sdelki(itog(OSV, None), 0).values()]


# ---- прямой тест второго прохода: общий бар, дивиденд ------------------------------------------------------------------------------------------
def seriya():
    """Бумага X: сделка A (вход на закрытии бара 2, выход на закрытии 5) и сделка B (вход на закрытии бара 5 — тот же бар; выход на закрытии 7); дивиденд сделки A — 0,05 на баре 4.
    Бумага Y: сильная сделка (вход бар 1, выход бар 9) — занимает единственное место (m = 1) раньше X."""
    pos = {"X": np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0.0]), "Y": np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0.0])}
    gro = {"X": np.array([0, 0, 0, 0.01, 0.05 + 0.02, 0.03, 0.04, 0.01, 0, 0, 0.0]), "Y": np.array([0, 0, .01, .01, .01, .01, .01, .01, .01, .01, 0.0])}
    kom = {"X": np.array([0, 0, 1, 0, 0, 2, 0, 1, 0, 0, 0.0]), "Y": np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0.0])}
    tr = {"X": np.array([[2, 1, 0.01 + 0.07 + 0.03, 2.0], [5, 1, 0.04 + 0.01, 2.0]]), "Y": np.array([[1, 1, 0.09, 2.0]])}
    return pos, gro, kom, tr


def test_obshchij_bar_i_dividend_otklonyonnoj_sdelki():
    pos, gro, kom, tr = seriya()
    dat = {t: np.arange(11) for t in pos}
    sila = {"X": np.array([5.0, 5.0]), "Y": np.array([9.0])}
    p, g, k, a = mp.primenit(1, 0, ("X", "Y"), pos, gro, kom, tr, sila, dat, {"X": (0, 11), "Y": (0, 11)})
    assert a["X"].shape == (0, 4) and a["Y"].shape == (1, 4)                      # обе сделки X отклонены (Y сильнее и занимает место)
    for z in (p["X"], g["X"], k["X"]):
        assert not z.any()                                                       # в том числе дивиденд 0,05 сделки A
    assert np.array_equal(g["Y"], gro["Y"]) and np.array_equal(p["Y"], pos["Y"])
    p, g, k, a = mp.primenit(1, 0, ("X",), {"X": pos["X"]}, {"X": gro["X"]}, {"X": kom["X"]}, {"X": tr["X"]}, {"X": sila["X"]}, dat, {"X": (0, 11)})
    assert a["X"].tolist() == [tr["X"][0].tolist()]                              # B на баре выхода A: на закрытии 4 место A занято, m = 1 — B отклонена, A допущена
    assert g["X"].tolist() == pytest.approx([0, 0, 0, 0.01, 0.07, 0.03, 0, 0, 0, 0, 0])      # бар 5: остаётся доля A (0,03), доля B (0) снята; бары 6, 7 — нули
    assert k["X"].tolist() == [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0] and p["X"].tolist() == [0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0]


def test_vhodnye_massivy_ne_menyayutsya_i_period_filtruet_sdelki():
    pos, gro, kom, tr = seriya()
    kopii = {(i, t): x[t].copy() for i, x in enumerate((pos, gro, kom, tr)) for t in x}
    dat = {t: np.arange(11) for t in pos}
    sila = {"X": np.array([5.0, 5.0]), "Y": np.array([9.0])}
    a = mp.primenit(3, 0, ("X", "Y"), pos, gro, kom, tr, sila, dat, {"X": (3, 11), "Y": (0, 11)})[3]
    assert a["X"].shape == (1, 4) and a["X"][0, 0] == 5                          # вход A (бар 2) раньше начала периода — не в списке; B допущена (при m = 3 места хватает: Y, A, B)
    assert all(np.array_equal(x[t], kopii[(i, t)]) for i, x in enumerate((pos, gro, kom, tr)) for t in x)


# ---- загрузка ------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_oshibki_zagruzki_maks_pozicij():
    vyh = {"srednyaya": {"tip": "net"}, "max_bar": 5}
    baza = {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": vyh}
    pl = {"id": "t", "S2": baza}

    def ok(**kw):
        return variant.iz_slovarya({**pl, "S1": {**baza, **kw}}).S1

    assert ok(maks_pozicij=3).maks_pozicij == 3 and ok().maks_pozicij is None
    for kw in ({"maks_pozicij": 0}, {"maks_pozicij": -1}, {"maks_pozicij": 2.5}, {"maks_pozicij": True},
               {"maks_pozicij": 3, "ansambl": {"vhod.porog": [2.0, 2.5]}}, {"maks_pozicij": 3, "vhod_limit": {"x": 0.5, "dnej": 3}},
               {"maks_pozicij": 3, "tf_signala": "4h", "tf_vhoda": "4h"}):
        with pytest.raises(variant.VariantOshibka, match="maks_pozicij|vhod_limit|ansambl"):
            ok(**kw)
    with pytest.raises(variant.VariantOshibka, match="maks_pozicij"):
        variant.iz_slovarya({"id": "t", "den": "osnovnaya", "S2": baza, "S1": {"tf_signala": "10m", "tf_vhoda": "10m", "napravleniya": "obe", "vyhod": {"srednyaya": {"tip": "net"}},
                                                                             "razryv_otkr": {"sila": "z", "okno": 5, "porog": 1.5}, "maks_pozicij": 3}})


# ---- ves для дневных -----------------------------------------------------------------------------------------------------------------------------------------------
def test_ves_dlya_dnevnyh_cherez_maks_pozicij():
    """`ves.mnozhitel` 3,4 при `maks_pozicij` 5 допустим (3,4 · 5 = 17), 3,5 · 5 — ошибка, без `maks_pozicij` — ошибка; позиция, доход, комиссия и столбцы сделок ровно × 3,4."""
    assert T.pravila(5, 3.4).ves.mnozhitel == 3.4
    for m, mn in ((5, 3.5), (None, 3.4)):
        with pytest.raises(variant.VariantOshibka, match="mnozhitel|maks_pozicij"):
            T.pravila(m, mn)
    from moex_volatility.kontr.pravila import pokazateli_schet as ps
    ist = T.istochnik(A4)
    per = T.types.SimpleNamespace(konec=T.pd.Timestamp("2020-12-31"), nachalo=T.START, nachalo_okna=None)
    b = ps.barnye_ryady(ist, "S1", T.pravila(3), (0, 1), per, T.BUMAGI, T.COMM, False, 0, T.START, den="fajl")
    v = ps.barnye_ryady(ist, "S1", T.pravila(3, 3.4), (0, 1), per, T.BUMAGI, T.COMM, False, 0, T.START, den="fajl")
    for e in (0, 1):
        for t in T.BUMAGI:
            for i in range(3):
                assert np.allclose(v[i][e][t], 3.4 * b[i][e][t], rtol=1e-12, atol=0)
            (a,), (c,) = b[3][e][t], v[3][e][t]
            assert a.shape == c.shape and (not len(a) or np.allclose(c[:, 2:], 3.4 * a[:, 2:], rtol=1e-12))
    assert sum(len(x[0]) for x in v[3][0].values()) == 3 and np.abs(v[1][0]["AFLT"]).sum() > 0
