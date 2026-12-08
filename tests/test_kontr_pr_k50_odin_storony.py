"""K50, поле `razryv_otkr.maks_signalov_storony`: известные ответы на 17 рядах — число сигналов считается по той же стороне (после порогов сторон и `ili`, до остальных отборов):
4 сигнала вверх и 2 вниз при n = 3 — исполняются только 2 вниз (покупки); граница n включена; результат не зависит от порядка бумаг; число сигналов не зависит от запрета коротких.
День D = 6 (бар 72), исполнения «закрытие t» (бар 72) и «следующий бар» (бар 73)."""
import pytest

import kontr_pr_k37 as H
import kontr_pr_k50 as T
from moex_volatility.kontr.pravila import odin_storony, razryv_otkr, variant, zapret_korotkih as zk

L, S = T.LONG, T.SHORT
SHEST = {"AFLT": S, "ALRS": S, "HYDR": S, "IRAO": S, "LKOH": L, "SBER": L}      # 4 вверх (продажи), 2 вниз (покупки)
PRODAZHI = {t: -1.0 for t in ("AFLT", "ALRS", "HYDR", "IRAO")}
POKUPKI = {"LKOH": 1.0, "SBER": 1.0}


def sd(sig, n, **kw):
    return T.sd17(sig, {"maks_signalov_storony": n, **kw})


def test_4_vverh_i_2_vniz_pri_n_3_ispolnyayutsya_tolko_2_vniz():
    x = sd(SHEST, 3)
    for e in (0, 1):
        assert T.torg(x, e) == POKUPKI
        assert [x[e][t][0, 0] for t in ("LKOH", "SBER")] == [float(H.BAR_D + e)] * 2


def test_granica_vklyuchena_n_4_i_n_2():
    for e in (0, 1):
        assert T.torg(sd(SHEST, 4), e) == {**PRODAZHI, **POKUPKI}
        assert T.torg(sd(SHEST, 2), e) == POKUPKI                                              # 2 ≤ 2 — покупки; 4 > 2 — продаж нет
        assert T.torg(sd(SHEST, 1), e) == {}                                                   # 2 > 1 и 4 > 1


def test_maks_signalov_po_obeim_storonam_dayot_drugoj_otvet():
    assert T.torg(T.sd17(SHEST, {"maks_signalov": 3})) == {}                                   # 6 > 3: сделок нет вовсе


def test_odna_storona_ne_blokiruet_druguyu():
    ok = {"AFLT": S, "ALRS": S, "HYDR": S, "IRAO": S, "LKOH": S}                                # 5 вверх
    assert T.torg(sd(dict(ok, SBER=L), 4)) == {"SBER": 1.0}                                    # продажи заблокированы (5 > 4), покупка идёт
    assert T.torg(sd(dict(ok, SBER=L), 5)) == {**{t: -1.0 for t in ok}, "SBER": 1.0}


def test_rezultat_ne_zavisit_ot_poryadka_bumag():
    obr = tuple(reversed(H.BUMAGI))
    a, b = sd(SHEST, 3), T.sd17(SHEST, {"maks_signalov_storony": 3}, tikery=obr, bumagi=obr)
    for e in (0, 1):
        for t in H.BUMAGI:
            assert a[e][t].tolist() == b[e][t].tolist()


def test_porog_storon_schitaet_signaly_po_poroga_storony():
    """Пороги сторон 2,5 / 2,0: разрыв вверх 2,2σ — сигнал (продажа), вниз 2,2σ — нет; три продажи при n = 2 заблокированы, покупка 5σ идёт."""
    ps = {"porog_storon": {"dlinnye": 2.5, "korotkie": 2.0}}
    sig = {"AFLT": 2.2, "ALRS": 2.2, "HYDR": 2.2, "IRAO": -2.2, "LKOH": -2.2, "SBER": L}
    assert T.torg(sd(sig, 2, **ps)) == {"SBER": 1.0}
    assert T.torg(sd(sig, 3, **ps)) == {"AFLT": -1.0, "ALRS": -1.0, "HYDR": -1.0, "SBER": 1.0}


def test_ili_vhodit_v_schet_storony():
    """`ili` (z, порог 0,5): разрыв вверх 1σ — сигнал по второму условию; 4 таких продажи: при n = 4 идут, при n = 3 заблокированы (покупки 5σ идут); без `ili` 1σ ниже порога 1,5 — продаж нет."""
    ili = {"ili": {"sila": "z", "okno": 5, "porog": 0.5}}
    sig = {"AFLT": 1.0, "ALRS": 1.0, "HYDR": 1.0, "IRAO": 1.0, "LKOH": L, "SBER": L}
    assert T.torg(sd(sig, 4, **ili)) == {**PRODAZHI, **POKUPKI}
    assert T.torg(sd(sig, 3, **ili)) == POKUPKI
    assert T.torg(sd(sig, 4)) == POKUPKI


def test_chislo_signalov_ne_zavisit_ot_zapreta_korotkih(tmp_path, monkeypatch):
    """Продажи в день запрета считаются: число сигналов дня — до отбора запрета (и сами продажи не открываются)."""
    f = tmp_path / "z.csv"
    f.write_text("data_nachala,data_konca,chto,istochnik\n2015-01-13,2015-01-13,x,y\n", encoding="utf-8")      # день D = 13.01.2015
    monkeypatch.setattr(zk, "FAJL", f)
    zk._chitat.cache_clear()
    ist, _ = H.istochnik17(SHEST)
    p = T.variant17({"maks_signalov_storony": 3, "zapret_korotkih": True}).S1
    c = odin_storony.chislo(razryv_otkr.signal, razryv_otkr.napravleniya, ist, p, False, "osnovnaya", None)
    assert list(c.values()) == [[2, 4]]
    assert T.torg(T.sd17(SHEST, {"maks_signalov_storony": 4, "zapret_korotkih": True})) == POKUPKI
    zk._chitat.cache_clear()


def test_maks_signalov_storony_null_ne_menyaet_prezhnih_sdelok():
    a = T.sd17(SHEST, {"maks_signalov": 6})
    b = T.sd17(SHEST, {"maks_signalov": 6, "maks_signalov_storony": None})
    assert all(a[e][t].tolist() == b[e][t].tolist() for e in (0, 1) for t in H.BUMAGI) and len(T.torg(a)) == 6


def test_sovmestimost_s_polyami_kruga():
    bl = {"porog_storon": {"dlinnye": 2.5, "korotkie": 2.0}, "zapret_korotkih": True, "ili": {"sila": "polosa_doh", "okno": 5, "porog": 1.0}}
    p = T.T.pravila(maks_signalov=None, maks_signalov_storony=3, **bl, pr_kw={"ves": {"mnozhitel": 2.0}})
    assert p.razryv_otkr.maks_signalov_storony == 3 and p.ves.mnozhitel == 2.0                 # 2 · 2 · 3 = 12 ≤ 17
    assert T.T.pravila(maks_signalov=None, maks_signalov_storony=4, pr_kw={"ves": {"mnozhitel": 2.125}}).ves.mnozhitel == 2.125      # 2,125 · 8 = 17 — граница
    with pytest.raises(variant.VariantOshibka, match="mnozhitel"):
        T.T.pravila(maks_signalov=None, maks_signalov_storony=3, pr_kw={"ves": {"mnozhitel": 3.0}})                                  # 3 · 6 = 18 > 17
