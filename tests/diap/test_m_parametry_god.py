"""M10a, раздел Б: m_parametry_god.py — лучшие параметры года Y против лучших на годах до Y, по бумагам. Синтетика с известным ответом:
две бумаги, сетка 3 × 3 (sig a ∈ {1, 2, 10} × rm b ∈ {10, 20, 30}, ex — одно значение); заданы лучшая прошлого (P) и лучшая года (Y)
каждой бумаги. Мутация: год Y попадает в окно «до Y» — выбор прошлого меняется, тест это ловит."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_parametry_god as PG  # noqa: E402
import m_ustojchivost as U  # noqa: E402
from m_chtenie import Kesh  # noqa: E402

SIG, RM, EX = [{"a": 1}, {"a": 2}, {"a": 10}], [{"b": 10}, {"b": 20}, {"b": 30}], [{"c": 0}]
# бумага → (позиция P в сетке (i_sig, i_rm), позиция Y): A: P a=1,b=10 / Y a=10,b=10; B: P a=2,b=20 / Y a=2,b=30
ZADANO = {"A": ((0, 0), (2, 0)), "B": ((1, 1), (1, 2))}


def nomer(i, j):
    return i * 3 + j  # (i_sig · n_rm + i_rm) · n_ex + i_ex, n_ex = 1


def kesh_sintetika():
    daty = pd.bdate_range("2020-01-01", "2025-12-31").values.astype("datetime64[D]")
    n = len(daty)
    ryady, poz = {}, {}
    for k, t in enumerate(sorted(ZADANO)):
        lr = np.random.default_rng(10 + k).normal(0.0, 0.03, n)
        orakul = np.sign(lr).astype(np.int8)
        pos = np.tile(-orakul, (9, 1))  # все — «антиоракул»: Шарп ниже нуля на любом окне
        (ip, jp), (iy, jy) = ZADANO[t]
        po_date = daty.astype("datetime64[D]")
        pos[nomer(ip, jp)] = np.where((po_date >= np.datetime64("2021-10-01")) & (po_date <= np.datetime64("2021-12-31")), orakul, 0)
        pos[nomer(iy, jy)] = np.where(po_date.astype("datetime64[Y]") == np.datetime64("2022"), orakul, 0)
        ryady[t] = np.array([daty.astype(np.int64), np.exp(np.cumsum(lr)), lr])
        poz[("S", t)] = (pos, np.arange(9, dtype=np.int32))
    return Kesh(poz=poz, ryady=ryady, razmery={"S": (3, 3, 1)}, warmup=5, opisanie=lambda s: (SIG, RM, EX))


@pytest.fixture(scope="module")
def kesh():
    return kesh_sintetika()


def vybory_2022(kesh):
    return [v for t in kesh.tikery for v in PG.luchshie_bumagi(kesh, "S", t) if v["god"] == 2022]


def test_m_parametry_god_nahodit_zadannye_luchshie(kesh):
    for v in vybory_2022(kesh):
        (ip, jp), (iy, jy) = ZADANO[v["ticker"]]
        assert (v["cfg_proshlogo"], v["cfg_goda"]) == (nomer(ip, jp), nomer(iy, jy)), v
        assert v["sharp_vybrannoj_v_proshlom"] > 0 and v["sharp_luchshej_goda"] > 0


def test_m_parametry_god_myutaciya_god_v_okne_do_y_lovitsya(kesh, monkeypatch):
    """Подложенная ошибка: окно «до Y» доходит до конца года Y. Тест выше обязан падать: лучшая прошлого становится лучшей года."""
    ishodnoe = U.okna_goda
    monkeypatch.setattr(U, "okna_goda", lambda k, t, g: ((ishodnoe(k, t, g)[0][0], ishodnoe(k, t, g)[1][1]), ishodnoe(k, t, g)[1]))
    for v in vybory_2022(kesh):
        (ip, jp), (iy, jy) = ZADANO[v["ticker"]]
        assert v["cfg_proshlogo"] != nomer(ip, jp)  # при честном окне здесь равенство (тест выше)
        assert v["cfg_proshlogo"] == nomer(iy, jy)


def test_m_parametry_god_tablica_par_sovpadenie_i_shagi_setki(kesh):
    pary = PG.razvernut(kesh, vybory_2022(kesh))
    assert len(pary) == 2 * 2 * 3  # бумаги × комиссии × параметры
    r = {(x.ticker, x.komissiya, x.parametr): x for x in pary.itertuples()}
    for comm in (0.004, 0.0005):
        a = r[("A", comm, "sig.a")]
        assert (a.znachenie_goda, a.znachenie_proshlogo, a.sovpalo, a.rasstoyanie_shagov) == ("10", "1", "нет", 2)  # 2 шага, а не 9
        b = r[("A", comm, "rm.b")]
        assert (b.sovpalo, b.rasstoyanie_shagov, b.vse_parametry_sovpali) == ("да", 0, "нет")
        a2, b2 = r[("B", comm, "sig.a")], r[("B", comm, "rm.b")]
        assert (a2.sovpalo, a2.rasstoyanie_shagov, b2.sovpalo, b2.rasstoyanie_shagov) == ("да", 0, "нет", 1)
        c = r[("B", comm, "ex.c")]
        assert c.uporyadochen == "нет" and c.sovpalo == "да" and pd.isna(c.rasstoyanie_shagov)
    assert set(pary["pometka"]) == {PG.POMETKA}


def test_m_parametry_god_svodka_dolya_mediana_i_sluchajnyj_vybor(kesh):
    sv = PG.svodka(PG.razvernut(kesh, vybory_2022(kesh)), kesh)
    for comm in (0.004, 0.0005):
        x = sv[sv["komissiya"] == comm].set_index("parametr")
        assert (x.loc["sig.a", "par"], x.loc["sig.a", "sovpalo"], x.loc["sig.a", "dolya_sovpadenij"]) == (2, 1, 0.5)
        assert x.loc["sig.a", "mediana_rasstoyaniya_shagov"] == 1.0 and x.loc["rm.b", "mediana_rasstoyaniya_shagov"] == 0.5
        assert x.loc["sig.a", "dolya_pri_sluchajnom_vybore"] == pytest.approx(1 / 3) and x.loc["ex.c", "dolya_pri_sluchajnom_vybore"] == 1.0
        assert x.loc["ex.c", "dolya_sovpadenij"] == 1.0
        v = x.loc[PG.VSE]
        assert (v["par"], v["sovpalo"], v["dolya_sovpadenij"]) == (2, 0, 0.0) and v["dolya_pri_sluchajnom_vybore"] == pytest.approx(1 / 9)


def test_m_parametry_god_uslovnyj_parametr_nichego_ne_razduvaet():
    """«Нет параметра» у обеих конфигураций — совпадение в общей доле, но не в доле среди пар, где параметр есть у обеих."""
    konfigi = {0: {"sig": {"s": 1}, "rm": {"b": 1, "x": 5}, "ex": {"c": 0}}, 1: {"sig": {"s": 1}, "rm": {"b": 2}, "ex": {"c": 0}}}
    k = SimpleNamespace(opisanie=lambda s: ([{"s": 1}], [konfigi[0]["rm"], konfigi[1]["rm"]], [{"c": 0}]), chislo_konfig=lambda s: 2,
                        opisat_konfig=lambda s, cfg: konfigi[cfg])
    vyb = [{"strategiya": "S", "ticker": "A", "god": 2022 + i, "komissiya": 0.004, "cfg_goda": g, "cfg_proshlogo": p,
            "sharp_luchshej_goda": 1.0, "sharp_vybrannoj_v_proshlom": 1.0} for i, (g, p) in enumerate([(0, 0), (1, 1), (0, 1)])]
    x = PG.svodka(PG.razvernut(k, vyb), k).set_index("parametr").loc["rm.x"]
    assert (x["par"], x["sovpalo"]) == (3, 2) and x["dolya_pri_sluchajnom_vybore"] == 0.5  # значения сетки: 5 и «нет»
    assert (x["par_parametr_u_obeih"], x["dolya_sovpadenij_sredi_nih"], x["dolya_pri_sluchajnom_sredi_nih"]) == (1, 1.0, 1.0)


def test_m_parametry_god_shkala_filter_set_i_otsutstvuyushchie_parametry():
    k = SimpleNamespace(opisanie=lambda s: ([{"filter_set": 2}, {"filter_set": 3}], [{"b": 1, "x": 5}, {"b": 2}, {"b": 4, "x": 6}],
                                            [{"flag": True}, {"flag": False}]))
    st = PG.setka_parametrov(k, "S")
    assert st["sig.filter_set"] == [2, 3] and not PG.uporyadochen("sig.filter_set", st["sig.filter_set"])  # метки, не шкала
    assert st["rm.x"] == [5, 6, None] and st["rm.b"] == [1, 2, 4]
    assert PG.uporyadochen("rm.b", st["rm.b"]) and not PG.uporyadochen("ex.flag", st["ex.flag"])  # bool — не шкала
    assert PG.rasstoyanie(st["rm.b"], 1, 4) == 2 and PG.rasstoyanie(st["rm.x"], 5, None) is None


def test_m_parametry_god_sharpy_sovpadayut_s_m1(kesh, monkeypatch):
    """Те же определения, что у m_ustojchivost.ustojchivost_bumagi: Шарпы лучших равны таблице M1 (тот же расчёт на том же кэше)."""
    monkeypatch.setattr(U, "Kesh", lambda papka: kesh)
    ust = pd.DataFrame([r for t in kesh.tikery for r in U.ustojchivost_bumagi("-", "S", t)[0]])
    vybory = [v for t in kesh.tikery for v in PG.luchshie_bumagi(kesh, "S", t)]
    assert PG.sverka_s_m1(vybory, ust) < 1e-12
    ust["sharp_luchshej_goda"] += 1e-3  # подложенное расхождение ловится
    assert PG.sverka_s_m1(vybory, ust) > 5e-4
