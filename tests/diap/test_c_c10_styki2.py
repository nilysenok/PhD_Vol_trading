"""Ц11у (круг 10, ДОП3 разделы 4, 7, 9 п. 9): последние стыки. (1) замок пересчёта `<хэш>@<sha8>` закрыт строкой `cel/peresch.csv` (`c_dannye`); (2) `peresch.csv`
и `propuska_peresch.csv` сверяются с git как `vorota.csv`; (3) `stress` карточки — список троек или словарь по стратегиям, `para_bez_polya` действует и при
`stress`, столбцы S6 `SS`, `sh_god_min` доступны условиям. Только синтетика и временные каталоги; каждая мутация обязана ронять тест."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_dannye as C  # noqa: E402
import c_pokazateli as PK  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_stress as ST  # noqa: E402
import c_variant as V  # noqa: E402
import c_vorota_sverka as SV  # noqa: E402
import test_c_c10_stress as CS  # noqa: E402
import test_c_dannye as T  # noqa: E402
import test_c_stress as S  # noqa: E402

ZH = "h" * 16 + "@abc12345"


# ---------- (1) замок «@» закрыт строкой peresch.csv ----------

def _tmp_fajly(tmp_path, monkeypatch, peresch=()):
    """Подмена НАСТОЯЩИХ файлов проекта на tmp: замок пересчёта есть всегда, строка результата — по `peresch`."""
    puti = {"F_ZAMOK": T._zamok(tmp_path / "zamok.csv", [("S5", ZH), ("S5", "g" * 16 + "@abc12345")]), "F_VOROTA": T._zamok(tmp_path / "vorota.csv"),
            "F_USTOJ": T._zamok(tmp_path / "ustoj.csv"), "F_PERESCH": T._zamok(tmp_path / "peresch.csv", peresch)}
    for imya, put in puti.items():
        monkeypatch.setattr(C, imya, put)


def proverit_zamok_peresch(tmp_path, monkeypatch):
    _tmp_fajly(tmp_path, monkeypatch, peresch=[("S5", ZH)])
    assert C._rezultat_v_nastoyashchih("S5", ZH) is True and C._rezultat_v_nastoyashchih("S6", ZH) is False
    assert C._rezultat_v_nastoyashchih("S5", "h" * 16) is False                # хэш без «@sha8» — другой ключ: открытие базы пересчётом не закрыто
    for put in (tmp_path / "net_takogo.csv", T._zamok(tmp_path / "pusto.csv")):      # подмена `put_vorot` при настоящем замке не открывает пару
        with pytest.raises(C.OtkazVorot, match="уже открывалась"):
            with C.vorota("S5", ZH, put_vorot=put):
                raise AssertionError("ворота открылись при записанном результате пересчёта")
    with C.vorota("S5", "g" * 16 + "@abc12345", put_vorot=tmp_path / "svoj.csv"):          # замок без результата — открывается
        assert C._vorota_otkryty(True) is True


def test_zamok_peresch_zakryt_strokoj_peresch_csv(tmp_path, monkeypatch):
    proverit_zamok_peresch(tmp_path, monkeypatch)


def test_zamok_bez_stroki_peresch_ne_zakryt(tmp_path, monkeypatch):
    _tmp_fajly(tmp_path, monkeypatch)
    assert C._rezultat_v_nastoyashchih("S5", ZH) is False
    with C.vorota("S5", ZH, put_vorot=tmp_path / "svoj.csv"):
        assert C._vorota_otkryty(True) is True


def test_mutaciya_poisk_v_peresch_ubran_lovitsya(monkeypatch, tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    proverit_zamok_peresch(tmp_path / "a", monkeypatch)
    mut = lambda s, h: C._est_stroka(C.F_VOROTA, s, h) or C._est_stroka(C.F_USTOJ, s, h)   # noqa: E731 — прежний поиск без `peresch.csv`
    monkeypatch.setattr(C, "_rezultat_v_nastoyashchih", mut)
    with pytest.raises(AssertionError):
        proverit_zamok_peresch(tmp_path / "b", monkeypatch)


# ---------- (2) peresch.csv и propuska_peresch.csv сверяются с git ----------

def test_peresch_i_propuska_peresch_v_perechne_sverki_s_git():
    assert {"peresch.csv", "propuska_peresch.csv"} <= set(SV.FAJLY_GIT)
    assert {"vorota.csv", "vorota_zamok.csv", "propuska.csv", "vorota_pechat.csv"} <= set(SV.FAJLY_GIT)     # прежний перечень не потерян


def proverit_git_peresch(tmp_path, monkeypatch):
    monkeypatch.setattr(RE, "ROOT", tmp_path)
    kommit = {"peresch.csv": "v,strategiya,hash\n1,S5,x@abc\n", "propuska_peresch.csv": "v,data,nomer\n1,2026-12-07,4\n"}
    for im, tekst in kommit.items():
        (tmp_path / im).write_text(tekst, encoding="utf-8")
    plohie, soob = SV.sverit_s_git(tmp_path, lambda otn: kommit.get(otn))
    assert plohie == [] and any(s.startswith("peresch.csv: 2 строк") for s in soob) and any(s.startswith("propuska_peresch.csv: 2 строк") for s in soob)
    (tmp_path / "peresch.csv").write_text(kommit["peresch.csv"] + "2,S6,y@abc\n", encoding="utf-8")        # дописано — не расхождение
    assert SV.sverit_s_git(tmp_path, lambda otn: kommit.get(otn))[0] == []
    (tmp_path / "peresch.csv").write_text("v,strategiya,hash\n1,S5,podmena@abc\n", encoding="utf-8")        # строка изменена
    (tmp_path / "propuska_peresch.csv").write_text("v,data,nomer\n", encoding="utf-8")                      # строка исчезла
    plohie, _ = SV.sverit_s_git(tmp_path, lambda otn: kommit.get(otn))
    assert "peresch.csv: строка 1 изменена после коммита" in plohie and any(p.startswith("propuska_peresch.csv: строк 1 против 2") for p in plohie)


def test_pravka_peresch_i_propuska_peresch_lovit_git(tmp_path, monkeypatch):
    proverit_git_peresch(tmp_path, monkeypatch)


def test_mutaciya_peresch_vne_sverki_s_git_lovitsya(tmp_path, monkeypatch):
    monkeypatch.setattr(SV, "FAJLY_GIT", ("vorota.csv", "vorota_zamok.csv", "propuska.csv", "vorota_pechat.csv"))
    with pytest.raises(AssertionError):
        proverit_git_peresch(tmp_path, monkeypatch)


# ---------- (3) stress: список или словарь по стратегиям ----------

def test_proverit_stress_spisok_slovar_i_otkazy():
    u = [["sdelok_R", ">=", 1]]
    assert ST.proverit_stress(u) == u and ST.proverit_stress({"S5": u, "S6": [["SS", ">", 1.0], ["sh_god_min", ">", 0]]}) == {
        "S5": u, "S6": [["SS", ">", 1.0], ["sh_god_min", ">", 0]]}
    assert ST.usloviya_strategii(u, "S5") == u and ST.usloviya_strategii({"S6": u}, "S6") == u and ST.usloviya_strategii({"S6": u}, "S5") is None
    for plohoe in ({"S5": [["nesushchestvuet", ">=", 1]]}, {"S6": [["sdelok_R", "==", 1]]}, {"S7": u}, {"S5": u, "S6": [["SS", ">"]]},
                   [["sh_god_x", ">", 0]]):
        with pytest.raises(ST.OtkazStress):
            ST.proverit_stress(plohoe)


def test_slovar_stress_s6_usloviya_prikladyvayutsya_k_s6_a_s5_beretsya_svoe(tmp_path):
    mnogo, _ = CS.schet(tmp_path / "a", {"S6": [["sdelok_R", ">=", 1]], "S5": [["sdelok_R", ">=", 10 ** 6]]}, dopusk=[["R_sharpe_ew", ">", 0.5]])
    assert all(s["dopushchen_d9"] == 1 and s["prichina"] == "" and s["sdelok_R"] == 200 for s in mnogo)       # S6-варианты: условия S6, не S5
    stroga, _ = CS.schet(tmp_path / "b", {"S6": [["sdelok_R", ">=", 201]]}, dopusk=[["R_sharpe_ew", ">", 0.5]])
    assert all(s["dopushchen_d9"] == 0 and "sdelok_R" in s["prichina"] for s in stroga)
    bez, _ = CS.schet(tmp_path / "c", {"S5": [["sdelok_R", ">=", 1]]}, dopusk=[["R_sharpe_ew", ">", 0.5]])   # у S6 ключа нет — правило Д9, новых столбцов нет
    assert all(s["sdelok_R"] == "" and s["dopushchen_d9"] == ST.dopusk_s6(s)[0] for s in bez)


def test_obshchij_spisok_to_zhe_chto_slovar_s_odinakovymi_usloviyami(tmp_path):
    u = [["sdelok_R", ">=", 1], ["dolya_bez_1pct", ">", -1.0]]
    a, _ = CS.schet(tmp_path / "a", u, dopusk=[["R_sharpe_ew", ">", 0.5]])
    b, _ = CS.schet(tmp_path / "b", {"S5": u, "S6": u}, dopusk=[["R_sharpe_ew", ">", 0.5]])
    assert [(s["nomer"], s["dopushchen_d9"], s["prichina"]) for s in a] == [(s["nomer"], s["dopushchen_d9"], s["prichina"]) for s in b]


def test_stolbcy_s6_SS_i_sh_god_min_dostupny_usloviyam_stress(tmp_path):
    z, _ = CS.schet(tmp_path / "a", {"S6": [["SS", ">", -1e9], ["sh_god_min", ">", -1e9]]}, dopusk=[["R_sharpe_ew", ">", 0.5]])
    assert all(s["dopushchen_d9"] == 1 and s["SS"] != "" and s["sh_god_min"] != "" for s in z)
    h, _ = CS.schet(tmp_path / "b", {"S6": [["SS", ">", 1e9]]}, dopusk=[["R_sharpe_ew", ">", 0.5]])
    assert all(s["dopushchen_d9"] == 0 and "SS" in s["prichina"] for s in h)
    k, _ = CS.schet(tmp_path / "c", {"S6": [["sh_god_min", ">", 1e9]]}, dopusk=[["R_sharpe_ew", ">", 0.5]])
    assert all(s["dopushchen_d9"] == 0 and "sh_god_min" in s["prichina"] for s in k)


def test_stress_neizvestnyj_stolbec_v_slovare_otkaz_do_scheta(tmp_path):
    with pytest.raises(ST.OtkazStress):
        CS.schet(tmp_path, {"S6": [["sharpe_R_x", ">=", 1]]})


def stroka_s5(tmp_path, monkeypatch, stress, sh1=1.3, sh2=1.3):
    """Строка допуска S5 № 2 (`para_bez_polya` = 1, пара Шарп 1,2 / 1,2) с ночной опорой; `stress_obshchee` подменён: sdelok_R = 150, dolya_bez_1pct = 0,8."""
    papka, kart = tmp_path / "cel", tmp_path / "kart"
    para, s = S.op5(), S.op5(filtr_obem=2.0)
    S.v_reestr(papka, para, 1, r1=1.2, r2=1.2)
    S.v_reestr(papka, s, 2, r1=sh1, r2=sh2)
    S.kartochka(kart, [(1, para, {}), (2, s, {"para_bez_polya": 1})])
    vse = ST.varianty_v_reestre(ST.PR.chitat_kartochku("T9", kart), RE.chitat(papka), S.SHA, V)
    r, rez = S.rez_nochi(god=2017)
    okna = {"R": (pd.Timestamp("2017-03-01"), pd.Timestamp("2017-03-06")), "R1": (pd.Timestamp("2017-03-01"), pd.Timestamp("2017-03-03")),
            "R2": (pd.Timestamp("2017-03-04"), pd.Timestamp("2017-03-06"))}
    monkeypatch.setattr(ST, "stress_obshchee", lambda *a, **k: {"sharpe_R": 1.0, "ss_bez_1pct": 0.8, "dolya_bez_1pct": 0.8, "ubrano_sdelok": 1, "sdelok_R": 150})
    return ST._stroka(vse[1], {e["nomer_v_kartochke"]: e for e in vse}, {**r, "stavka": None}, SimpleNamespace(poschitat=lambda *a, **k: rez), PK, okna,
                      ST.proverit_stress(stress))


def proverit_para_pri_stress(tmp_path, monkeypatch, stress, sh1, sh2, dop):
    z = stroka_s5(tmp_path, monkeypatch, stress, sh1, sh2)
    assert z["sdelok_R"] == 150 and z["para_bez_polya"] == 1 and (z["sharpe_pary_R1"], z["sharpe_pary_R2"]) == (1.2, 1.2)
    assert z["dopushchen_d9"] == dop and (dop == 1) == (z["prichina"] == "")          # условия stress верны, решает правило пары: строго выше в R1 и в R2
    if dop == 0:
        assert "не выше пары" in z["prichina"] and "sdelok_R" not in z["prichina"]


@pytest.mark.parametrize("stress", [[["sdelok_R", ">=", 100]], {"S5": [["sdelok_R", ">=", 100]]}])
@pytest.mark.parametrize("sh1, sh2, dop", [(1.3, 1.3, 1), (1.2, 1.3, 0), (1.3, 1.2, 0)])
def test_para_bez_polya_dejstvuet_pri_stress(tmp_path, monkeypatch, stress, sh1, sh2, dop):
    proverit_para_pri_stress(tmp_path, monkeypatch, stress, sh1, sh2, dop)


def test_stress_ne_proshel_pri_para_ok_prichina_ot_stress(tmp_path, monkeypatch):
    z = stroka_s5(tmp_path / "a", monkeypatch, {"S5": [["sdelok_R", ">=", 151]]}, 1.3, 1.3)   # пара в порядке, условие stress нет
    assert z["dopushchen_d9"] == 0 and "sdelok_R" in z["prichina"] and "не выше пары" not in z["prichina"]
    z = stroka_s5(tmp_path / "b", monkeypatch, {"S5": [["sdelok_R", ">=", 151]]}, 1.2, 1.3)       # обе причины в строке
    assert z["dopushchen_d9"] == 0 and "sdelok_R" in z["prichina"] and "не выше пары" in z["prichina"]


def test_mutaciya_para_ignoriruetsya_pri_stress_lovitsya(tmp_path, monkeypatch):
    proverit_para_pri_stress(tmp_path / "a", monkeypatch, [["sdelok_R", ">=", 100]], 1.2, 1.3, 0)
    monkeypatch.setattr(ST, "_para_prichiny", lambda v, para: [])                            # мутант: пара при stress не проверяется
    with pytest.raises(AssertionError):
        proverit_para_pri_stress(tmp_path / "b", monkeypatch, [["sdelok_R", ">=", 100]], 1.2, 1.3, 0)


def proverit_svoi_usloviya_s5(tmp_path, monkeypatch):
    z = stroka_s5(tmp_path, monkeypatch, {"S5": [["sdelok_R", ">=", 100]], "S6": [["sdelok_R", ">=", 10 ** 6]]})
    assert z["dopushchen_d9"] == 1 and z["prichina"] == ""


def test_mutaciya_usloviya_s6_primeneny_k_s5_lovitsya(tmp_path, monkeypatch):
    proverit_svoi_usloviya_s5(tmp_path / "a", monkeypatch)
    monkeypatch.setattr(ST, "usloviya_strategii", lambda stress, s: stress["S6"] if isinstance(stress, dict) else stress)   # мутант: S6 для всех
    with pytest.raises(AssertionError):
        proverit_svoi_usloviya_s5(tmp_path / "b", monkeypatch)
