"""Ц17д (круг 12, ДОП5 разделы 6, 7): годовые Шарпы S5 при `stress`, раздел «Умолчания, принятые без владельца», N с просмотрами `prosmotry_c12_<S>.csv`.
Синтетика с известным ответом (ожидания считает тест). Каталог кода — `C_DIAP_SKRIPTY`. В сеть и к настоящим данным не ходит."""
import math
import os
import sys
from math import sqrt
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c as C  # noqa: E402
import c_otchet as OT  # noqa: E402
import c_pokazateli as PK  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_stress as ST  # noqa: E402
import c_variant as V  # noqa: E402
import test_c_otchet as TO  # noqa: E402
import test_c_otchet_dop as TOD  # noqa: E402
import test_c_stress as S  # noqa: E402

lines, tekushchij = TOD.lines, TOD.tekushchij


# ---------------------------------------------------------------- годовые Шарпы S5 при `stress`

def _rez():
    return {"dni": S.tablica_dnej(), "sdelki": S.sdelki_100()}


def test_godovye_sharpe_s5_srez_ryada_R_shkala_goda():
    dni, kr = S.tablica_dnej(), S.stavka()
    v = ST.stress_s5_gody(dni, kr, S.OKNA["R"], S.BUM, PK, gody=(2017, 2018))
    daty, total, exc = S.ryad_ruchnoj(dni, kr, S.OKNA["R"], 3)
    for g in (2017, 2018):
        m = (daty >= pd.Timestamp(g, 1, 1)) & (daty <= pd.Timestamp(g, 12, 31))
        ozhid = exc[m].mean() * sqrt(m.sum() / (365 / 365.25)) / total[m].std(ddof=1)
        assert v[f"sh_{g}"] == pytest.approx(ozhid, rel=1e-12)
    assert v["sh_god_min"] == min(v["sh_2017"], v["sh_2018"]) and "SS" not in v      # SS у S5 остаётся пустым


def test_godovye_sharpe_s5_dayut_tot_zhe_chislo_chto_s6():
    """Одно определение на оба: те же ключи и значения, что `stress_s6` (`sharpe_po_godam`)."""
    dni, kr = S.tablica_dnej(), S.stavka()
    s6 = ST.stress_s6(dni, S.sdelki_100(), kr, S.BUM, S.OKNA, PK, gody=(2017, 2018))
    s5 = ST.stress_s5_gody(dni, kr, S.OKNA["R"], S.BUM, PK, gody=(2017, 2018))
    assert all(s5[k] == s6[k] for k in ("sh_2017", "sh_2018", "sh_god_min"))


def proverit_obshchee_s5(kr):
    ob = ST.stress_obshchee(_rez(), kr, S.BUM, S.OKNA, PK, s5=True)
    ozhid = ST.stress_s5_gody(S.tablica_dnej(), kr, S.OKNA["R"], S.BUM, PK)
    assert {f"sh_{g}" for g in ST.GODY} | {"sh_god_min"} <= set(ob)                   # годы 2015–2021: у S5 они больше не пусты
    assert ob["sh_2017"] == ozhid["sh_2017"] and math.isfinite(ob["sh_2017"])
    assert math.isnan(ob["sh_2015"]) and math.isnan(ob["sh_god_min"])               # в данных нет 2015 — не ноль, а NaN: условие не верно
    assert ST.dopusk_stress(ob, [["sh_god_min", ">", 0]])[0] == 0


def test_stress_obshchee_s5_schitaet_gody_a_bez_s5_net():
    kr = S.stavka("2014-11-01", "2018-04-30")
    proverit_obshchee_s5(kr)
    bez = ST.stress_obshchee(_rez(), kr, S.BUM, S.OKNA, PK)
    assert not any(k.startswith("sh_") for k in bez)


def test_mutaciya_sh_god_min_s5_vsegda_pust_lovitsya(monkeypatch):
    kr = S.stavka("2014-11-01", "2018-04-30")
    proverit_obshchee_s5(kr)
    monkeypatch.setattr(ST, "stress_s5_gody", lambda *a, **k: {"sh_god_min": float("nan")})   # мутант: столбец S5 всегда пуст
    with pytest.raises(AssertionError):
        proverit_obshchee_s5(kr)
    with pytest.raises((AssertionError, KeyError)):
        v = ST.stress_obshchee(_rez(), kr, S.BUM, S.OKNA, PK, s5=True)
        assert v["sh_2017"] == v["sh_2017"]


@pytest.mark.parametrize("x, dop", [(1e-9, 1), (0.0, 0), (-1e-9, 0), (float("nan"), 0)])
def test_granica_sh_god_min_strogo_bolshe_nulya(x, dop):
    assert ST.dopusk_stress({"sh_god_min": x}, [["sh_god_min", ">", 0]])[0] == dop
    assert ST.proverit_stress({"S5": [["sh_god_min", ">", 0]]}) == {"S5": [["sh_god_min", ">", 0]]}


def _stroka_s5(tmp_path, monkeypatch, stress, vyzovy):
    """Строка допуска S5 (как `test_c_c10_styki2.stroka_s5`); `stress_obshchee` — шпион: пишет `s5` вызова в `vyzovy`."""
    papka, kart = tmp_path / "cel", tmp_path / "kart"
    para, s = S.op5(), S.op5(filtr_obem=2.0)
    S.v_reestr(papka, para, 1, r1=1.2, r2=1.2)
    S.v_reestr(papka, s, 2, r1=1.3, r2=1.3)
    S.kartochka(kart, [(1, para, {}), (2, s, {"para_bez_polya": 1})])
    vse = ST.varianty_v_reestre(ST.PR.chitat_kartochku("T9", kart), RE.chitat(papka), S.SHA, V)
    r, rez = S.rez_nochi(god=2017)
    okna = {"R": (pd.Timestamp("2017-03-01"), pd.Timestamp("2017-03-06")), "R1": (pd.Timestamp("2017-03-01"), pd.Timestamp("2017-03-03")),
            "R2": (pd.Timestamp("2017-03-04"), pd.Timestamp("2017-03-06"))}

    def shpion(*a, **kw):
        vyzovy.append(kw.get("s5"))
        return {"sharpe_R": 1.0, "ss_bez_1pct": 0.8, "dolya_bez_1pct": 0.8, "ubrano_sdelok": 1, "sdelok_R": 150, "sh_god_min": 0.4}

    monkeypatch.setattr(ST, "stress_obshchee", shpion)
    return ST._stroka(vse[1], {e["nomer_v_kartochke"]: e for e in vse}, {**r, "stavka": None}, SimpleNamespace(poschitat=lambda *a, **k: rez), PK, okna, stress)


def test_bez_stress_u_s5_stolbcy_godov_pusty_a_pri_stress_zadany(tmp_path, monkeypatch):
    vyzovy = []
    z = _stroka_s5(tmp_path / "a", monkeypatch, None, vyzovy)                          # без `stress`: правило Д9, годов нет
    assert vyzovy == [] and all(z[k] == "" for k in ["SS", "sh_god_min"] + [f"sh_{g}" for g in ST.GODY])
    z = _stroka_s5(tmp_path / "b", monkeypatch, ST.proverit_stress({"S5": [["sh_god_min", ">", 0]]}), vyzovy)
    assert vyzovy == [True] and z["sh_god_min"] == 0.4 and z["SS"] == "" and z["dopushchen_d9"] == 1   # S5: s5=True, SS пуст


# ---------------------------------------------------------------- раздел «Умолчания, принятые без владельца»

TEKST = ("# заголовок файла пропускается\n"
         "У1. Окно отбора — календарные месяцы от первого числа периода; запрет по дню бара сигнала.\n"
         "\n"
         "У2. Короткая.\n")


def test_umolchaniya_perenos_po_slovam_s_otstupom_i_propusk_reshetki():
    t = OT.stroki_umolchanij(TEKST)
    assert t[0] == "Умолчания, принятые без владельца" and "# заголовок файла пропускается" not in t
    assert t[1:] == ["У1. Окно отбора — календарные месяцы от первого числа", "  периода; запрет по дню бара сигнала.", "У2. Короткая."]
    assert all(len(s) <= 60 for s in t)
    assert " ".join(x.strip() for x in t[1:3]) == TEKST.splitlines()[1]               # слова не потеряны и не склеены


def test_umolchaniya_pyat_desyatkov_slov_kazhdaya_stroka_ne_dlinnee_60():
    tekst = " ".join(["слово" * (1 + i % 9) for i in range(80)])                     # слова 5…45 знаков
    t = OT.stroki_umolchanij(tekst)
    assert max(len(s) for s in t) <= 60 and " ".join(s.strip() for s in t[1:]) == tekst
    assert all(s.startswith("  ") for s in t[2:])


def test_umolchaniya_faila_net_ili_pust_odna_stroka():
    for tekst in (None, "", "\n  \n# только заголовок\n"):
        assert OT.stroki_umolchanij(tekst) == ["Умолчания: файла umolchaniya.md нет"]


def test_umolchaniya_slovo_dlinnee_58_otkaz_a_58_prohodit():
    assert OT.stroki_umolchanij("а" * 58)[-1] == "а" * 58
    with pytest.raises(OT.OtkazOtcheta):
        OT.stroki_umolchanij("у " + "а" * 59)


def _tablica_s_umolchaniyami(tekst):
    reestr, vorota = TOD.pary()
    return lines(TO.tablica(tekushchij(reestr), vorota, umolchaniya=tekst))


def test_umolchaniya_v_konce_tablicy_i_kazhdaya_stroka_fajla_ne_dlinnee_60(tmp_path, capsys):
    t = _tablica_s_umolchaniyami(TEKST)
    assert t[-1] == "" and t[-2] == "У2. Короткая." and "Умолчания, принятые без владельца" in t
    assert t.index("Умолчания, принятые без владельца") > max(i for i, s in enumerate(t) if s.startswith("Открытие №:"))
    assert "Умолчания: файла umolchaniya.md нет" in _tablica_s_umolchaniyami(None)    # нет файла — строка, раздел не пропал молча
    TOD.TV.gotov(tmp_path)                                                             # команда: файл читается из каталога реестра
    (tmp_path / "umolchaniya.md").write_text(TEKST, encoding="utf-8")
    assert C.main(["--otchet"], papka=tmp_path, dannye=TOD.P.Dannye(), pokaz=TOD.P.Pokaz()) == 0
    zapis = (tmp_path / "otchet.md").read_text(encoding="utf-8").split("\n")
    assert "У2. Короткая." in zapis and max(len(s) for s in zapis) <= 60
    (tmp_path / "umolchaniya.md").unlink()
    assert C.main(["--otchet"], papka=tmp_path, dannye=TOD.P.Dannye(), pokaz=TOD.P.Pokaz()) == 0
    assert "Умолчания: файла umolchaniya.md нет" in (tmp_path / "otchet.md").read_text(encoding="utf-8")


def test_komanda_otchet_slovo_dlinnee_58_kod_2(tmp_path, capsys):
    TOD.TV.gotov(tmp_path)
    (tmp_path / "umolchaniya.md").write_text("у " + "а" * 59 + "\n", encoding="utf-8")
    assert C.main(["--otchet"], papka=tmp_path, dannye=TOD.P.Dannye(), pokaz=TOD.P.Pokaz()) == 2


def test_mutaciya_stroka_61_znak_lovitsya(monkeypatch):
    ok = OT.stroki_umolchanij("слово " * 20)
    assert max(len(s) for s in ok) <= 60
    monkeypatch.setattr(OT, "SHIRINA", 61)                                            # мутант: порог 61 вместо 60
    with pytest.raises(AssertionError):
        assert max(len(s) for s in OT.stroki_umolchanij("слово " * 20)) <= 60


def test_mutaciya_razdel_propushchen_pri_otsutstvii_faila_lovitsya(monkeypatch):
    assert OT.stroki_umolchanij(None)
    monkeypatch.setattr(OT, "NET_UMOLCHANIJ", "")                                      # мутант: строки «нет файла» нет (раздел пропал молча)
    with pytest.raises(AssertionError):
        assert "Умолчания: файла umolchaniya.md нет" in OT.stroki_umolchanij(None)


# ---------------------------------------------------------------- N: просмотры c12 — в N разработки, открытия — в N проверки

def _prosmotry_c12(papka):
    papka.mkdir(parents=True, exist_ok=True)
    for imya, n in (("prosmotry_c12_S5.csv", 4), ("prosmotry_c12_S6.csv", 6), ("prosmotry_c11_S5.csv", 2)):
        (papka / imya).write_text("a\n" + "1\n" * n, encoding="utf-8")
    return RE.chitat_prosmotry(papka)


def proverit_n_razrabotki(tmp_path):
    prosm = _prosmotry_c12(tmp_path)
    assert prosm["S5"] == 4 + 2 and prosm["S6"] == 6                                   # строки файла c12 растят N своей стратегии
    reestr, vorota = TOD.pary()
    d = TO.dannye_otchet()
    s5, s6 = RE.popytki(reestr, "S5") + d.PREZHNIE_POPYTKI["S5"], RE.popytki(reestr, "S6") + d.PREZHNIE_POPYTKI["S6"]
    assert OT.chislo_razr(reestr, "S5", d, prosm) == s5 + 6 and OT.chislo_razr(reestr, "S6", d, prosm) == s6 + 6
    assert OT.chislo_razr(reestr, "S5", d, prosm) - OT.chislo_razr(reestr, "S5", d, {"S5": 2, "S6": 0}) == 4   # ровно строки prosmotry_c12_S5.csv
    t = lines(TO.tablica(tekushchij(reestr), vorota, prosmotry=prosm))
    assert TO.kletki(t, "N разр.=попыток")[:2] == [str(s5 + 6), str(s6 + 6)]
    assert f"  S5: этап «Ц» {RE.popytki(reestr, 'S5')}; до этапа «Ц» {d.PREZHNIE_POPYTKI['S5']}; просмотры 6 = {s5 + 6}" in t


def test_n_razrabotki_rastet_na_chislo_strok_prosmotry_c12(tmp_path):
    proverit_n_razrabotki(tmp_path)


def test_mutaciya_n_bez_prosmotrov_c12_lovitsya(tmp_path, monkeypatch):
    proverit_n_razrabotki(tmp_path / "a")
    ischodnaya = RE.chitat_prosmotry

    def bez_c12(papka=RE.CEL):
        itog = ischodnaya(papka)
        for s in ("S5", "S6"):
            itog[s] -= len(RE.chitat_csv(Path(papka) / f"prosmotry_c12_{s}.csv"))
        return itog

    monkeypatch.setattr(RE, "chitat_prosmotry", bez_c12)                              # мутант: файлы c12 в N не входят
    with pytest.raises(AssertionError):
        proverit_n_razrabotki(tmp_path / "b")


def test_kazhdoe_otkrytie_v_n_proverki(tmp_path):
    reestr, vorota = TOD.dve_otkrytyh_s5()
    assert OT.chislo_prov(reestr, vorota, "S5") == 2 and OT.chislo_prov(reestr, vorota[:2], "S5") == 1
    assert OT.chislo_prov(reestr, vorota, "S6") == 1 and OT.chislo_prov(reestr, vorota[:1], "S6") == 0
    t = lines(TO.tablica(tekushchij(reestr), vorota, ustoj={"S5": 3, "S6": 0}))
    assert TO.kletki(t, "N откр.+соседи")[:2] == ["5", "1"]                            # открытия + просмотры устойчивости
