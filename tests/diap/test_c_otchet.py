"""Ц3, Т3.8: таблица владельца — каждая строка ≤ 60 знаков, десятичная запятая и проценты, «—» без открытий, число попыток = разные хэши + 62 / 74,
«k из m», DSR по контракту (раздел 4), правило `luchshij`; запись `cel/otchet.md`."""
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c as C  # noqa: E402
import c_otchet as OT  # noqa: E402
import c_pokazateli as REAL_POK  # noqa: E402
import c_progon as PR  # noqa: E402
import c_reestr as RE  # noqa: E402
import test_c_progon as P  # noqa: E402

PR_PRAVILO = PR.PRAVILO_LUCHSHEGO

L_R = ((P.OKNA["R"][1] - P.OKNA["R"][0]).days + 1) / 365.25
L_V = ((P.OKNA["V"][1] - P.OKNA["V"][0]).days + 1) / 365.25
CELI_OK = dict(sharpe_ew=None, dohodnost_pct=None, prosadka_pct=None, dolya_pribylnyh_dnej_pct=None)


def pok(sharpe, doh, pros, dolya, ekspoz=1.0, sdel=1.0, n=1800, vhodov=20):
    return {"sharpe_ew": sharpe, "sharpe_ew_252": sharpe, "dohodnost_pct": doh, "prosadka_pct": pros, "dolya_pribylnyh_dnej_pct": dolya,
            "ekspoziciya_pct": ekspoz, "sdelok_vhodov_v_god": sdel, "n_dnej": n, "vhodov": vhodov}


def reestr_stroka(nomer, s, h, p, skos=0.0, kurt=3.0, dopushchen="1"):
    r = {"nomer": str(nomer), "strategiya": s, "hash": h, "R_skos": str(skos), "R_kurtosis": str(kurt), "kartochka": "C7",
         "dopushchen": dopushchen}   # Ц5а: «разр.» без открытий берётся только из допущенных — по умолчанию строка допущена
    r.update({f"R_{k}": str(v) for k, v in p.items()})
    r["R_mera"] = str(REAL_POK.mera(s, p))
    return r


def vorota_stroka(nomer, nom_otk, s, h, pv, pv25=None, pv26=None, skos=0.0, kurt=3.0):
    v = {"nomer": str(nomer), "nomer_otkrytiya": str(nom_otk), "strategiya": s, "hash": h, "V_skos": str(skos), "V_kurtosis": str(kurt),
         "V_mera": str(REAL_POK.mera(s, pv))}
    for w, p in (("V", pv), ("V25", pv25 or pv), ("V26", pv26 or pok(0.1, 0.2, -0.3, 50.0, n=20))):
        v.update({f"{w}_{k}": str(x) for k, x in p.items()})
    return v


S5R, S6R = pok(0.64, 1.8, -1.9, 57.8), pok(2.06, 3.145, -4.7, 61.4)           # отставания: Шарп 50 %; доходность 15 %
S5V, S6V = pok(0.32, 1.8, -1.9, 57.8, n=1000), pok(1.03, 3.7, -4.7, 61.4, n=1000)  # Шарп: 75 % и 50 %


def dannye_otchet():
    return P.Dannye()


def tablica(reestr, vorota, **kw):
    return OT.tablica(reestr, vorota, dannye=dannye_otchet(), pokaz=P.Pokaz(), **kw)


def stroka_tablicy(metka, *yach):
    return metka.ljust(16) + "".join(y.rjust(11) for y in yach)


def kletki(t, metka):
    """Четыре ячейки (кр.8 S5, кр.8 S6, отб. S5, отб. S6) первой строки таблицы с этой меткой."""
    s = next(x for x in t if x.startswith(metka.ljust(16)))
    return [s[16 + 11 * i:16 + 11 * (i + 1)].strip() for i in range(4)]


@pytest.fixture
def dve_otkrytyh():
    reestr = [reestr_stroka(1, "S5", "a" * 16, pok(0.2, 1.0, -3.0, 50.0)), reestr_stroka(2, "S5", "b" * 16, S5R),
              reestr_stroka(3, "S6", "c" * 16, S6R), reestr_stroka(4, "S5", "b" * 16, S5R)]      # строка 4 — повтор хэша строки 2
    vorota = [vorota_stroka(2, 1, "S5", "b" * 16, S5V), vorota_stroka(3, 2, "S6", "c" * 16, S6V)]
    return reestr, vorota


# ---------- известный ответ ----------

ZAG_KOL = ("S5 кр.8", "S6 кр.8", "S5 отб.", "S6 отб.")


def bloki(t):
    """Раскладка ДОП3 раздел 6: (таблица А «проверка» = всё до «Разработка 2015–2021», таблица Б «разработка» — до пустой строки,
    таблица «Проверка 2022–2025», блок января–февраля 2026). Колонки: пара круга 8 (открытия 1–8) и пара отбора (открытия с № 9)."""
    i = t.index("Разработка 2015–2021")
    b = t[i:t.index("", i)]
    j = t.index("Проверка 2022–2025 (рядом)")
    k = t.index("Январь–февраль 2026 (срез ряда, 05.01–03.02)")
    return t[:i], b, t[j:t.index("", j)], t[k:t.index("", k)]


def test_tablica_izvestnyj_otvet(dve_otkrytyh):
    """Было: одна таблица «S5 разр., S5 пров., S6 разр., S6 пров.». Стало: А (V) и Б (R), в каждой колонки кр.8 / отбор; прежние числа — в Б (разр.)
    и А (пров.) под колонками «кр.8» (открытия № 1 и 2 — круг 8); отбора нет — тире."""
    t = tablica(*dve_otkrytyh).split("\n")
    a, b, _, _ = bloki(t)
    assert stroka_tablicy("показатель", *ZAG_KOL) in a and stroka_tablicy("показатель", *ZAG_KOL) in b
    assert stroka_tablicy("Шарп", "0,64", "2,06", "—", "—") in b and stroka_tablicy("Шарп", "0,32", "1,03", "—", "—") in a
    assert stroka_tablicy("Доходность, %", "1,80", "3,15", "—", "—") in b            # 3,145 → 3,15 (округление «от чётного» не нужно: 3.145 = 3.1449…)
    assert stroka_tablicy("Доходность, %", "1,80", "3,70", "—", "—") in a
    assert stroka_tablicy("Просадка, %", "-1,90", "-4,70", "—", "—") in a and stroka_tablicy("Просадка, %", "-1,90", "-4,70", "—", "—") in b
    assert stroka_tablicy("Отст. Шарп, %", "50,0", "0,0", "—", "—") in b and stroka_tablicy("Отст. Шарп, %", "75,0", "50,0", "—", "—") in a
    assert stroka_tablicy("Отст. дох., %", "0,0", "15,0", "—", "—") in b and stroka_tablicy("Отст. дох., %", "0,0", "0,0", "—", "—") in a
    assert stroka_tablicy("Мера, %", "50,0", "15,0", "—", "—") in b and stroka_tablicy("Мера, %", "75,0", "50,0", "—", "—") in a
    assert stroka_tablicy("№ варианта", "№2", "№3", "—", "—") in a and stroka_tablicy("№ варианта", "№2", "№3", "—", "—") in b   # открытые варианты
    assert "Мера пары, %: кр.8 75,0; отб. —" in a                                     # мера пары разработки в новой раскладке не печатается (см. ответ)
    assert "Планка: кр.8 0; отб. —" in a
    mp, planka = OT._tablica_okna(OT._pary(*dve_otkrytyh), "R", REAL_POK)[1]["kr8"]    # прежнее «разр. 50,0 / планка 1» — на уровне функции
    assert OT._m(mp) == "50,0" and planka == 1
    assert "  S5: этап «Ц» 2; до этапа «Ц» 62 = 64" in t and "  S6: этап «Ц» 1; до этапа «Ц» 74 = 75" in t   # было «Попыток S5: 2 + 62 прежних = 64»
    assert "Открытий: S5 1, S6 1" in t
    assert "Знак разр.=пров. S5: 1 из 1" in t and "Знак разр.=пров. S6: 1 из 1" in t


def test_dsr_po_kontraktu(dve_otkrytyh):
    reestr, vorota = dve_otkrytyh
    sd = [r["sharpe"] / math.sqrt(1800 / L_R) for r in ({"sharpe": 0.2}, {"sharpe": 0.64})]
    ozh_razr = REAL_POK.dsr(0.64 / math.sqrt(1800 / L_R), 1800, 0.0, 3.0, 2 + 62, statistics.variance(sd))
    ozh_prov = REAL_POK.dsr(0.32 / math.sqrt(1000 / L_V), 1000, 0.0, 3.0, 1, 0.0)           # одно открытие: SR0 = 0
    assert 0.0 < ozh_razr < 1.0 and 0.0 < ozh_prov < 1.0
    t = tablica(reestr, vorota).split("\n")
    assert kletki(t, "DSR разр.")[:2] == [OT._s(ozh_razr), "—"]                                # у S6 одна строка Ц: дисперсия не определена (было «DSR разр.: S5 …; S6 —»)
    s6 = REAL_POK.dsr(1.03 / math.sqrt(1000 / L_V), 1000, 0.0, 3.0, 1, 0.0)
    assert kletki(t, "DSR пров. N откр")[:2] == [OT._s(ozh_prov), OT._s(s6)]                    # было «DSR пров.: S5 …; S6 …»


def test_chislo_popytok_rastet_s_hashami_a_ne_strokami(dve_otkrytyh):
    reestr, vorota = dve_otkrytyh
    t1 = tablica(reestr + [reestr_stroka(5, "S5", "b" * 16, S5R)], vorota)
    assert "  S5: этап «Ц» 2; до этапа «Ц» 62 = 64" in t1                                     # было «Попыток S5: 2 + 62 прежних = 64»
    t2 = tablica(reestr + [reestr_stroka(5, "S5", "d" * 16, S5R)], vorota)
    assert "  S5: этап «Ц» 3; до этапа «Ц» 62 = 65" in t2


def test_bez_otkrytij_pochertki_i_luchshij_po_razrabotke():
    reestr = [reestr_stroka(1, "S5", "a" * 16, pok(0.2, 1.0, -3.0, 50.0)), reestr_stroka(2, "S5", "b" * 16, S5R), reestr_stroka(3, "S6", "c" * 16, S6R)]
    t = tablica(reestr, []).split("\n")
    a, b, _, jf = bloki(t)       # «разр.» без открытий — Б под кр.8; «пров.» — тире во всех колонках А
    assert stroka_tablicy("Шарп", "0,64", "2,06", "—", "—") in b                    # S5: лучший по мере — № 2 (мера 50 %)
    assert stroka_tablicy("Мера, %", "50,0", "15,0", "—", "—") in b
    assert stroka_tablicy("№ варианта", "№2", "№3", "—", "—") in b
    assert stroka_tablicy("Шарп", "—", "—", "—", "—") in a and stroka_tablicy("№ варианта", "—", "—", "—", "—") in a
    assert "Открытий: S5 0, S6 0" in t and "Знак разр.=пров. S5: —" in t and kletki(t, "DSR пров. N откр") == ["—"] * 4   # было «DSR пров.: S5 —; S6 —»
    assert "Мера пары, %: кр.8 —; отб. —" in t and "Планка: кр.8 —; отб. —" in t   # «пров.» — тире, как было
    assert stroka_tablicy("Шарп", "—", "—", "—", "—") in jf and stroka_tablicy("Дней", "—", "—", "—", "—") in jf   # было «S5: —», «S6: —»


def test_pustoj_reestr_ne_padaet():
    t = tablica([], [])
    assert "  S5: этап «Ц» 0; до этапа «Ц» 62 = 62" in t and "  S6: этап «Ц» 0; до этапа «Ц» 74 = 74" in t   # было «Попыток S5: 0 + 62 прежних = 62»
    assert all(len(s) <= 60 for s in t.split("\n"))


def test_luchshij_pravilo_konstanta_pole_karty_ignoriruetsya(tmp_path):
    """Ц5а (Д-018, п. 4; ревизор Ч4): правило лучшей пары — константа; карточка с `luchshij: max` выбор не меняет, а `c.py --otchet`
    предупреждает об игнорировании поля. (Раньше тест «правило карточки меняет выбор» — заменён по решению Д-018.)"""
    a, b = pok(0.9, 1.8, -1.9, 57.8), pok(0.64, 1.8, -1.9, 57.8)
    reestr = [reestr_stroka(1, "S5", "a" * 16, a), reestr_stroka(2, "S5", "b" * 16, b)]
    vorota = [vorota_stroka(1, 1, "S5", "a" * 16, S5V), vorota_stroka(2, 2, "S5", "b" * 16, S5V)]
    a, b, _, _ = bloki(tablica(reestr, vorota).split("\n"))
    assert stroka_tablicy("№ варианта", "№1", "—", "—", "—") in a and stroka_tablicy("№ варианта", "№1", "—", "—", "—") in b   # меньшая мера — у № 1 (Шарп 0,9)
    assert OT.vybor(reestr, vorota, "S5")[0]["nomer"] == "1" and PR_PRAVILO == {"po": "R_mera", "napravlenie": "min"}
    kd = tmp_path / "kart"
    kd.mkdir()
    kd.joinpath("C7_varianty.json").write_text(json.dumps(P.kartochka(luchshij={"po": "R_mera", "napravlenie": "max"})), encoding="utf-8")
    soob = []
    assert C.predupredit_luchshij(reestr, kd, soob.append) == ["C7"] and "C7" in soob[0] and "игнорируется" in soob[0]
    kd.joinpath("C7_varianty.json").write_text(json.dumps(P.kartochka()), encoding="utf-8")
    assert C.predupredit_luchshij(reestr, kd, soob.append) == []


def test_razr_bez_otkrytij_tolko_dopushchennye_i_poslednij_peresschet():
    """Ц5а: без открытий «разр.» — лучший ДОПУЩЕННЫЙ (недопущенный с меньшей мерой не берётся); строка-повтор после смены кода — свежая."""
    horosh_ne_dopushchen = reestr_stroka(1, "S5", "a" * 16, pok(0.9, 1.8, -1.9, 57.8), dopushchen="0")     # мера 29,7 % — лучшая, но не допущена
    dopushchen = reestr_stroka(2, "S5", "b" * 16, S5R)                                                      # мера 50 %
    t = tablica([horosh_ne_dopushchen, dopushchen], []).split("\n")
    assert stroka_tablicy("№ варианта", "№2", "—", "—", "—") in t and stroka_tablicy("Шарп", "0,64", "—", "—", "—") in t
    assert stroka_tablicy("№ варианта", "—", "—", "—", "—") in tablica([horosh_ne_dopushchen], []).split("\n")   # допущенных нет — тире
    novaya = reestr_stroka(3, "S5", "b" * 16, pok(0.80, 1.8, -1.9, 57.8))                                   # тот же хэш, пересчёт новым кодом
    t2 = tablica([horosh_ne_dopushchen, dopushchen, novaya], []).split("\n")
    assert stroka_tablicy("Шарп", "0,80", "—", "—", "—") in t2 and stroka_tablicy("№ варианта", "№3", "—", "—", "—") in t2


def test_novye_stroki_zadnim_chislom_i_prosmotry():
    """Ц5а (Д-018, п. 4, 7): лучшая по проверке (мера V) — задним числом, № и мера; просмотры вне реестра и попыток всего; ширина ≤ 60."""
    reestr = [reestr_stroka(1, "S5", "a" * 16, S5R), reestr_stroka(2, "S5", "b" * 16, pok(0.7, 1.8, -1.9, 57.8)), reestr_stroka(3, "S6", "c" * 16, S6R)]
    vorota = [vorota_stroka(1, 1, "S5", "a" * 16, S5V), vorota_stroka(2, 2, "S5", "b" * 16, pok(0.9, 1.8, -1.9, 57.8, n=1000))]
    t = tablica(reestr, vorota, prosmotry={"S5": 145, "S6": 261, "prochie": 0}).split("\n")
    assert "Лучшая по проверке (выбрана задним числом):" in t and "  S5 №2 мера V 29,7; S6 —" in t   # мера V № 2: (1,28 − 0,9)/1,28; № 1: 75 %
    assert "Просмотров вне реестра: S5 145, S6 261 (всего 406)" in t
    assert "  S5: этап «Ц» 2; до этапа «Ц» 62; просмотры 145 = 209" in t and "  S6: этап «Ц» 1; до этапа «Ц» 74; просмотры 261 = 336" in t   # 2 + 62 + 145; 1 + 74 + 261
    assert "Просмотров вне реестра: —" in tablica(reestr, vorota).split("\n")
    assert max(len(s) for s in t) <= 60
    assert OT.luchshij_po_proverke(vorota, "S6") is None


def test_znak_sovpal_i_nesovpal():
    reestr = [reestr_stroka(1, "S5", "a" * 16, pok(0.5, 1.0, -3.0, 50.0)), reestr_stroka(2, "S5", "b" * 16, pok(0.4, 1.0, -3.0, 50.0)),
              reestr_stroka(3, "S5", "c" * 16, pok(0.3, 1.0, -3.0, 50.0))]
    vorota = [vorota_stroka(1, 1, "S5", "a" * 16, pok(0.2, 1, -3, 50.0, n=1000)), vorota_stroka(2, 2, "S5", "b" * 16, pok(-0.2, 1, -3, 50.0, n=1000)),
              vorota_stroka(3, 3, "S5", "c" * 16, pok(0.0, 1, -3, 50.0, n=1000))]              # плюс-плюс, плюс-минус, плюс-ноль
    assert "Знак разр.=пров. S5: 1 из 3" in tablica(reestr, vorota)
    assert "Открытий: S5 3, S6 0" in tablica(reestr, vorota)


def dni_yanvar(kalendarnyh):
    """Три бумаги, календарные дни 01.12.2025 … 03.02.2026 без `kalendarnyh` последних дат."""
    den = pd.date_range("2025-12-01", "2026-02-03")
    den = den.delete(list(range(len(den) - 1, len(den) - 1 - kalendarnyh, -1)) if kalendarnyh else [])
    d = pd.DataFrame([(t, x) for t in ("A", "B", "C") for x in den], columns=["ticker", "den"])
    d["net"] = np.tile(np.linspace(-0.01, 0.012, len(den)), 3)
    d["eksp"], d["vhody"], d["oborot"], d["komissiya"] = 0.5, 0, 0.0, 0.0
    return d


def test_yanvar_malo_dnej():
    """Было: строка «S5: Шарп …; мало дней» при n = 20 и без пометки при n = 30 (границы 29/30 те же). Стало: пометка «мало дней (< 30): S5 кр.8»
    под таблицей Января–февраля 2026; срез строится из дней открытия (`chitat_dni`), а не из столбцов `V26_*`."""
    reestr = [reestr_stroka(1, "S5", "a" * 16, S5R)]
    vorota = [vorota_stroka(1, 1, "S5", "a" * 16, S5V)]
    kr = pd.Series(0.16, index=pd.date_range("2021-11-01", "2026-03-01"))
    for lishnih, malo in ((14, True), (5, True), (4, False)):    # окно V26 тестового `OKNA`: 01.01–03.02 = 34 календарных даты → 20, 29 и 30 дней
        d = dni_yanvar(lishnih)
        t = tablica(reestr, vorota, chitat_dni=lambda n: (d, kr)).split("\n")
        _, _, _, jf = bloki(t)
        assert stroka_tablicy("Дней", str(34 - lishnih), "—", "—", "—") in jf
        assert ("  мало дней (< 30): S5 кр.8" in t) == malo


def test_vtoraya_tablica_v25():
    reestr = [reestr_stroka(1, "S5", "a" * 16, S5R)]
    vor = vorota_stroka(1, 1, "S5", "a" * 16, S5V, pv25=pok(0.5, 1.0, -2.0, 55.0, n=900))
    t = tablica(reestr, [vor]).split("\n")
    a, b, v25, _ = bloki(t)       # было: «разр.» 0,64 рядом с V25 0,50 и V 0,32; стало: Б (R) / А (V) / отдельная таблица V25, колонка кр.8
    assert stroka_tablicy("Шарп", "0,50", "—", "—", "—") in v25 and stroka_tablicy("Шарп", "0,32", "—", "—", "—") in a
    assert stroka_tablicy("Шарп", "0,64", "—", "—", "—") in b and stroka_tablicy("Шарп", "0,50", "—", "—", "—") not in a


# ---------- ширина, формат ----------

def test_shirina_kazhdoj_stroki_ne_bolshe_60(dve_otkrytyh):
    krajnie = pok(-12.3456, -123.456, -99.99, 100.0, ekspoz=100.0, sdel=1234.5678)
    reestr = [reestr_stroka(1, "S5", "a" * 16, krajnie), reestr_stroka(2, "S6", "b" * 16, krajnie)]
    for r, v in ((*dve_otkrytyh,), (reestr, [vorota_stroka(1, 1, "S5", "a" * 16, krajnie), vorota_stroka(2, 2, "S6", "b" * 16, krajnie)]),
                 (reestr, []), ([], [])):
        stroki = tablica(r, v).split("\n")
        assert max(len(s) for s in stroki) <= 60
        assert any(len(s) == 60 for s in stroki) or r == [] or not v


def test_shirina_61_znak_otkaz():
    assert OT._strok("x" * 60) == "x" * 60
    with pytest.raises(ValueError, match="61"):
        OT._strok("x" * 61)
    with pytest.raises(ValueError):                                   # слишком длинное число ломает ширину столбца, а не молча сдвигает таблицу
        OT._tablica_strok("Шарп", ["12345678901234", "1", "1", "1"])


def test_shirina_stolbcov_16_i_11():
    assert (OT.SHIRINA, OT.W0, OT.WC) == (60, 16, 11) and OT.W0 + 4 * OT.WC <= OT.SHIRINA
    t = tablica(*[[reestr_stroka(1, "S5", "a" * 16, S5R)], []]).split("\n")
    zag = next(s for s in t if s.startswith("показатель"))                 # было t[1]: теперь выше — шапка-легенда
    assert len(zag) == 60 and t.index(zag) == 8 + 4 + 2                    # было 8 + 2; стало (Ц15а п. 4): 8 строк легенды, 4 строки добавки, пустая, заголовок


def test_zapyataya_i_otsutstvie_tochki_v_chislah(dve_otkrytyh):
    t = tablica(*dve_otkrytyh)
    cifry = [s[16:] for s in t.split("\n") if len(s) == 60 and not s.startswith("показатель")]   # ячейки строк таблицы (после метки в 16 знаков)
    assert len(cifry) >= 12 and all("." not in s for s in cifry)
    assert OT._s(-0.001) == "0,00" and OT._s(1.005, 1) == "1,0" and OT._s(float("nan")) == "—" and OT._s(None) == "—"


# ---------- c.py --otchet ----------

def test_komanda_otchet_pishet_fajl_do_60(tmp_path, dve_otkrytyh, capsys):
    P.zapolnit(tmp_path)                                              # настоящая структура реестра и печати на подменах
    kod = C.main(["--otchet"], papka=tmp_path, dannye=P.Dannye(), pokaz=P.Pokaz())
    out = capsys.readouterr().out
    f = (tmp_path / "otchet.md").read_text(encoding="utf-8")
    assert kod == 0 and "Шарп" in out and "  S5: этап «Ц» 2; до этапа «Ц» 62; просмотры 0 = 64" in out
    assert max(len(s) for s in f.split("\n")) <= 60 and f.startswith("# Таблица владельца") and "```" in f
