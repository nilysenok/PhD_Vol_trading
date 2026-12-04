"""L13: отчёт — ставка по таблицам (ряд владельца, все отрезки расхождения, Шарп при ставке по датам вступления), легенда и подписи,
строка «Соблюдение правил», отсутствие ссылок «файл.py:строки» и «~1e-10» вне приложения и раздела «Где лежит»."""
import re
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import l9_format as F  # noqa: E402
import l9_otchet as O  # noqa: E402
from test_l9_pomoshch import chislo, chitat, kopiya, pravit, razdel  # noqa: E402

ZAPRET = re.compile(r"нет источника|\.py:[0-9]|1e-10")


@pytest.fixture(scope="module")
def tekst():
    return O.sobrat()


def test_l13_net_zapreshchennyh_zapisej_vne_prilozheniya_i_gde_lezhit(tekst):
    osnovnoj = tekst.split("## 10. Приложение")[0]
    assert not ZAPRET.search(osnovnoj), ZAPRET.search(osnovnoj)
    assert "~1e-10" not in tekst and "на исчезающе малых весах" in tekst
    ssylki = tekst.split("### Строки исходного кода")[1].split("## 11.")[0]
    assert ZAPRET.search(ssylki) and "\n" not in ssylki.strip()  # ссылки есть, и они одним абзацем
    gde = tekst.split("## 11. Где лежит")[1]
    assert not re.search(r"нет источника|1e-10", gde)


def test_l13_stavka_vse_otrezki_iz_tablicy_i_zamena_tablicy_menyaet_otchet(tekst, tmp_path):
    rs = chitat("l6_stavka_rashozhdeniya")
    sec = tekst.split("## 9. Ставка")[1].split("## 10.")[0]
    tab = sec.split("### Таблица 9а.")[1].split("### Таблица 9б.")[0]
    assert len([s for s in tab.splitlines() if s.startswith("| ") and "Ставка ряда диссертации" not in s]) == len(rs) >= 1  # было: «ряда печати»
    assert any(r["data_nachala"] == "2022-02-14" for r in rs) and "14 февраля 2022 | 25 февраля 2022" in tab  # февраль 2022 — в расхождениях
    d = kopiya(tmp_path)
    pravit(d / "l6_stavka_rashozhdeniya.csv", lambda rows: rows[0].update(chislo_dat="777"))
    assert O.sobrat(d).count("777") >= 2  # и в главном, и в таблице 9а


def test_l14_tablica_8a_shagi_osnovnogo_ryada_s_istochnikom_i_fevral_2022(tekst):
    osn, shagi = chitat("l6_stavka_osnovnaya"), razdel(tekst, "### Таблица 8а.")
    assert len(shagi) == len(osn) and all(chislo(r[1]) == Decimal(s["stavka_pct"]) for r, s in zip(shagi, osn))
    fev = next(r for r in shagi if r[0] == "14 февраля 2022")  # 9,5 % с 14.02.2022 — из первоисточника; в файле владельца шага нет
    assert fev[1] == "9,5 %" and "первоисточник cbr.ru, решение 11 февраля 2022: https://www.cbr.ru/press/pr/?file=11022022_133000key.htm" in fev[2]
    assert next(r for r in shagi if r[0] == "28 февраля 2022")[1] == "20 %"


def test_l13_pustaya_tablica_rashozhdenij_ne_otkaz_a_ryad_raven_klyuchevoj(tmp_path):
    d = kopiya(tmp_path)
    pravit(d / "l6_stavka_rashozhdeniya.csv", lambda rows: rows.clear())
    t = O.sobrat(d)
    # было: «Ряд печати равен ключевой ставке по датам вступления в силу на всех датах расчёта.» / «Ряд печати не равен ключевой …»
    assert "Ряд диссертации равен основному на всех датах расчёта." in t
    assert "Ряд диссертации не равен основному в " not in t
    (d / "l6_stavka_rashozhdeniya.csv").unlink()
    with pytest.raises(F.Otkaz, match="нет входной таблицы"):  # а нет файла — отказ, не «равно»
        O.sobrat(d)


def test_l13_sobludenie_pravil_data_iz_tablicy_i_otkaz(tekst, tmp_path):
    gde = tekst.split("## 11. Где лежит")[1]
    p2 = F.stroka(chitat("l7_svod"), variant="V0", strategiya="S5", period="P2")
    konec = F.data_slovami(p2["diapazon"].split("..")[1])
    assert konec == "3 февраля 2026"
    assert (f"Соблюдение правил: последняя дата данных в расчёте — {konec}; вход с датой позже неё даёт отказ (код 2)" in gde
            and "подходы B, C, D в этом отчёте не пересчитывались" in gde)
    d = kopiya(tmp_path)  # дата берётся из таблицы, а не вписана
    pravit(d / "l7_svod.csv", lambda rows: [r.update(diapazon="2022-01-03..2026-01-30") for r in rows if r["period"] == "P2"])
    assert "последняя дата данных в расчёте — 30 января 2026" in O.sobrat(d)


def test_l13_podpisi_tablic_5_i_6_i_legenda_ob_obeme(tekst):
    t5 = tekst.split("## 6. Таблицы 5а–5г")[1].split("### Таблица 5а.")[0]
    assert "вход в первую дату ряда бумаги не считается, как в генераторе печати" in t5 and ".py" not in t5
    t6 = tekst.split("### Таблица 6.")[1].split("### Таблица 6б.")[0]
    assert ("У бумаг без позиций Шарп меняется только из-за пересчёта весов на оставшиеся бумаги (при равных весах — делитель 16 вместо 17; "
            "в схеме печати множитель свой в каждом году); результат самих сделок не меняется." in t6)
    assert "результат самих сделок" not in tekst.split("### Таблица 6б.")[1].split("## 8.")[0]  # про схему печати — только у S5
    leg = tekst.split("### Как читать строку")[1].split("### Таблица 3.")[0]
    assert "Входной фильтр по объёму" in leg and "меньше 0,5 от средней за 20 дней" in leg
