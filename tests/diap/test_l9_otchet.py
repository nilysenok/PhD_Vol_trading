"""L9: отчёт владельцу OTCHET_A.md — формат чисел, соответствие таблицам 1–3, состав, отказы, мутации.

Известные ответы — руками из таблиц l6_svod.csv (комментарии у данных). Тесты в сеть не ходят, данные после 03.02.2026 не читают.
Таблицы 4–9, «Главное», параметры — в test_l9_znacheniya.py и test_l9_glavnoe.py.
"""
import re
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import l9_format as F  # noqa: E402
import l9_otchet as O  # noqa: E402
from test_l9_pomoshch import chislo, chitat, kopiya, kvant, pravit, razdel  # noqa: E402


@pytest.fixture(scope="module")
def tekst():
    return O.sobrat()


def nesovpadeniya_tablicy1(tekst, svod, period, nachalo):
    """Каждое число таблицы 1/2 против l6_svod.csv: воспроизведено, отклонение, допуск и «в пределах» — по строке, напечатано — как есть."""
    rows = razdel(tekst, nachalo)
    sv = [r for r in svod if r["period"] == period]
    bad = []
    if len(rows) != len(sv):
        return [f"строк {len(rows)} вместо {len(sv)}"]
    for r, s in zip(rows, sv):
        nd = 3 if s["pokazatel"] in ("sharpe_skhema_pechati", "korrelyaciya") else 2
        if chislo(r[2]) != kvant(s["vosproizvedeno"], nd):
            bad.append(("воспроизведено", r[0]))
        if chislo(r[3]) != kvant(s["otklonenie_pct"], 2):
            bad.append(("отклонение", r[0]))
        if chislo(r[1]) != Decimal(s["napechatano"]):
            bad.append(("напечатано", r[0]))
        lo, hi = re.findall(r"−?\d+,\d+|−?\d+", r[4].replace("%", ""))
        if (chislo(lo), chislo(hi)) != (Decimal(s["dopusk_min"]), Decimal(s["dopusk_max"])):
            bad.append(("допуск", r[0]))
        if r[5] != s["v_predelah_5pct"]:
            bad.append(("в пределах", r[0]))
        if s["pokazatel"] == "sharpe_skhema_pechati":  # три новых столбца: ряд диссертации (только у Шарпа; у остальных «—»)
            if (chislo(r[6]) != kvant(s["vosproizvedeno_ryad_dissertacii"], 3) or chislo(r[7]) != kvant(s["otklonenie_ryad_dissertacii_pct"], 2)
                    or r[8] != s["v_predelah_5pct_ryad_dissertacii"]):
                bad.append(("ряд диссертации", r[0]))
        elif r[6:9] != ["—", "—", "—"]:
            bad.append(("ряд диссертации не у Шарпа", r[0]))
    return bad


# ---------- формат ----------
def test_format_chisel_zapyataya_minus_procenty():
    assert F.fmt("-1.8653", 2, True) == "−1,87 %"  # знак «−» (U+2212), запятая, % через пробел
    assert F.fmt("1.2794", 3) == "1,279"
    assert F.fmt("5.909", 2, True, True) == "+5,91 %"
    assert F.fmt("-0.049", 2, True, True) == "−0,05 %"


def test_format_okruglenie_polovina_vverh_i_nul_bez_minusa():
    assert F.fmt("1.005", 2) == "1,01"  # двоичное округление дало бы 1,00
    assert F.fmt("-0.004", 2) == "0,00"  # не «−0,00»
    assert F.fmt("0.0", 2, True, True) == "0,00 %"


def test_format_odno_okruglenie_iz_shesti_znakov():
    """L10: 2,219457 → 2,219 (двойное округление через 2,2195 дало бы 2,220); −0,311457 → −0,311."""
    assert F.fmt("2.219457", 3) == "2,219"
    assert F.fmt("-0.311457", 3) == "−0,311"
    assert F.fmt("0.563464", 3) == "0,563"


def test_format_pustoe_i_napechatannoe_kak_est():
    assert F.fmt("", 2) == F.NET
    assert F.fmt_kak_est("-1.9", True) == "−1,9 %"  # знаки напечатанного не добавляются
    assert F.fmt_kak_est("0.7") == "0,7"
    assert F.fmt_stavka("21.0") == "21 %" and F.fmt_stavka("8.5") == "8,5 %"
    assert F.znakov_v_pechati("0.7") == 1 and F.znakov_v_pechati("1.28") == 2


def test_ochistit_daty_i_desyatichnye():
    s = F.ochistit("0.741 → 0.7: хвост 05.01–03.02.2026 (27 дней), П2 длиннее, с 22.12.2025, изменение -0.0211 п. п.")
    assert s == ("0,741 → 0,7: хвост 5 января – 3 февраля 2026 (27 дней), период 2 длиннее, с 22 декабря 2025, "
                 "изменение −0,0211 п. п.")
    assert not re.search(r"\d\.\d", s)


def test_sha256_odno_opredelenie():
    """Своего определения хэша в l9_format нет: это функция l3_proverka."""
    import l3_proverka
    assert F.sha256 is l3_proverka.sha256


def test_net_chisel_s_tochkoj_vne_gde_lezhit(tekst):
    do11 = tekst.split("## 11. Где лежит")[0]
    assert not re.findall(r"[0-9]\.[0-9]", do11)
    assert not re.findall(r"\|\s*-\d", do11)  # ASCII-минус в начале ячейки
    bez_kodov = re.sub(r"`[^`]*`", "", do11)
    assert not re.findall(r"[a-z]+_[a-z]+", bez_kodov)  # имён столбцов и кодов значений вне обратных кавычек нет


def test_net_nan_i_net_dannyh_v_otchete(tekst):
    assert not re.search(r"nan|нет данных", tekst, re.IGNORECASE)


def test_pustaya_yachejka_tablicy_vidna_v_otchete_a_ne_zameneyna(tmp_path):
    """Пропуск в таблице не подменяется нулём: в отчёте стоит «нет данных»."""
    d = kopiya(tmp_path)
    pravit(d / "l6_po_tikeram.csv", lambda rows: rows[1].update(dohodnost_god_pct=""))
    assert F.NET in O.sobrat(d)


# ---------- соответствие таблицам ----------
def test_tablica1_i_2_raven_l6_svod(tekst):
    svod = chitat("l6_svod")
    assert nesovpadeniya_tablicy1(tekst, svod, "P1", "### Таблица 1.") == []
    assert nesovpadeniya_tablicy1(tekst, svod, "P2", "### Таблица 2.") == []


def test_tablica1_oshibka_znaka_lovitsya(tmp_path, tekst):
    """Мутация: перепутанный знак у воспроизведённого значения в таблице — проверка соответствия обязана это найти."""
    d = kopiya(tmp_path)
    pravit(d / "l6_svod.csv", lambda rows: rows[4].update(vosproizvedeno="1.8653"))  # S5, просадка (была −1,8653)
    tekst2 = O.sobrat(d)
    bad = nesovpadeniya_tablicy1(tekst2, chitat("l6_svod"), "P1", "### Таблица 1.")
    assert bad == [("воспроизведено", "S5: Просадка")]


def test_tablica1_vne_5_procentov_s_prichinoj(tekst):
    # известный ответ: S5 «сделок в год» период 1: 0,7414 против 0,7, +5,909 %, допуск 0,665–0,735, нет
    r = [c for c in razdel(tekst, "### Таблица 1.") if c[0] == "S5: Сделок в год"][0]
    assert r == ["S5: Сделок в год", "0,7", "0,74", "+5,91 %", "от 0,665 до 0,735", "нет", "—", "—", "—"]  # было 6 ячеек; +3 столбца ряда диссертации
    assert "12 из 13" in tekst
    assert "расчётное 0,741 при округлении до одного знака даёт напечатанное 0,7" in tekst  # L12b: текст причин человеческий


def test_tablica2_prichiny_iz_tablicy_a_ne_shablon_stavki(tekst):
    """Под таблицей 2 — причины из столбца prichina (вклад AFLT +5,88 п. п.), шаблона «другая ставка» нет; машинной записи нет."""
    assert "у AFLT в позиции 1 день вместо 0" in tekst and "+5,88 п. п. к среднему" in tekst
    assert "другая ставка" not in tekst
    assert "значение 5,5660" not in tekst and "→ 5,4278" not in tekst and "l6_svod.csv" not in tekst.split("## 3.")[0]


def test_tablica3_17_strok_na_strategiyu_snachala_s5(tekst):
    """L12b: после 17 строк каждой стратегии — строка «Среднее по 17 бумагам»."""
    for nach in ("### Таблица 3.", "### Таблица 3б."):
        rows = razdel(tekst, nach)
        assert [r[0] for r in rows] == ["S5"] * 18 + ["S6"] * 18
        assert len({r[1] for r in rows[:17]}) == 17
        assert rows[17][1] == rows[35][1] == "Среднее по 17 бумагам"


def test_tablica3_bumaga_bez_pozicij_pomechena(tekst):
    """L12b: у бумаги без позиций Шарп — «—», пометка «нет позиций» — в столбце «Примечание» (было индекс 9, стало 10: добавлен столбец ряда диссертации)."""
    rows = razdel(tekst, "### Таблица 3.")
    bez = {r[1] for r in rows if r[0] == "S5" and r[10] == "нет позиций"}
    assert bez == {"AFLT", "HYDR", "MTSS"}  # l6_po_tikeram, период 1, S5
    assert all(r[2] == r[3] == r[4] == "—" for r in rows if r[10] == "нет позиций")


def test_tablica3_i_3b_znacheniya_iz_l6_po_tikeram(tekst):
    for period, nach in (("P1", "### Таблица 3."), ("P2", "### Таблица 3б.")):
        rows = {(r[0], r[1]): r for r in razdel(tekst, nach)}
        for t in chitat("l6_po_tikeram"):
            if t["period"] != period:
                continue
            r = rows[(t["strategiya"], t["bumaga"])]
            if t["sharpe_torgovyj"]:
                assert chislo(r[2]) == kvant(t["sharpe_torgovyj"], 3)
                assert chislo(r[3]) == kvant(t["sharpe_stavka"], 3)
                assert chislo(r[4]) == kvant(t["sharpe_stavka_ryad_dissertacii"], 3)  # новый столбец; дальше индексы сдвинуты на 1 (было 4…8)
            assert chislo(r[5]) == kvant(t["dohodnost_god_pct"], 2)
            assert chislo(r[6]) == kvant(t["ekspoziciya_pct"], 2)
            assert chislo(r[7]) == kvant(t["prosadka_pct"], 2)
            assert int(r[8]) == int(t["sdelok_vhodov"])
            assert chislo(r[9]) == kvant(t["sdelok_v_god"], 2)


# ---------- отказы и сверка ----------
def test_otkaz_pri_otsutstvii_vhodnoj_tablicy(tmp_path):
    d = kopiya(tmp_path)
    (d / "l7_svod.csv").unlink()
    with pytest.raises(F.Otkaz, match="l7_svod"):
        O.sobrat(d)
    assert O.main(["--tablicy", str(d), "--fajl", str(tmp_path / "o.md")]) == 2
    assert not (tmp_path / "o.md").exists()


def test_otkaz_pri_nepolnoj_tablice_po_bumagam(tmp_path):
    d = kopiya(tmp_path)
    pravit(d / "l6_po_tikeram.csv", lambda rows: rows.remove(rows[3]))  # S5, период 1: 16 строк
    with pytest.raises(F.Otkaz):
        O.sobrat(d)


def test_check_ok_i_raskhozhdenie(tmp_path, tekst, capsys):
    f = tmp_path / "otchet.md"
    assert O.main(["--fajl", str(f)]) == 0
    assert f.read_text(encoding="utf-8") == tekst
    assert O.main(["--check", "--fajl", str(f)]) == 0
    assert capsys.readouterr().out.strip().endswith("OK")
    f.write_text(tekst.replace("1,279", "1,278", 1), encoding="utf-8")  # одно число испорчено
    assert O.main(["--check", "--fajl", str(f)]) == 1
    assert O.main(["--check", "--fajl", str(tmp_path / "net.md")]) == 1


def test_check_lovit_izmenenie_tablicy(tmp_path):
    f = tmp_path / "otchet.md"
    O.main(["--fajl", str(f)])
    d = kopiya(tmp_path)
    pravit(d / "l7_svod.csv", lambda rows: rows[0].update(sharpe_ew="9.9999"))
    assert O.main(["--check", "--fajl", str(f), "--tablicy", str(d)]) == 1
