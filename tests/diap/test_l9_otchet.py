"""L9a: отчёт владельцу OTCHET_A.md — формат чисел, соответствие таблицам, состав, отказы, мутации.

Известные ответы — руками из таблиц l6_svod.csv (комментарии у данных). Тесты в сеть не ходят, данные после 03.02.2026 не читают.
"""
import csv
import re
import shutil
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import l9_format as F  # noqa: E402
import l9_otchet as O  # noqa: E402

TABLICY = F.TABL


@pytest.fixture(scope="module")
def tekst():
    return O.sobrat()


def kopiya(tmp_path):
    d = tmp_path / "tables"
    d.mkdir()
    for imya in F.VHODY:
        shutil.copy(TABLICY / f"{imya}.csv", d / f"{imya}.csv")
    return d


def pravit(f, izmenit):
    """Перезаписать CSV: izmenit(rows) меняет список словарей на месте."""
    with f.open(newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        pol, rows = rd.fieldnames, list(rd)
    izmenit(rows)
    with f.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=pol)
        w.writeheader()
        w.writerows(rows)


def razdel(tekst, nachalo):
    """Строки таблицы (без шапки) под заголовком, начинающимся с `nachalo`."""
    lines = tekst.splitlines()
    i = next(k for k, s in enumerate(lines) if s.startswith(nachalo))
    out = []
    for s in lines[i + 1:]:
        if s.startswith("#"):
            break
        shapka = s.startswith(("| Показатель", "| Стратегия", "| Исключённая"))
        if s.startswith("| ") and not shapka:
            out.append([c.strip() for c in s.strip().strip("|").split(" | ")])
    return out


def chislo(s):
    s = s.replace("%", "").replace("−", "-").replace("+", "").replace(",", ".").strip()
    return Decimal(s)


def kvant(v, nd):
    return Decimal(v).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


def nesovpadeniya_tablicy1(tekst, svod, period, nachalo):
    """Каждое число таблицы 1/2 против l6_svod.csv: воспроизведено и отклонение — по строке, напечатано — как в таблице."""
    rows = razdel(tekst, nachalo)
    sv = [r for r in svod if r["period"] == period]
    bad = []
    if len(rows) != len(sv):
        return [f"строк {len(rows)} вместо {len(sv)}"]
    for r, s in zip(rows, sv):
        nd = 3 if s["pokazatel"] == "sharpe_skhema_pechati" else 2
        if chislo(r[2]) != kvant(s["vosproizvedeno"], nd):
            bad.append(("воспроизведено", r[0]))
        if chislo(r[3]) != kvant(s["otklonenie_pct"], 2):
            bad.append(("отклонение", r[0]))
        if chislo(r[1]) != Decimal(s["napechatano"]):
            bad.append(("напечатано", r[0]))
        if r[4] != s["v_predelah_5pct"]:
            bad.append(("в пределах", r[0]))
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


def test_format_pustoe_i_napechatannoe_kak_est():
    assert F.fmt("", 2) == F.NET
    assert F.fmt_kak_est("-1.9", True) == "−1,9 %"  # знаки напечатанного не добавляются
    assert F.fmt_kak_est("0.7") == "0,7"


def test_ochistit_daty_i_desyatichnye():
    s = F.ochistit("0.741 → 0.7: хвост 05.01–03.02.2026 (27 дней), П2 длиннее, с 22.12.2025")
    assert s == "0,741 → 0,7: хвост 5 января – 3 февраля 2026 (27 дней), период 2 длиннее, с 22 декабря 2025"
    assert not re.search(r"\d\.\d", s)


def test_net_chisel_s_tochkoj_vne_gde_lezhit(tekst):
    do8 = tekst.split("## 8. Где лежит")[0]
    assert not re.findall(r"[0-9]\.[0-9]", do8)
    assert not re.findall(r"\|\s*-\d", do8)  # ASCII-минус в начале ячейки
    assert not re.findall(r"[a-z]+_[a-z]+", do8)  # имён столбцов и кодов значений нет
    assert "nan" not in do8


# ---------- соответствие таблицам ----------
def test_tablica1_i_2_raven_l6_svod(tekst):
    svod = list(csv.DictReader((TABLICY / "l6_svod.csv").open(encoding="utf-8")))
    assert nesovpadeniya_tablicy1(tekst, svod, "P1", "### Таблица 1.") == []
    assert nesovpadeniya_tablicy1(tekst, svod, "P2", "### Таблица 2.") == []


def test_tablica1_oshibka_znaka_lovitsya(tmp_path, tekst):
    """Мутация: перепутанный знак у воспроизведённого значения в таблице — проверка соответствия обязана это найти."""
    d = kopiya(tmp_path)
    pravit(d / "l6_svod.csv", lambda rows: rows[4].update(vosproizvedeno="1.8653"))  # S5, просадка (была −1,8653)
    tekst2 = O.sobrat(d)
    svod = list(csv.DictReader((TABLICY / "l6_svod.csv").open(encoding="utf-8")))
    assert nesovpadeniya_tablicy1(tekst2, svod, "P1", "### Таблица 1.") == [("воспроизведено", "S5: Просадка")]


def test_tablica1_vne_5_procentov_s_prichinoj(tekst):
    # известный ответ: S5 «сделок в год» период 1: 0,7414 против 0,7, +5,909 %, нет
    r = [c for c in razdel(tekst, "### Таблица 1.") if c[0] == "S5: Сделок в год"][0]
    assert r == ["S5: Сделок в год", "0,7", "0,74", "+5,91 %", "нет"]
    assert "12 из 13" in tekst and "0,741 → 0,7" in tekst


def test_tablica3_17_strok_na_strategiyu_snachala_s5(tekst):
    for nach in ("### Таблица 3.", "### Таблица 3б."):
        rows = razdel(tekst, nach)
        strat = [r[0] for r in rows]
        assert strat == ["S5"] * 17 + ["S6"] * 17
        assert len({r[1] for r in rows[:17]}) == 17


def test_tablica3_bumaga_bez_pozicij_pomechena(tekst):
    rows = razdel(tekst, "### Таблица 3.")
    bez = {r[1] for r in rows if r[0] == "S5" and r[2] == "нет позиций"}
    assert bez == {"AFLT", "HYDR", "MTSS"}  # l6_po_tikeram, период 1, S5
    assert all(r[3] == "нет позиций" for r in rows if r[2] == "нет позиций")


def test_tablica3_znacheniya_iz_l6_po_tikeram(tekst):
    rows = {(r[0], r[1]): r for r in razdel(tekst, "### Таблица 3.")}
    for t in csv.DictReader((TABLICY / "l6_po_tikeram.csv").open(encoding="utf-8")):
        if t["period"] != "P1" or not t["sharpe_torgovyj"]:
            continue
        r = rows[(t["strategiya"], t["bumaga"])]
        assert chislo(r[2]) == kvant(t["sharpe_torgovyj"], 3)
        assert chislo(r[4]) == kvant(t["dohodnost_god_pct"], 2)
        assert int(r[6]) == int(t["sdelok_vhodov"])


def test_tablica6_17_strok_i_baza(tekst):
    rows = razdel(tekst, "### Таблица 6.")
    assert len(rows) == 18 and rows[0][0].startswith("Без исключений")
    assert rows[0][1] == "1,217"  # l6_spravochnye: ravnye_17, P1, S5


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


def test_sha256_vhodov_v_otchete(tekst):
    for imya in F.VHODY:
        assert F.sha256(TABLICY / f"{imya}.csv") in tekst
