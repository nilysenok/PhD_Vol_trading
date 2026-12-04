"""L12b: правки круга 3 в отчёте — выводы идут из флагов таблиц (не шаблон), напечатанное согласовано, среднее по 17 бумагам
равно таблице 1, новые столбцы и пункты. Мутации таблиц — в памяти (копия в tmp_path), числа считаются здесь отдельно."""
import ast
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


@pytest.fixture(scope="module")
def tekst():
    return O.sobrat()


def glavnoe(t):
    return t.split("## 0. Главное")[1].split("## 1.")[0]


def razdel3(t):
    return t.split("## 3. Что править")[1].split("## 4.")[0]


def sdelki_s5(rows):
    return [r for r in rows if r["period"] == "P1" and r["strategiya"] == "S5" and r["pokazatel"] == "sdelok_v_god"]


# ---------- выводы — из флагов таблиц ----------
def test_flag_v_predelah_menyaet_glavnoe_i_razdel3(tmp_path, tekst):
    """Подмена флага «в пределах» у «сделок в год S5» (в памяти) меняет «Главное» и раздел 3."""
    assert "12 из 13" in glavnoe(tekst) and "печатать 0,74 вместо 0,7" in razdel3(tekst)
    d = kopiya(tmp_path)
    # пометка владельца «печатать 0,74» (Д-008) лежит в столбце resheno_vladelcem и печатается всегда; для проверки флага она снята
    pravit(d / "l6_svod.csv", lambda rows: [r.update(v_predelah_5pct="да", resheno_vladelcem="") for r in sdelki_s5(rows)])
    t = O.sobrat(d)
    g = glavnoe(t)
    assert "13 из 13" in g and "Вне допуска — ни одного" in g and "Показателей вне допуска нет" in g
    assert "Вне допуска один" not in g and "Проверено 12 определений" not in g
    assert "число 0,7 менять не требуется" in razdel3(t) and "печатать 0,74" not in razdel3(t)


def test_flag_okruglenie_menyaet_glavnoe_i_razdel3(tmp_path):
    d = kopiya(tmp_path)
    pravit(d / "l6_svod.csv", lambda rows: [r.update(sovpadaet_pri_okruglenii="нет") for r in sdelki_s5(rows)])
    t = O.sobrat(d)
    assert "получается из того же расчёта" not in glavnoe(t)
    assert "при округлении до одного знака не совпадает" in razdel3(t)


def test_opredelenie_v_dopuske_menyaet_vyvod_glavnogo(tmp_path):
    """Если какое-то определение попадает в допуск, текст говорит это прямо, а не «ни одно не попадает»."""
    d = kopiya(tmp_path)
    pravit(d / "l6_opredeleniya.csv", lambda rows: [r.update(S5="0.70") for r in rows if r["pokazatel"] == "sdelok_v_god"
                                                    and r["osnova"] == "vhody_iz_nulya" and r["delitel"] == "4_kalendarnyh_goda"
                                                    and r["usrednenie"] == "srednee_po_17"])
    g = glavnoe(O.sobrat(d))
    assert "в допуск попадают 1: «входы из нулевой позиции; среднее по всем бумагам; на 4 календарных года» — 0,70" in g
    assert "ни одно не попадает" not in g and "подбором определения" not in g


# ---------- напечатанное согласовано ----------
def podmenit_napechatano(d, novoe="0.8", svod=True, opredeleniya=True):
    if svod:
        pravit(d / "l6_svod.csv", lambda rows: [r.update(napechatano=novoe) for r in rows
                                                if r["strategiya"] == "S5" and r["pokazatel"] == "sdelok_v_god"])
    if opredeleniya:
        pravit(d / "l6_opredeleniya.csv", lambda rows: [r.update(napechatano_S5=novoe) for r in rows
                                                        if r["pokazatel"] == "sdelok_v_god"])


def test_napechatano_podmena_menyaet_tablicu1_i_razdel3_soglasovanno(tmp_path):
    d = kopiya(tmp_path)
    podmenit_napechatano(d)
    t = O.sobrat(d)
    assert [r[1] for r in razdel(t, "### Таблица 1.") if r[0] == "S5: Сделок в год"] == ["0,8"]
    assert "печатать 0,74 вместо 0,8" in razdel3(t) and "вместо 0,7:" not in razdel3(t)
    assert "| 0,8 / 2,0 |" in razdel3(t) and "| 0,7 / 2,0 |" not in razdel3(t)
    assert "напечатано 0,8" in glavnoe(t)


def test_napechatano_v_odnoj_tablice_otkaz(tmp_path):
    for kw in ({"opredeleniya": False}, {"svod": False}):
        d = kopiya(tmp_path, f"t{len(kw)}{list(kw)[0]}")
        podmenit_napechatano(d, **kw)
        with pytest.raises(F.Otkaz, match="расходится"):
            O.sobrat(d)


def test_napechatano_sverka_s_faylom(tmp_path):
    """l6_svod против napechatano_A.csv (a_obshchee.napechatano): совпадает — проходит; изменено согласованно в таблицах — отказ."""
    F.proverit_napechatano(F.zagruzit(), sravnit_s_fajlom=True)
    d = kopiya(tmp_path)
    podmenit_napechatano(d)
    with pytest.raises(F.Otkaz, match="napechatano_A.csv"):
        F.proverit_napechatano(F.zagruzit(d), sravnit_s_fajlom=True)


# ---------- среднее по 17 бумагам ----------
def test_srednee_po_17_tablicy_3_ravno_tablice_1_i_srednemu_po_bumagam(tekst):
    """Доходность, экспозиция, просадка, сделок в год: строка «Среднее по 17 бумагам» = таблица 1/2 и среднее 17 строк бумаг."""
    kol = {5: ("Доходность, % годовых", "dohodnost_god_pct"), 6: ("Экспозиция", "ekspoziciya_pct"),  # было 4, 5, 6, 8: +1 столбец ряда диссертации
           7: ("Просадка", "prosadka_pct"), 9: ("Сделок в год", "sdelok_v_god")}
    for nach, tab1, period in (("### Таблица 3.", "### Таблица 1.", "P1"), ("### Таблица 3б.", "### Таблица 2.", "P2")):
        rows, t1 = razdel(tekst, nach), {r[0]: r for r in razdel(tekst, tab1)}
        for s in ("S5", "S6"):
            sr = next(r for r in rows if r[0] == s and r[1] == "Среднее по 17 бумагам")
            tik = [t for t in chitat("l6_po_tikeram") if t["period"] == period and t["strategiya"] == s]
            assert len(tik) == 17
            for i, (imya, pole) in kol.items():
                assert sr[i] == t1[f"{s}: {imya.split(',')[0] if i != 5 else imya}"][2], (nach, s, imya)
                sredn = sum(Decimal(t[pole]) for t in tik) / 17
                assert abs(sredn - chislo(sr[i])) < Decimal("0.0051"), (nach, s, imya, sredn)


def test_srednee_menyaetsya_vmeste_s_tablicej_1(tmp_path):
    d = kopiya(tmp_path)
    pravit(d / "l6_svod.csv", lambda rows: [r.update(vosproizvedeno="9.87") for r in rows
                                            if r["period"] == "P1" and r["strategiya"] == "S6" and r["pokazatel"] == "ekspoziciya_pct"])
    t = O.sobrat(d)
    sr = next(r for r in razdel(t, "### Таблица 3.") if r[0] == "S6" and r[1].startswith("Среднее"))
    assert sr[6] == "9,87 %"  # было sr[5]: экспозиция сдвинута на столбец ряда диссертации


# ---------- новые столбцы и пункты ----------
def test_tablica3_malo_dnej_chislo_ostaetsya_primechanie_otdelno(tekst):
    rows = {(r[0], r[1]): r for r in razdel(tekst, "### Таблица 3.")}
    malo = [t for t in chitat("l6_po_tikeram") if t["period"] == "P1" and t["pometka"].startswith("меньше 10 дней")]
    assert len(malo) == 9
    for t in malo:
        r = rows[(t["strategiya"], t["bumaga"])]
        assert chislo(r[2]) == Decimal(t["sharpe_torgovyj"]).quantize(Decimal("0.001")) and r[10] == t["pometka"]  # было r[9]


def test_tablica3b_tolko_parametry_2026(tekst):
    rows = razdel(tekst, "### Таблица 3б.")
    zag = next(s for s in tekst.splitlines() if s.startswith("| Стратегия | Бумага") and "Параметры 2026" in s)
    assert "Параметры 2026 (первая из 10" in zag and "Сделок за период (входов)" in zag
    assert all("2022" not in r[11] and "2025" not in r[11] for r in rows) and "как в таблице 3" in tekst  # было r[10]


def test_tablica4_stolbec_dat_v_vyhodnye(tekst):
    rows = {(r[0], r[1][:4]): r for r in razdel(tekst, "## 5. Таблица 4.")}
    for g in chitat("l6_po_godam"):
        assert rows[(g["strategiya"], g["god"])][10] == g["dat_v_vyhodnye"]  # было [8]: +2 столбца ряда диссертации
    assert rows[("S5", "2025")][10] == "65"


def test_chislo_dat_i_vyhodnyh_iz_tablicy(tmp_path):
    d = kopiya(tmp_path)
    pravit(d / "l6_po_godam.csv", lambda rows: [r.update(dat_v_vyhodnye="7") for r in rows if r["god"] == "2025"])
    t = O.sobrat(d)
    assert "из них 7 — выходные дни" in glavnoe(t) and "в 2025 году в данных 7 дат выходного дня" in razdel3(t)


def test_komissiya_otbora_iz_koda():
    src = ast.parse((Path(__file__).resolve().parents[2] / "scripts/diap/l7_varianty.py").read_text(encoding="utf-8"))
    k = {n.targets[0].id: n.value.value for n in src.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)}
    assert F.komissiya("COMM_ISHODNAYA") == f"{k['COMM_ISHODNAYA'] * 100:.2f}".replace(".", ",") == "0,40"
    assert F.komissiya("COMM", "l2_yadro.py") == "0,05"
    with pytest.raises(F.Otkaz):
        F.komissiya("NET_TAKOJ_KONSTANTY")


def test_legenda_po_kodu_i_ssylki_odnoj_strokoj(tekst):
    leg = tekst.split("### Как читать строку")[1].split("### Таблица 3.")[0]
    ssylki = tekst.split("### Строки исходного кода")[1].split("## 11.")[0]  # L13: ссылки — одним списком в приложении
    assert "по прошлым данным" not in leg and "включает и сам год" in leg
    assert "Входной фильтр по объёму" in leg and "меньше 0,5 от средней за 20 дней" in leg and "не больше нуля" in leg
    assert all(s in ssylki for s in ("`strategies_walkforward.py:361`", "`s5_rerun.py:282-283`", "`s5s6_rerun.py:149-150`", "`:260-261`",
                                     "`stage5_msp.py:137`"))
    assert "выход, когда ADX выше 30" in leg and "пересекает центральный уровень P" in leg and "ближе чем на 0,5σ" in leg
    assert "При Z меньше D" in leg and "дальше входа, а не у границы" in leg
    assert "Параметры есть и у бумаг с пометкой «нет позиций»" in leg
    assert not re.search(r"\.py:\d", leg) and "`strategies_walkforward_v4_1.py:207-212`" in ssylki
    assert len([s for s in tekst.splitlines() if "strategies_walkforward_v4_1.py:207-212" in s]) == 1  # один список, не россыпь


def test_tablicy_7b_7v_srazu_posle_7_i_ne_v_prilozhenii(tekst):
    i7, i7b, i7v = (tekst.index(f"### Таблица {n}.") for n in ("7", "7б", "7в"))
    assert i7 < i7b < i7v < tekst.index("## 9. Ставка") < tekst.index("## 10. Приложение")
    assert "### Таблица 7б" not in tekst.split("## 10. Приложение")[1]


def test_stavka_klyuchevaya_i_vhod_v_posledniy_den(tekst):
    st = chitat("l6_stavka")
    sec = tekst.split("## 9. Ставка")[1].split("### Таблица 8.")[0]
    # было: «Ключевая ставка по датам вступления в силу» (заголовок столбца); теперь это основной ряд — раздел начинается с его описания
    assert "ключевая ставка Банка России по датам вступления в силу" in sec and "Торговых дат" in sec
    assert "нет источника" not in tekst and not any(r["klyuchevaya_pometka"] == "нет источника в ветке" for r in st)  # L13: ряд владельца
    assert all(r["klyuchevaya_stavka_po_datam_vstupleniya"] for r in st) and "key_rate_cbr_vladelec.csv" in sec
    assert "27 торговых дат" in sec and "21,00 % (с 28 октября 2024); 20,00 % (с 9 июня 2025)" in sec
    t3b = tekst.split("### Таблица 3б.")[1].split("## 5.")[0]
    assert "Входов в последний день периода (3 февраля 2026): S5 — 0, S6 — 1 (TATN)" in t3b
    assert "Входов в последний день периода (30 декабря 2025): S5 — 0, S6 — 0." in tekst


def test_tablicy_5_6_povtory_i_itogi(tekst):
    assert tekst.count("¹ В окно отбора") == 1 and tekst.index("¹ В окно отбора") > tekst.index("### Таблица 5г.")
    assert tekst.count("от схемы весов не зависят") == 1 and "У S6 схема печати" not in tekst
    sp = [r for r in chitat("l6_spravochnye") if r["tip"] == "bez_bumagi" and r["strategiya"] == "S5" and r["period"] == "P1"
          and r["skhema"] == "pechat_W2_InvVol"]
    hud = min(sp, key=lambda r: Decimal(r["delta"]))
    d = Decimal(hud["delta"]).quantize(Decimal("0.001"))
    assert f"Наибольшее падение Шарпа S5 при исключении одной бумаги (период 1, схема печати, ключевая ставка): {hud['isklyucheno']}, −{abs(d)}".replace(".", ",") in tekst
    assert "Бумаги без позиций (период 1: AFLT, HYDR, MTSS; период 2: HYDR, MTSS)" in tekst
    assert "только от делителя 16 вместо 17" in tekst and "умноженный на 17/16" in tekst


def test_opredeleniya_shag_a_i_ostatki_kod():
    import l9_razdely_a as A
    assert not hasattr(A, "nashe")
    assert [F.sklon(n, "бумага", "бумаги", "бумаг") for n in (1, 2, 5, 11, 12, 21, 22, 25, 111)] == [
        "бумага", "бумаги", "бумаг", "бумаг", "бумаг", "бумага", "бумаги", "бумаг", "бумаг"]


def test_prichina_ne_razobrana_ostaetsya_ochishchennyj_tekst(tmp_path):
    d = kopiya(tmp_path)
    pravit(d / "l6_svod.csv", lambda rows: [r.update(prichina="что-то новое 0.5") for r in rows
                                            if r["period"] == "P2" and r["strategiya"] == "S5" and r["pokazatel"] == "dohodnost_pct"])
    assert "Доходность у S5 (в допуске ±5 %, при округлении до напечатанных знаков" in O.sobrat(d)
    assert "что-то новое 0,5" in O.sobrat(d)


def test_opredeleniya_tablicy_1_dlya_chitatelya(tekst):
    t1 = tekst.split("## 2. Таблица 2.")[0]
    assert "«Торговый Шарп (без ставки)» — средняя дневная доходность" in t1 and "«Шарп с учётом ставки» — " in t1
