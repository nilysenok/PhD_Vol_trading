"""L9: раздел «Главное», «Что править», параметры (легенда и разбор строки), SHA-256, распространение правок таблиц.

Ожидаемые числа считаются здесь отдельно из CSV (Decimal, одно округление); числа в отчёт руками не вписываются.
"""
import hashlib
import re
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import l9_format as F  # noqa: E402
import l9_otchet as O  # noqa: E402
import l9_parametry as P  # noqa: E402
from test_l9_pomoshch import TABLICY, chitat, kopiya, kvant, pravit  # noqa: E402


@pytest.fixture(scope="module")
def tekst():
    return O.sobrat()


def glavnoe(tekst):
    return tekst.split("## 0. Главное")[1].split("## 1.")[0]


def zap(v, nd):
    """Ожидаемая запись числа: Decimal от строки CSV, запятая, «−»."""
    d = kvant(v, nd)
    return ("−" if d < 0 else "") + format(abs(d), "f").replace(".", ",")


def test_glavnoe_devyat_punktov_v_nachale(tekst):
    """L12b: восемь пунктов в заданном порядке и девятый — про скрипт рисунка."""
    punkty = [s for s in glavnoe(tekst).splitlines() if s.startswith("- ")]
    nachala = ["Воспроизведение", "Почему его не", "Отбор параметров", "Отбор при комиссии", "Веса S5", "Число торговых дат",
               "Ставка", "Период до", "Скрипт рисунка"]
    assert len(punkty) == 9 and all(p.startswith(f"- **{n}") for p, n in zip(punkty, nachala))
    assert tekst.index("## 0. Главное") < tekst.index("## 1.")


def test_glavnoe_chisla_ravny_yachejkam_tablic(tekst):
    g = glavnoe(tekst)
    sv = {(r["period"], r["strategiya"], r["pokazatel"]): r for r in chitat("l6_svod")}
    l7 = {(r["variant"], r["strategiya"], r["period"]): r for r in chitat("l7_svod")}
    p1 = [r for r in chitat("l6_svod") if r["period"] == "P1"]
    s = sv[("P1", "S5", "sdelok_v_god")]
    ozhid = [f"{sum(r['v_predelah_5pct'] == 'да' for r in p1)} из {len(p1)}",  # 12 из 13
             f"расчётное {zap(s['vosproizvedeno'], 2)}", f"допуск от {zap(s['dopusk_min'], 3)} до {zap(s['dopusk_max'], 3)}",
             f"из того же расчёта ({zap(s['vosproizvedeno'], 3)}) округлением до одного знака",
             # было: «S5 — 0,205 по схеме печати и −0,350 при равных весах; S6 — −0,344»; теперь в скобках — ряд диссертации
             f"S5 — {zap(l7[('V1', 'S5', 'P1')]['sharpe_pechat'], 3)} ({zap(l7[('V1', 'S5', 'P1')]['sharpe_pechat_ryad_dissertacii'], 3)}) "
             f"по схеме печати и {zap(l7[('V1', 'S5', 'P1')]['sharpe_ew'], 3)} ({zap(l7[('V1', 'S5', 'P1')]['sharpe_ew_ryad_dissertacii'], 3)}) "
             f"при равных весах; S6 — {zap(l7[('V1', 'S6', 'P1')]['sharpe_ew'], 3)} ({zap(l7[('V1', 'S6', 'P1')]['sharpe_ew_ryad_dissertacii'], 3)})",
             f"Против напечатанных {sv[('P1', 'S5', 'sharpe_skhema_pechati')]['napechatano'].replace('.', ',')} и "
             f"{sv[('P1', 'S6', 'sharpe_skhema_pechati')]['napechatano'].replace('.', ',')}",
             # было: «S5 1,467, S6 2,095»; теперь рядом в скобках — ряд диссертации
             f"S5 {zap(l7[('V2', 'S5', 'P1')]['sharpe_ew'], 3)} ({zap(l7[('V2', 'S5', 'P1')]['sharpe_ew_ryad_dissertacii'], 3)}), "
             f"S6 {zap(l7[('V2', 'S6', 'P1')]['sharpe_ew'], 3)} ({zap(l7[('V2', 'S6', 'P1')]['sharpe_ew_ryad_dissertacii'], 3)})",
             f"сделок в год {zap(l7[('V2', 'S5', 'P1')]['sdelok_vhodov_v_god'], 2)} и {zap(l7[('V2', 'S6', 'P1')]['sdelok_vhodov_v_god'], 2)} "
             f"против {zap(l7[('V0', 'S5', 'P1')]['sdelok_vhodov_v_god'], 2)} и {zap(l7[('V0', 'S6', 'P1')]['sdelok_vhodov_v_god'], 2)}",
             "комиссии отбора 0,40 %", "оценивается при 0,05 %", "Отбор при комиссии 0,05 %",
             "В 2025 году в данных 318 дат, из них 65 — выходные", "1062 даты", "4,21 «года»",
             f"воспроизведено {zap(sv[('P1', 'S5', 'sharpe_skhema_pechati')]['vosproizvedeno'], 3)}",
             f"Шарп S5 — {zap(l7[('V0', 'S5', 'P1')]['sharpe_ew'], 3)}"]
    for o in ozhid:
        assert o in g, o
    fs = chitat("l6_fig41_sverka")
    assert f"({sum(r['sovpadaet'] == 'да' for r in fs)} значений из {len(fs)};" in g  # 10 из 10
    po_godam = [r for r in chitat("l6_po_godam") if r["strategiya"] == "S5" and r["bumag_s_vesom_torguyut"] == "0"]
    assert [r["god"] for r in po_godam] == ["2023"]
    assert f"в 2023 году из {po_godam[0]['bumag_s_vesom']} бумаг с весом не торгует ни одна" in g
    st = chitat("l6_stavka")
    assert f"{zap(st[-2]['stavka_pct_godovyh'], 0)} % держится до 30 декабря 2025" in g
    assert "нет источника" not in g and "источника для сверки" not in g  # ряд владельца есть на всём периоде
    assert "`cbr_key_rate.parquet` нет" in g and "в `docs/plany/trend/` ветки трендовых стратегий файла владельца пока нет" in g
    rs = chitat("l6_stavka_rashozhdeniya")
    assert f"в {len(rs)} отрезках, всего {sum(int(r['chislo_dat']) for r in rs)} торговых дат из" in g
    st1 = lambda v: zap(v, 0 if Decimal(v) == Decimal(v).to_integral_value() else 1)  # noqa: E731  (21 → «21», 16.5 → «16,5»)
    for r in rs:  # все отрезки расхождения, не только 2025 год; было: «в ряду X %, ключевая Y %»
        assert f"в ряду диссертации {st1(r['stavka_pechati_pct'])} %, в основном {st1(r['klyuchevaya_stavka_pct'])} %" in g
    sp = {(r["period"], r["strategiya"], r["skhema"]): r for r in chitat("l6_spravochnye") if r["tip"] == "stavka_vstuplenie_ves_period"}
    assert len(sp) == 6
    for (p, s, sk), r in sp.items():
        znak = "+" if kvant(r["delta"], 3) > 0 else ""
        # было: «Шарп при ставке по датам вступления против Шарпа ряда печати»; теперь «основной ряд против ряда диссертации»
        assert f"{zap(r['sharpe_stavka'], 3)} против {zap(r['bazovyj_sharpe_stavka'], 3)} ({znak}{zap(r['delta'], 3)})" in g, (p, s, sk)
    assert "(5 января 2026 — 3 февраля 2026)" in g
    assert f"— {zap(st[-1]['stavka_pct_godovyh'], 0)} % по основному ряду" in g  # было: «% по датам вступления»
    dnej = [int(l7[("V0", "S5", p)]["dnej"]) for p in ("P1", "P2")]
    assert f"от {dnej[1] - dnej[0]} добавленных дней" in g


def test_glavnoe_chislo_vne_dopuska_menyaetsya_s_tablicej(tmp_path):
    """Мутация: S6 «доля прибыльных» вне ±5 % — пункт 1 это показывает, число «12 из 13» меняется."""
    d = kopiya(tmp_path)
    pravit(d / "l6_svod.csv", lambda rows: [r.update(v_predelah_5pct="нет") for r in rows
                                            if r["period"] == "P1" and r["strategiya"] == "S6" and r["pokazatel"] == "sdelok_v_god"])
    g = glavnoe(O.sobrat(d))
    assert "11 из 13" in g and "Вне допуска два" in g and "сделок в год у S6" in g


def test_glavnoe_znacheniya_podstavlyayutsya_iz_tablic(tmp_path):
    d = kopiya(tmp_path)
    pravit(d / "l7_svod.csv", lambda rows: [r.update(sharpe_ew="-0.123456") for r in rows
                                            if r["variant"] == "V1" and r["strategiya"] == "S5" and r["period"] == "P1"])
    pravit(d / "l6_stavka.csv", lambda rows: rows[-1].update(stavka_pct_godovyh="12.5"))
    g = glavnoe(O.sobrat(d))
    assert "−0,123 (" in g and "— 12,5 % по основному ряду" in g  # было: «−0,123 при равных весах», «— 12,5 % по датам»


def test_pravki_teksta_chisla_i_tablica_opredelenij(tekst):
    t = tekst.split("## 3. Что править")[1].split("## 4.")[0]
    op = {(r["pokazatel"], r["osnova"], r["delitel"], r["usrednenie"]): r for r in chitat("l6_opredeleniya")}
    dolya = op[("dolya_pribylnyh", "dni_s_poziciej", "", "srednee_po_bumagam_s_poziciyami")]
    sv5 = next(r for r in chitat("l7_svod") if r["variant"] == "V0" and r["strategiya"] == "S5" and r["period"] == "P1")
    assert f"печатать {zap('0.741364', 2)} вместо 0,7" in t
    assert f"у S5 {sv5['bumag_bez_pozicij']} бумаги без позиций входят нулями" in t
    assert f"по {17 - int(sv5['bumag_bez_pozicij'])} бумагам с позициями — {zap(dolya['S5'], 2)} %" in t
    assert "по 30 декабря 2025, а не по 3 февраля 2026" in t
    assert "обратных волатильности" in t
    stroki = [s for s in t.splitlines() if s.startswith("| ") and "Показатель" not in s]
    # L12b: генератор печати и два соседних на показатель — 6 строк; генератор — по одному на показатель
    assert len(stroki) == 6 and sum(s.endswith("| да |") for s in stroki) == 2


def test_polnyj_spisok_opredelenij_18_strok_v_prilozhenii(tekst):
    pr = tekst.split("## 10. Приложение")[1]
    assert len([s for s in pr.split("### Таблица П2")[0].splitlines() if s.startswith("| ") and "Показатель" not in s]) == 18


# ---------- параметры ----------
def test_parametry_slovami_s5_2026_i_gruppirovka_let():
    s = ("2022: 10 конф.; pivot monthly classic, фильтры 3; atr tp 0.3 sl 0.75; hold 5 | "
         "2023: 10 конф.; pivot monthly classic, фильтры 3; atr tp 0.3 sl 0.75; hold 5 | "
         "2026: 10 конф.; pivot — не подбирается в коде хвоста 2026; atr tp 1.0 sl 1.5; hold 8")
    t = P.parametry_slovami(s, "10")
    assert t == ("2022–2023: уровни месячные классические, фильтры — набор 3; цель 0,3 ATR, стоп 0,75 ATR; не дольше 5 дн.<br>"
                 "2026: сигнал — по умолчанию кода 2026, не подбирался; цель 1,0 ATR, стоп 1,5 ATR; не дольше 8 дн.")
    assert "конф" not in t and "nan" not in t


def test_parametry_slovami_s6_vwap_i_2026():
    s = ("2024: 10 конф.; VWAP-окно 60, dev 1.5, bias OFF, фильтры 1; vwap sl_dev 2.5; hold 5 | "
         "2026: 10 конф.; VWAP-окно 20, dev 2.0, bias и фильтры — не подбирается в коде хвоста 2026; atr tp 2.0 sl 1.5; hold 8")
    t = P.parametry_slovami(s, "10")
    assert "VWAP за 60 дн., вход при отклонении 1,5σ, без смещения, фильтры — набор 1; цель — VWAP, стоп — 2,5σ от VWAP" in t
    assert "смещение и фильтры не подбирались (код 2026); цель 2,0 ATR, стоп 1,5 ATR" in t


@pytest.mark.parametrize("plohoe", [
    "2022: 10 конф.; pivot nan nan, фильтры nan; pivot tp nan sl nan; hold 5",
    "2022: 10 конф.; pivot monthly classic, фильтры 3; atr tp 0.3 sl 0.75",
    "2022: 10 конф.; pivot daily classic, фильтры 3; atr tp 0.3 sl 0.75; hold 5"])
def test_parametry_neponyatnoe_ne_zamenyaetsya_zaglushkoj(plohoe):
    with pytest.raises(F.Otkaz):
        P.parametry_slovami(plohoe, "10")


def test_vse_stroki_parametrov_razbirayutsya_i_legenda_so_ssylkami(tekst):
    k = P.chislo_konfiguracij(F.zagruzit())
    for r in chitat("l6_po_tikeram"):
        assert "конф" not in P.parametry_slovami(r["parametry_po_godam"], k).replace(f"({k} конф.)", "")
    leg = tekst.split("### Как читать строку")[1].split("### Таблица 3.")[0]
    ssylki = tekst.split("### Строки исходного кода")[1].split("## 11.")[0]  # L13: строки кода — одним списком в приложении, не в легенде
    assert re.search(r"`strategies_walkforward_v4_1\.py:352-356`", ssylki) and "`L6_OTCHET.md:76`" in ssylki
    assert not re.search(r"\.py:\d|L6_OTCHET\.md:\d", leg)
    assert "по умолчанию кода 2026" in leg and "полпути" in leg and "ATR" in leg
    assert "10 наборов" in leg and "Не дольше N дн." in leg
    assert not re.search(r"`[^`]*`", tekst.split("### Таблица 3.")[1].split("### Таблица 3б.")[0])  # ссылки — только в легенде


# ---------- SHA-256 и распространение правок ----------
def test_sha256_vhodov_v_otchete_ravny_nezavisimomu_hashu(tekst):
    for imya in F.VHODY_SHA:
        ozhid = hashlib.sha256((TABLICY / f"{imya}.csv").read_bytes()).hexdigest()
        assert re.search(rf"`[^`]*{imya}\.csv` — {ozhid}\n", tekst), imya


def test_sha256_menyaetsya_tolko_u_izmenyonnoj_tablicy(tmp_path, tekst):
    d = kopiya(tmp_path)
    pravit(d / "l6_stavka.csv", lambda rows: rows[0].update(chislo_dat="39"))
    t2 = O.sobrat(d)
    novyj = hashlib.sha256((d / "l6_stavka.csv").read_bytes()).hexdigest()
    star = hashlib.sha256((TABLICY / "l6_stavka.csv").read_bytes()).hexdigest()
    assert novyj in t2 and star not in t2 and star in tekst
    for imya in F.VHODY_SHA:
        if imya != "l6_stavka":
            assert hashlib.sha256((d / f"{imya}.csv").read_bytes()).hexdigest() in t2


@pytest.mark.parametrize("tablica,pole,kak", [
    ("l6_svod", "vosproizvedeno", None), ("l6_po_godam", "bumag_s_vesom_torguyut", "5"),
    ("l6_po_godam", "sharpe_ravnye_vesa", "7.123456"), ("l6_spravochnye", "sharpe_stavka", "7.123456"),
    ("l7_svod", "sharpe_pechat", "7.123456"), ("l7_po_godam", "sharpe_ew", "7.123456"),
    ("l7_parametry_sravnenie", "nabor_otlichaetsya", "99"), ("l6_opredeleniya", "S5", "9.876543"),
    ("l6_fig41_sverka", "srednee_csv", "9.876543"), ("l6_stavka", "stavka_pct_godovyh", "33.0"),
    ("l6_po_tikeram", "dohodnost_god_pct", "7.123456")])
def test_pravka_lyuboj_tablicy_menyaet_otchet(tmp_path, tekst, tablica, pole, kak):
    """Все числа берутся из таблиц: правка ячейки каждой входной таблицы меняет текст отчёта."""
    d = kopiya(tmp_path)
    pravit(d / f"{tablica}.csv", lambda rows: rows[2].update({pole: kak or "7.123456"}))
    assert O.sobrat(d) != tekst
