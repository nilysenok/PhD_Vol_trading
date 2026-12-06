"""M5: сборщик отчёта по честному варианту (`m_otchet.py`) на маленьких синтетических таблицах во временной папке.

Инварианты: каждое число «Главного» и таблицы владельца берётся из таблиц (подмена ячейки меняет отчёт); «улучшение», «планка»,
«пустой» — из данных (подмена флага меняет текст); нет необязательных таблиц — явная строка, а не падение; `--check` ловит ручную правку.
Известные ответы посчитаны руками в комментариях. В сеть и в данные после 03.02.2026 тесты не ходят.
"""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import m_otchet as M  # noqa: E402
from l9_format import Otkaz  # noqa: E402
from m_itog_fakty import OSTANOVKA  # noqa: E402
from test_m_otchet_pomoshch import ZAGOLOVOK, chitat, perezapisat_reestr, postroit, razdel, stroka, zapisat, zapisat_krug  # noqa: E402

# Цели: S5 1,0; 2,0; 1,0; 1,0; −2,0; 50,0. S6 2,0; 4,0; 3,0; 2,0; −5,0; 60,0 (test_m_otchet_pomoshch.CELI).
# S5 № 2 [0,2; 0,9; 0,9; 0,6; −2,5; 40]: отклонения 0,8; 0,55; 0,1; 0,4; 0,25; 0,2 — мера 80,0 %.
# S6 № 2 [−0,1; −0,1; 0,8; 0,4; −2,5; 31]: 1,05; 1,025; 0,7333; 0,8; 0,5; 0,4833 — мера 105,0 %.
# Пустой вариант (все показатели 0): отклонение каждого ровно 1 — мера 100,0 %.
SHAPKA = ZAGOLOVOK + ["pustoj"]
S5_KRUG2 = [0.2, 2.0, 1.0, 1.0, -2.0, 50.0]  # мера 80,0 % (только Шарп далёк от цели)


def sobrat(diap):
    return M.sobrat(diap)


def glavnoe(diap):
    return razdel(sobrat(diap), 0)


def pravit_krug1(diap, s, nomer, znach, **kw):
    f = diap / "tables" / "m_krug1_varianty.csv"
    rows = chitat(f)
    i = next(k for k, r in enumerate(rows) if r["strategiya"] == s and r["nomer"] == str(nomer))
    rows[i] = stroka(1, nomer, s, znach, **kw)
    zapisat(f, SHAPKA, rows)
    perezapisat_reestr(diap)  # честная правка: реестр пересобран из таблиц


def krug2(*varianty):
    return [stroka(2, n, s, z, vhodov=50, gruppa="г2", otlichie="о2", pustoj="нет", sharpe_ew_2018_2021="", vhodov_vsego_2018_2021="")
            for n, s, z in varianty]


def pary_kruga2(sharpe_s6):
    """Круг 2: S5 с мерой 80,0 %, S6 — все показатели у цели, кроме Шарпа sharpe_s6 (мера S6 = |sharpe − 2| / 2)."""
    return krug2((201, "S5", S5_KRUG2), (201, "S6", [sharpe_s6, 4.0, 3.0, 2.0, -5.0, 60.0]))


def test_vse_chetyrnadcat_razdelov_i_net_pustyh(tmp_path):
    t = sobrat(postroit(tmp_path))
    assert re.findall(r"^## (\d+)\. ", t, re.M) == [str(i) for i in range(14)]  # 12 — три вопроса владельца, 13 — правила прежние
    for i in range(14):
        assert [x for x in razdel(t, i).splitlines()[1:] if x.strip()], f"раздел {i} пуст"


def test_neobyazatelnye_tablicy_dayut_yavnuyu_stroku(tmp_path):
    diap = postroit(tmp_path)
    t = sobrat(diap)
    for i in (8, 9):
        assert "ещё не посчитано" in razdel(t, i), f"раздел {i}: нет явной строки"
    pril = M.sobrat_prilozhenie(diap)  # таблицы раздела 7 (по 17 тикерам) — в приложении, раздел П4: там и явная строка
    assert "ещё не посчитано" in pril.split("## П4.")[1].split("## П5.")[0]
    assert "Выбран по годам 2018–2021:** ещё не посчитано" in glavnoe(diap)


def test_obyazatelnye_vhody_otkaz(tmp_path):
    diap = postroit(tmp_path / "a")
    (diap / "celi_chestnyj.csv").unlink()
    with pytest.raises(Otkaz):
        sobrat(diap)
    diap2 = postroit(tmp_path / "b")
    (diap2 / "tables" / "m_krug1_varianty.csv").unlink()
    with pytest.raises(Otkaz):
        sobrat(diap2)
    assert M.main(["--diap", str(diap2)]) == 2


def test_tablica_ne_shoditsya_s_celyami_otkaz(tmp_path):
    """Ячейка подменена без пересчёта отклонения: таблица не сходится с целями — отказ, а не молчаливое число."""
    diap = postroit(tmp_path)
    f = diap / "tables" / "m_krug1_varianty.csv"
    rows = chitat(f)
    rows[1]["sharpe_ew"] = "0.9"
    zapisat(f, SHAPKA, rows)
    with pytest.raises(Otkaz, match="отклонение"):
        sobrat(diap)


def test_glavnoe_chisla_iz_tablic_i_podmena_yachejki(tmp_path):
    diap = postroit(tmp_path)
    g = glavnoe(diap)
    assert "мера пары 105,0 %" in g  # max(80,0 %; 105,0 %)
    assert "S5 — круг 1, № 02" in g and "S6 — круг 1, № 02" in g
    # круг 0 — одна честная строка на обе стратегии, в круге 1 по 3 на стратегию: честных попыток 1 + 3 = 4, все различны
    assert "честных попыток на тестовом периоде 2022–2025: S5 — 4, S6 — 4" in g and "S5 — 4, S6 — 4. Всего строк реестра 7" in g
    pravit_krug1(diap, "S6", 2, [1.5, 4.0, 3.0, 2.0, -5.0, 60.0], vhodov=41)  # мера S6 № 2 падает до 25,0 %
    g2 = glavnoe(diap)
    assert "мера пары 80,0 %" in g2 and "мера пары 105,0 %" not in g2


def test_tablica_vladelca_berut_chisla_iz_tablic(tmp_path):
    diap = postroit(tmp_path)
    t1 = razdel(sobrat(diap), 1)
    assert "| Шарп (равные веса, 17 бумаг) | 1,000 |" in t1 and "0,200" in t1 and "−0,100" in t1
    pravit_krug1(diap, "S5", 2, [0.25, 0.9, 0.9, 0.6, -2.5, 40.0], vhodov=41)
    t2 = razdel(sobrat(diap), 1)
    assert "0,250" in t2 and "0,200" not in t2


def test_chestnyj_sejchas_zapolnyaetsya_iz_tablicy(tmp_path):
    diap = postroit(tmp_path)
    zag = ["strategiya", "sharpe_ew", "dohodnost_pct", "ekspoziciya_pct", "sdelok_vhodov_v_god", "prosadka_pct",
           "dolya_pribylnyh_dnej_pct", "sharpe_ew_stavka_dissertacii"]
    rows = [{"strategiya": "S5", "sharpe_ew": "-0.35", "dohodnost_pct": "-0.3", "ekspoziciya_pct": "0.98",
             "sdelok_vhodov_v_god": "0.73", "prosadka_pct": "-5.7", "dolya_pribylnyh_dnej_pct": "47.0"},
            {"strategiya": "S6", "sharpe_ew": "-0.34", "dohodnost_pct": "-0.2", "ekspoziciya_pct": "3.37",
             "sdelok_vhodov_v_god": "2.2", "prosadka_pct": "-11.5", "dolya_pribylnyh_dnej_pct": "47.7"}]
    zapisat(diap / "tables" / "m_pustye_yachejki.csv", zag, rows)
    t1 = razdel(sobrat(diap), 1)
    assert "−0,350" in t1 and "−0,340" in t1 and "0,98" in t1
    # мера «честного сейчас» — наибольшее отклонение: S5 просадка |−5,7 − (−2)| / 2 = 1,85; S6 просадка |−11,5 − (−5)| / 5 = 1,3
    assert "185,0 %" in t1 and "130,0 %" in t1
    rows[0]["sharpe_ew"] = "-0.5"
    zapisat(diap / "tables" / "m_pustye_yachejki.csv", zag, rows)
    assert "−0,500" in razdel(sobrat(diap), 1)


@pytest.mark.parametrize("sharpe_s6,uluchshenie", [(-0.08, True), (-0.0802, False), (-0.09, False), (-0.1, False)])
def test_uluchshenie_granica_odin_punkt(tmp_path, sharpe_s6, uluchshenie):
    """Круг 1: мера пары 1,05. Круг 2: −0,08 → 1,04 (снижение ровно 0,01 — улучшение); −0,0802 → 1,0401 (0,0099 — нет);
    −0,09 → 1,045 (0,005 — нет); −0,1 → 1,05 (0 — нет). Мутация «строго больше 0,01» или «≥ 0,02» ловится первой строкой."""
    diap = postroit(tmp_path, krug2=pary_kruga2(sharpe_s6))
    t4 = razdel(sobrat(diap), 4)
    assert re.search(r"^\| 2 \| .*\| (да|нет) \(было 105,0 %\) \|$", t4, re.M).group(1) == ("да" if uluchshenie else "нет")
    k2 = M.sobrat_prilozhenie(diap).split("### Круг 2")[1]  # фраза об улучшении круга — в приложении, раздел П3
    assert ("улучшение есть" in k2) is uluchshenie
    assert ("улучшения нет" in k2) is (not uluchshenie)


def test_stroka_kruga_v_tablice_krugov(tmp_path):
    t4 = razdel(sobrat(postroit(tmp_path, krug2=pary_kruga2(-0.08))), 4)
    # круг 1: мера пары 105,0 % против честной строки круга 0 (150,0 %); круг 2: 104,0 % против 105,0 %
    assert re.search(r"^\| 1 \| 6 \(3 \+ 3\) .*\| 105,0 % \| .*да \(было 150,0 %\) \|$", t4, re.M), t4
    assert re.search(r"^\| 2 \| 2 \(1 \+ 1\) .*\| 104,0 % \| .*да \(было 105,0 %\) \|$", t4, re.M), t4


def test_pustoj_variant_ne_luchshij(tmp_path):
    diap = postroit(tmp_path)
    t = sobrat(diap)
    # пустой S6 № 3 имеет меру ровно 100,0 % — меньше 105,0 % у № 2, но лучшим не считается
    # таблицы вариантов кругов — в приложении (M8b)
    assert "100,0 %" in M.sobrat_prilozhenie(diap) and "S6 — круг 1, № 02" in razdel(t, 0) and "S6 — круг 1, № 03" not in razdel(t, 0)
    pravit_krug1(diap, "S6", 3, [0, 0, 0, 0, 0, 0], vhodov=5)  # появились входы — вариант непустой, лучший
    g = glavnoe(diap)
    assert "S6 — круг 1, № 03" in g and "мера пары 100,0 %" in g
    pravit_krug1(diap, "S6", 3, [0, 0, 0, 0, 0, 0], vhodov=5, pustoj="да")  # флаг столбца сильнее числа входов
    assert "S6 — круг 1, № 03" not in glavnoe(diap)


def test_planka_p5_i_ostanovka_iz_dannyh(tmp_path):
    # отклонение Шарпа 0,04 у обеих стратегий, остальное у цели: мера пары 4,0 % — планка П5
    diap = postroit(tmp_path, krug2=krug2((201, "S5", [0.96, 2.0, 1.0, 1.0, -2.0, 50.0]), (201, "S6", [1.92, 4.0, 3.0, 2.0, -5.0, 60.0])))
    t = sobrat(diap)
    assert "П5 — мера не больше 5 %" in razdel(t, 0) and "остановка: П5 достигнута" in razdel(t, 11)


def test_tri_kruga_bez_uluchsheniya_ostanavlivayut(tmp_path):
    diap = postroit(tmp_path, krug2=pary_kruga2(-0.1))
    for k in (3, 4):
        rows = [stroka(k, 300 * k + i, s, z, vhodov=50, pustoj="нет") for i, (s, z) in enumerate(
            (("S5", S5_KRUG2), ("S6", [-0.1, 4.0, 3.0, 2.0, -5.0, 60.0])))]
        zapisat_krug(diap, k, rows, SHAPKA)
        g = glavnoe(diap)
        if k == 3:
            assert "кругов подряд без улучшения — 2 из 3" in g and "Круги продолжаются." in g and OSTANOVKA not in g
    assert "кругов подряд без улучшения — 3 из 3 (остановка: три круга подряд без улучшения)" in g and OSTANOVKA in g


def test_check_lovit_ruchnuyu_pravku(tmp_path, capsys):
    diap = postroit(tmp_path)
    assert M.main(["--diap", str(diap)]) == 0
    assert M.main(["--diap", str(diap), "--check"]) == 0
    assert "OK" in capsys.readouterr().out
    fajl = diap / "OTCHET_CHESTNYJ.md"
    ishodnyj = fajl.read_text(encoding="utf-8")
    fajl.write_text(ishodnyj.replace("105,0 %", "105,1 %", 1), encoding="utf-8")
    assert M.main(["--diap", str(diap), "--check"]) == 1
    fajl.write_text(ishodnyj + "дописано руками\n", encoding="utf-8")
    assert M.main(["--diap", str(diap), "--check"]) == 1
    fajl.unlink()
    assert M.main(["--diap", str(diap), "--check"]) == 1
    assert M.main(["--diap", str(diap)]) == 0 and M.main(["--diap", str(diap), "--check"]) == 0


def test_check_lovit_izmenenie_tablicy_posle_zapisi(tmp_path):
    diap = postroit(tmp_path)
    assert M.main(["--diap", str(diap)]) == 0
    f = diap / "tables" / "m_krug1_varianty.csv"
    rows = chitat(f)
    rows[0]["vhodov_vsego"] = "41"  # отклонения не затронуты; меняется хэш входной таблицы в разделе 11
    zapisat(f, SHAPKA, rows)
    assert M.main(["--diap", str(diap), "--check"]) == 1


def test_net_dat_hvosta_2026(tmp_path):
    t = sobrat(postroit(tmp_path))
    assert not re.search(r"\b2026-\d\d-\d\d\b", t)
    # в тексте допустима только граница периода «03.02.2026» из слов владельца (заголовки раздела 9); других дат 2026 года нет
    # и начало хвоста «05.01.2026» в блоке «Правила прежние» (раздел 13); других дат 2026 года нет
    assert set(re.findall(r"\b\d\d\.0[12]\.2026\b", t)) <= {"03.02.2026", "05.01.2026"}
