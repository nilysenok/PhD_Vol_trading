"""M10b: полнота отчёта владельцу по замечаниям аналитика `krugi/ch4_polnota.md`: у каждой правки — тест; где есть мутация — подмена функции
сборщика ломает то же утверждение (проверка `pytest.raises(AssertionError)` на подложенной ошибке). Синтетика во временной папке, ответы
посчитаны руками; настоящие таблицы — только чтение; номера вариантов в синтетике не совпадают с номерами настоящих лучших и выбранных."""
import json
import re
import statistics
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import l9_glavnoe as LG  # noqa: E402
import l9_stavka as LS  # noqa: E402
import m_itog_fakty as K  # noqa: E402
import m_itog_podhod as PH  # noqa: E402
import m_otchet as M  # noqa: E402
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_pravila as PV  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
import m_otchet_prilozhenie as PR  # noqa: E402
import m_otchet_rychagi_tablica as RT  # noqa: E402
import m_otchet_sdelki as SD  # noqa: E402
import m_otchet_slova as SL  # noqa: E402
import m_otchet_sovpadenie as SV  # noqa: E402
import m_otchet_stolbcy as ST  # noqa: E402
from test_m_itog import S5_OK, S6_OK, para_p0, tab, tablicy_m7, v2  # noqa: E402
from test_m_otchet_m6b import _tablicy_ustojchivosti  # noqa: E402
from test_m_otchet_m9b import diap_krugi  # noqa: E402
from test_m_otchet_pomoshch import postroit, razdel, zapisat  # noqa: E402

REAL = Path(__file__).resolve().parents[2] / "docs/plany/diap"


# ---------- п. 12: остановка при 3 из 3 и «круги продолжаются» при 2 из 3 (на двух разных парах) ----------
def proverit_sostoyanie(diap, k, ostanovka):
    """Состояние первой строки итога и основного отчёта, блок «Сколько сделано» и счёт k из 3 — по таблицам, не по номерам вариантов."""
    ctx = C.Kontekst(diap)
    i, t = M.sobrat_itog(diap), M.sobrat(diap)
    g = razdel(t, 0)
    stroka_i, stroka_t = i.split("\n")[2], g.split("\n")[2]
    if ostanovka:
        assert stroka_i == K.OSTANOVKA and stroka_t == "1. " + K.OSTANOVKA
        assert K.OSTANOVKA == "Остановка по правилу владельца: три круга подряд без улучшения меры. Цель не достигнута."
    else:
        assert stroka_i.endswith("Круги продолжаются.") and stroka_t.endswith("Круги продолжаются.")
        assert "Остановка по правилу владельца" not in i and "Остановка по правилу владельца" not in g
    assert f"кругов подряд без улучшения — {k} из 3" in PH.skolko_sdelano(ctx)
    for chast in ("Кругов:", "честных попыток S5", "различных по результату", "повторов результата", "пустых (без единого входа)",
                  "мера пары по кругам (лучшая в круге)"):
        assert chast in g and chast in i
    assert "## Сколько сделано" in i and "9. **Сколько сделано:**" in g


SOSTOYANIYA = [([-0.09, -0.08], 2, False), ([-0.09, -0.08, -0.07], 3, True),   # пара 1: меры 1,045 / 1,04 / 1,035 — снижение 0,005 < 0,01
               ([0.9, 0.9, 0.9], 2, False), ([0.9, 0.9, 0.9, 0.9], 3, True)]   # пара 2: круг 2 улучшает (1,05 → 1,025), дальше стоим


@pytest.mark.parametrize("x_po_krugam,k,ostanovka", SOSTOYANIYA)
def test_p12_dva_sostoyaniya_pervoj_stroki_na_dvuh_param(tmp_path, x_po_krugam, k, ostanovka):
    proverit_sostoyanie(diap_krugi(tmp_path, x_po_krugam), k, ostanovka)


def test_p12_mutaciya_ostanovka_pri_2_iz_3_lovitsya(tmp_path, monkeypatch):
    diap = diap_krugi(tmp_path, [-0.09, -0.08])
    proverit_sostoyanie(diap, 2, False)
    monkeypatch.setattr(P, "KRUGOV_BEZ_UL", 2)  # подложенная ошибка: порог остановки — два круга
    with pytest.raises(AssertionError):
        proverit_sostoyanie(diap, 2, False)


def test_p12_mutaciya_ostanovka_ne_ob_yavlena_pri_3_iz_3_lovitsya(tmp_path, monkeypatch):
    diap = diap_krugi(tmp_path, [-0.09, -0.08, -0.07])
    proverit_sostoyanie(diap, 3, True)
    monkeypatch.setattr(P, "KRUGOV_BEZ_UL", 4)  # подложенная ошибка: порог — четыре круга
    with pytest.raises(AssertionError):
        proverit_sostoyanie(diap, 3, True)


# ---------- п. 1: ответ на п. 1.5 — по числу сделок, не по ошибке оценки ----------
def diap_p15(tmp_path, vhodov, spirmen, se=0.35):
    diap = postroit(tmp_path)
    _tablicy_ustojchivosti(diap, se=se)
    tab(diap, "m_sdelki_vyvod.csv", ["strategiya", "se_sharpe_goda_iid", "dolya_konf_menshe_5", "dolya_konf_menshe_20",
                                     "vhodov_desyatki_proshlogo_mediana", "se_sharpe_na_sdelku"],
        [{"strategiya": s, "se_sharpe_goda_iid": str(se), "dolya_konf_menshe_5": "0.3", "dolya_konf_menshe_20": "0.6",
          "vhodov_desyatki_proshlogo_mediana": str(vhodov), "se_sharpe_na_sdelku": "0.5"} for s in C.STRATEGII])
    tab(diap, "m_ustojchivost_svodka.csv", ["strategiya", "komissiya", "spirmen", "mesto_luchshej_goda_v_proshlom",
                                            "mesto_vybrannoj_po_proshlomu_v_godu", "sovpadenie_desyatok", "sharp_vybrannoj_v_proshlom",
                                            "sharp_vybrannoj_v_godu", "sharp_luchshej_goda"],
        [{"strategiya": s, "komissiya": "0.004", "spirmen": str(spirmen), "mesto_luchshej_goda_v_proshlom": "0.57",
          "mesto_vybrannoj_po_proshlomu_v_godu": "0.29", "sovpadenie_desyatok": "0.0", "sharp_vybrannoj_v_proshlom": "0.59",
          "sharp_vybrannoj_v_godu": "-0.22", "sharp_luchshej_goda": "1.54"} for s in C.STRATEGII])
    return diap


def otvet_p15(diap):
    return SD.otvet_strokoj(C.Kontekst(diap))


@pytest.mark.parametrize("vhodov,spirmen,slovo", [(4, 0.9, "мало"), (9.9, 0.9, "мало"), (10, 0.49, "хватает по числу входов, но связь слабая"),
                                                  (10, 0.5, "хватает"), (25, 0.8, "хватает")])
def test_p15_otvet_po_chislu_vhodov_granicy(tmp_path, vhodov, spirmen, slovo):
    """Известные ответы: меньше 10 входов — «мало» при любой связи; от 10 — по Спирмену при исходной комиссии, граница 0,5 включена в «хватает»."""
    assert f"S5: **{slovo}**" in otvet_p15(diap_p15(tmp_path, vhodov, spirmen)) and f"S6: **{slovo}**" in otvet_p15(diap_p15(tmp_path / "b", vhodov, spirmen))


def test_p15_oshibka_ocenki_na_otvet_ne_vliyaet(tmp_path):
    a, b = otvet_p15(diap_p15(tmp_path / "a", 4, 0.9, se=0.05)), otvet_p15(diap_p15(tmp_path / "b", 4, 0.9, se=0.9))
    assert a == b and "S5: **мало**" in a


def test_p15_mutaciya_otvet_ne_iz_chisla_sdelok_lovitsya(tmp_path, monkeypatch):
    diap = diap_p15(tmp_path, 4, 0.9, se=0.9)
    assert "S5: **мало**" in otvet_p15(diap)
    ish = SD.fakty
    monkeypatch.setattr(SD, "slovo", lambda v, sp: SD.SLABO if sp < 0.5 else SD.HVATAET)  # ошибка 1: число входов не учтено
    with pytest.raises(AssertionError):
        assert "S5: **мало**" in otvet_p15(diap)
    monkeypatch.undo()
    monkeypatch.setattr(SD, "fakty", lambda ctx, s: {**ish(ctx, s), "desyatka": C.D("90")})  # ошибка 2: вместо числа входов — ошибка оценки ×100
    with pytest.raises(AssertionError):
        assert "S5: **мало**" in otvet_p15(diap)


def test_p15_vsego_sdelok_i_pravilo_zapisano_v_otchete(tmp_path):
    t2 = razdel(M.sobrat(diap_p15(tmp_path, 4, 0.9)), 2)
    assert "**Правило вывода (записано здесь, слово выводит код):**" in t2 and "в правило не входит" in t2
    assert "Прямой ответ на пункт 1.5 блока" in t2 and "порог 10" in t2


# ---------- п. 2: рычаги — в одиночку / в сочетаниях / против той же сборки без рычага ----------
def diap_rychagi(tmp_path):
    """Круг 1: № 01 база, № 02 «критерий» (в одиночку), № 03 пустой; круг 2: № 201 = критерий + ряды позиций (сочетание). S5: № 02 — 80,0 %,
    № 201 — 70,0 %; S6: № 02 — 105,0 %, № 201 — 85,0 %; база 130,0 % и 140,0 %."""
    diap = postroit(tmp_path, krug2=[v2(201, "S5", S5_OK), v2(201, "S6", S6_OK)])
    (diap / "kartochki").mkdir()
    kriterij = {"kriterij": "dohodnost_k_prosadke"}
    (diap / "kartochki" / "K1_varianty.json").write_text(json.dumps({"varianty": {
        "01": {"pole": {}}, "02": {"pole": kriterij}, "03": {"pole": {"okno": "fiks_do_2021"}}}}), encoding="utf-8")
    (diap / "kartochki" / "K2_varianty.json").write_text(json.dumps({"varianty": {
        "201": {"pole": {**kriterij, "ansambl_po_raznym_ryadam": True}}}}), encoding="utf-8")
    (diap / "rychagi_vladelca.csv").write_text(
        'rychag,pole,znacheniya,krome\n"критерий",kriterij,dohodnost_k_prosadke,\n"ряды позиций",ansambl_po_raznym_ryadam,true,\n', encoding="utf-8")
    return diap


def stroka_lychaga(t5, imya):
    return next(x for x in t5.splitlines() if x.startswith(f"| {imya} |"))


def proverit_rychagi(diap):
    t5 = razdel(M.sobrat(diap), 5)
    krit, ryady = stroka_lychaga(t5, "критерий"), stroka_lychaga(t5, "ряды позиций")
    # в одиночку (круг 1, № 02) против базы; в сочетаниях — лучший № 201 круга 2; для обеих стратегий
    assert "| № 02: 80,0 %, Шарп 0,200; лучше базы (130,0 %) | лучший № 201 (круг 2): 70,0 % |" in krit
    assert "| № 02: 105,0 %, Шарп −0,100; лучше базы (140,0 %) | лучший № 201 (круг 2): 85,0 % |" in krit
    # рычаг, у которого есть только сочетание: результат сочетания ему в одиночку не приписывается
    assert ryady.count("в одиночку не считался (в круге 1 такого варианта нет)") == 2
    assert "лучший № 201 (круг 2): 70,0 %" in ryady and "лучший № 201 (круг 2): 85,0 %" in ryady
    assert "улучшил" not in t5.lower()  # слово «улучшил» рычагу не приписывается


def test_p2_rychag_v_odinochku_v_sochetaniyah_i_protiv_sborki_bez_rychaga(tmp_path):
    proverit_rychagi(diap_rychagi(tmp_path))


def test_p2_mutaciya_rychagu_pripisan_rezultat_sochetaniya_lovitsya(tmp_path, monkeypatch):
    diap = diap_rychagi(tmp_path)
    proverit_rychagi(diap)
    ish = RT.v_odinochku
    monkeypatch.setattr(RT, "v_odinochku", lambda vs, varianty, s: ish(vs, [{**v, "krug": 1} for v in varianty], s))  # круги 2+ как «одиночка»
    with pytest.raises(AssertionError):
        proverit_rychagi(diap)


def test_p2_kriterii_otbora_po_stroke_i_obshchie_parametry_otdelnoj_strokoj():
    ctx = C.Kontekst()
    t5 = razdel(M.sobrat(), 5)
    imena = [r["imya"] for r in __import__("m_otchet_rychagi").rychagi(ctx)]
    for kriterij in ("Шарп (критерий базы)", "доходность", "доходность к просадке", "доля прибыльных лет", "доля прибыльных бумаг"):
        assert f"критерий отбора: {kriterij}" in imena
        assert any(x.startswith(f"| критерий отбора: {kriterij} |") for x in t5.splitlines())
    assert "**Общие параметры — отдельной строкой**" in t5 and "**Общие параметры — одни на все 17 бумаг**" in t5


# ---------- п. 7: п. 1.4 по значениям параметров ----------
SVODKA_ZAG = ["strategiya", "komissiya", "parametr", "znachenij_v_setke", "uporyadochen", "par", "sovpalo", "dolya_sovpadenij",
              "dolya_pri_sluchajnom_vybore", "mediana_rasstoyaniya_shagov", "pometka"]


def svodka(diap, komissii=("0.0005", "0.004"), doli=(0.2, 0.4, 0.9)):
    rows = [{"strategiya": s, "komissiya": k, "parametr": f"ex.p{i}", "znachenij_v_setke": "3", "uporyadochen": "да", "par": "68", "sovpalo": "20",
             "dolya_sovpadenij": d, "dolya_pri_sluchajnom_vybore": "0.5", "mediana_rasstoyaniya_shagov": float(i + 1), "pometka": "только диагностика"}
            for s in C.STRATEGII for k in komissii for i, d in enumerate(doli)]
    tab(diap, "m_sovpadenie_parametrov_svodka.csv", SVODKA_ZAG, rows)
    tab(diap, "m_sovpadenie_parametrov.csv", ["strategiya", "ticker", "god", "komissiya", "parametr", "sovpalo"],
        [{"strategiya": "S5", "ticker": "AFLT", "god": "2022", "komissiya": "0.004", "parametr": "ex.p0", "sovpalo": "да"}])


def stroki_tablicy(tekst, nachalo):
    """Строки сводки п. 1.4 (между «Прямым ответом на пункт 1.4» и подразделом 2.5), начинающиеся с `nachalo`."""
    blok = tekst.split("**Прямой ответ на пункт 1.4 блока**")[1].split("### 2.5")[0]
    return [x for x in blok.splitlines() if x.startswith(nachalo)]


def proverit_svodku(diap):
    t = razdel(M.sobrat(diap), 2)
    # S5, комиссия отбора 0,40 %: медиана долей (0,2; 0,4; 0,9) — 40,0 %, наименьшая 20,0 %, наибольшая 90,0 %; случайно 50,0 %; медиана расстояний 2,00
    assert "| S5 | 0,40 % | 3 | 40,0 % (20,0 % — 90,0 %) | 50,0 % | 2,00 |" in t
    assert 1 <= len(stroki_tablicy(t, "| S5 | ") + stroki_tablicy(t, "| S6 | ")) <= SV.MAX_STROK
    return t


def test_p7_svodka_v_osnovnom_do_8_strok_polnaya_v_prilozhenii(tmp_path):
    diap = postroit(tmp_path)
    _tablicy_ustojchivosti(diap)
    svodka(diap, komissii=("0.0005", "0.001", "0.004"))  # три комиссии: в основном — исходная (0,40 %) и наименьшая (0,05 %)
    t = proverit_svodku(diap)
    assert "| S5 | 0,05 % |" in t and "| S5 | 0,10 % |" not in t
    pril = M.sobrat_prilozhenie(diap)
    assert pril.count("| S5 | 0,10 % |") >= 3 and "m_sovpadenie_parametrov.csv" in pril and "| AFLT |" in pril  # сводка целиком и полная таблица


def test_p7_mutaciya_srednee_vmesto_mediany_lovitsya(tmp_path, monkeypatch):
    diap = postroit(tmp_path)
    _tablicy_ustojchivosti(diap)
    svodka(diap)
    proverit_svodku(diap)
    monkeypatch.setattr(SV.statistics, "median", statistics.mean)  # среднее долей (0,2; 0,4; 0,9) = 50,0 %
    with pytest.raises(AssertionError):
        proverit_svodku(diap)


def test_p7_net_tablic_i_neizvestnye_imena_stolbcov(tmp_path):
    diap = postroit(tmp_path)
    _tablicy_ustojchivosti(diap)
    assert "по значениям параметров — ещё не посчитано" in razdel(M.sobrat(diap), 2)
    tab(diap, "m_sovpadenie_parametrov_svodka.csv", ["strategiya", "novyj_stolbec", "dolya_sovpadenij"],
        [{"strategiya": "S5", "novyj_stolbec": "x", "dolya_sovpadenij": "0.3"} for _ in range(10)])
    t = razdel(M.sobrat(diap), 2)  # читается по заголовку: неизвестное имя показано как есть, предупреждение — в списке
    assert "novyj_stolbec" in t and "`novyj_stolbec`" in SL.PREDUPREZHDENIYA and "Показаны первые 8 строк сводки из 10" in t
    assert len(stroki_tablicy(t, "| S5 | x |")) == 8


def test_p7_real_svodka_ne_bolshe_8_strok_a_polnaya_v_prilozhenii():
    ctx = C.Kontekst()
    if ctx.csv(SV.SVODKA) is None:
        pytest.skip("таблицы M10a ещё нет: сборщик покажет «ещё не посчитано» (проверено в тесте выше)")
    t = razdel(M.sobrat(), 2)
    assert 1 <= len(stroki_tablicy(t, "| S5 | ") + stroki_tablicy(t, "| S6 | ")) <= SV.MAX_STROK
    assert "Доля совпадений" in M.sobrat_prilozhenie() and "Комиссия отбора" in M.sobrat_prilozhenie()


# ---------- п. 8: три вопроса владельца и OTCHET_A.md ----------
def diap_tri_voprosa(tmp_path, stavka_28="20.00"):
    diap = postroit(tmp_path)
    tab(diap, "l6_svod.csv", ["strategiya", "pokazatel", "period", "vosproizvedeno", "napechatano", "resheno_vladelcem"],
        [{"strategiya": "S5", "pokazatel": "sdelok_v_god", "period": "P1", "vosproizvedeno": "0.741364", "napechatano": "0.7",
          "resheno_vladelcem": "расчётное принято владельцем 04.12.2026; правка текста: печатать 0,74"}])
    tab(diap, "l7_svod.csv", ["variant", "strategiya", "period", "sharpe_ew", "sharpe_ew_ryad_dissertacii"],
        [{"variant": v, "strategiya": s, "period": "P1", "sharpe_ew": a, "sharpe_ew_ryad_dissertacii": b}
         for v, s, a, b in (("V0", "S5", "1.225152", "1.215528"), ("V0", "S6", "2.062803", "2.057072"),
                            ("V1", "S5", "-0.350453", "-0.354444"), ("V1", "S6", "-0.343999", "-0.350764"))])
    (diap / "stavka_klyuchevaya.csv").write_text(
        f"data_vstupleniya,stavka_pct,istochnik\n2022-02-14,9.50,x\n2022-02-28,{stavka_28},y\n", encoding="utf-8")
    (diap / "issledovaniya").mkdir()
    (diap / "issledovaniya" / "2026-12-04_klyuchevaya_stavka_fevral_2022.csv").write_text(
        "data_vstupleniya,stavka_pct,data_resheniya,source_url,accessed\n2022-02-14,9.50,2022-02-11,https://a,2026-12-04\n"
        "2022-02-28,20.00,2022-02-28,https://b,2026-12-04\n", encoding="utf-8")
    return diap


def test_p8_tri_voprosa_s_chislami_iz_tablic(tmp_path):
    t = razdel(M.sobrat(diap_tri_voprosa(tmp_path)), 12)
    assert "решение владельца 04.12.2026: верным считается расчётное 0,74 (напечатано 0.7)" in t and "OTCHET_A.md" in t
    assert "решение владельца 04.12.2026: основной ряд — ключевая ставка по датам вступления в силу" in t
    assert "S5 воспроизведение печати: 1,225 при ключевой по датам вступления, 1,216 при ряде диссертации" in t
    assert "S6 «честный сейчас»: −0,344 при ключевой по датам вступления, −0,351 при ряде диссертации" in t
    assert "подтверждено по первоисточнику (cbr.ru): 9,5 % с 14.02.2022 (решение 11.02.2022): основной ряд совпал с первоисточником" in t
    assert "20,0 % с 28.02.2022 (решение 28.02.2022): основной ряд совпал с первоисточником" in t


def test_p8_mutaciya_stavka_ne_sovpala_s_pervoistochnikom_kod_1(tmp_path, capsys):
    diap = diap_tri_voprosa(tmp_path, stavka_28="21.00")
    assert "РАСХОЖДЕНИЕ с основным рядом" in razdel(M.sobrat(diap), 12)
    assert M.main(["--diap", str(diap)]) == 1 and "РАСХОЖДЕНИЕ" in capsys.readouterr().err


def test_p8_net_faila_stavki_eshche_ne_poschitano(tmp_path):
    t = razdel(M.sobrat(postroit(tmp_path)), 12)
    assert "ещё не посчитано" in t and "Сделок в год S5 — ещё не посчитано" in t


def test_p8_otchet_a_reshenie_vladeltsa_i_podpis_shaga():
    # в OTCHET_A.md даты — словами (правило его проверки: «цифра.цифра» вне раздела 11 нет), поэтому «4 декабря 2026», не «04.12.2026»
    assert LG._itog_resheniya({"resheno_vladelcem": "расчётное принято владельцем 04.12.2026; правка текста: печатать 0,74"}) == \
        "Решение владельца 4 декабря 2026: расчётное принято; правка текста: печатать 0,74 (раздел 3)."
    assert LG._itog_resheniya({}) == "Предложение — раздел 3."  # решения нет — остаётся предложением
    otchet = (REAL / "OTCHET_A.md").read_text(encoding="utf-8")
    assert "Решение владельца 4 декабря 2026: расчётное принято" in otchet and "Предложение — раздел 3" not in otchet.split("## 1.")[0]
    assert re.search(r"\| 28 февраля 2022 \| 20 % \| ряд владельца, [^|]*; подтверждено по первоисточнику \(cbr\.ru\), решение 28 февраля 2022: https://", otchet)


def test_p8_podpis_shaga_podtverzhdeno_ili_ne_sovpalo(tmp_path, monkeypatch):
    f = tmp_path / "pervoistochnik.csv"
    f.write_text("data_vstupleniya,stavka_pct,data_resheniya,source_url,accessed\n2022-02-28,20.00,2022-02-28,https://b ; https://c,2026-12-04\n",
                 encoding="utf-8")
    monkeypatch.setattr(LS, "PODTVERZHDENIYA", f)
    r = {"data_vstupleniya": "2022-02-28", "stavka_pct": "20.00", "istochnik": "ряд владельца, fastbt/rates/key_rate_cbr_vladelec.csv"}
    assert LS.ist_shaga(r).endswith("; подтверждено по первоисточнику (cbr.ru), решение 28 февраля 2022: https://b")
    assert "ряд владельца и первоисточник не совпали" in LS.ist_shaga({**r, "stavka_pct": "21.00"})
    assert "подтверждено" not in LS.ist_shaga({**r, "data_vstupleniya": "2022-03-01"})
    monkeypatch.setattr(LS, "PODTVERZHDENIYA", tmp_path / "net.csv")
    assert "подтверждено" not in LS.ist_shaga(r)


# ---------- п. 9: приложение П1 цитирует Д-012…Д-015 ----------
ZHURNAL_D012 = """
## Д-012 · 05.12.2026 — итог круга 3
- Дополнение к отчётности (не меняет правило остановки): рядом с лучшей мерой — лучшая мера среди вариантов с экспозицией не меньше половины цели.
- Другое не цитируется.
- Счёт остановки: кругов подряд без улучшения — 0 из 3.
"""


def test_p9_pril_p1_citaty_d012_d015_i_hesh_tolko_citirovannogo(tmp_path):
    diap = postroit(tmp_path)
    z = diap / "ZHURNAL.md"
    z.write_text(z.read_text(encoding="utf-8") + ZHURNAL_D012, encoding="utf-8")
    p1 = M.sobrat_prilozhenie(diap).split("## П1.")[1].split("## П2.")[0]
    assert "> Дополнение к отчётности (не меняет правило остановки): рядом с лучшей мерой" in p1
    assert "> Счёт остановки: кругов подряд без улучшения — 0 из 3." in p1 and "Другое не цитируется" not in p1
    assert "Пункт записи Д-013 в журнале не найден" in p1  # чего нет в журнале — не прячется
    h = PR.hesh_zhurnala(C.Kontekst(diap))
    z.write_text(z.read_text(encoding="utf-8").replace("Другое не цитируется.", "Другое изменено."), encoding="utf-8")
    assert PR.hesh_zhurnala(C.Kontekst(diap)) == h  # не процитированное хэш не меняет
    z.write_text(z.read_text(encoding="utf-8").replace("0 из 3", "1 из 3"), encoding="utf-8")
    assert PR.hesh_zhurnala(C.Kontekst(diap)) != h  # процитированное — меняет


def test_p9_real_pril_p1_ne_teryaet_zapisej():
    p1 = M.sobrat_prilozhenie().split("## П1.")[1].split("## П2.")[0]
    for zapis in ("Д-012", "Д-013", "Д-014", "Д-015"):
        assert f"*{zapis} — " in p1
    assert "не найден" not in p1


# ---------- п. 10: «Правила прежние» ----------
def test_p10_daty_posle_granicy_schitayutsya_po_tablicam(tmp_path):
    diap = postroit(tmp_path)
    (diap / "tables" / "a.csv").write_text("d\n2026-02-03\n2025-12-30\n", encoding="utf-8")
    assert PV._daty_v_tablicah(C.Kontekst(diap))[2] == 0
    (diap / "tables" / "b.csv").write_text("d\n2026-03-05\n", encoding="utf-8")
    assert PV._daty_v_tablicah(C.Kontekst(diap)) == ("2026-03-05", "b.csv", 1)
    assert "файлов с датой позже границы: 1" in razdel(M.sobrat(diap), 13)


def test_p10_mutaciya_granica_sdvinuta_lovitsya(tmp_path, monkeypatch):
    diap = postroit(tmp_path)
    (diap / "tables" / "b.csv").write_text("d\n2026-03-05\n", encoding="utf-8")
    assert "файлов с датой позже границы: 1" in razdel(M.sobrat(diap), 13)
    monkeypatch.setattr(PV, "GRANITSA", "2027-01-01")  # подложенная ошибка: граница сдвинута
    with pytest.raises(AssertionError):
        assert "файлов с датой позже границы: 1" in razdel(M.sobrat(diap), 13)


def test_p10_real_pravila_prezhnie_fakty_i_komandy():
    t13 = razdel(M.sobrat(), 13)
    assert "файлов с датой позже границы: 0" in t13 and "файлов отбора среди них нет" in t13
    assert "python3 scripts/diap/m_proverka.py --shagi даты" in t13 and "git log --oneline gl3-v-diap..gl3-v" in t13
    assert "02.03.2026 — 10.11.2026 не открывалась" in t13 and "Подходы B, C, D не запускались" in t13
    assert "в листе M9a шесть тестов удалённого поведения переписаны под новое" in t13 and "было " in t13 and "стало " in t13
    imena, otbor = PV._kto_chitaet_hvost(C.Kontekst())
    assert imena and not otbor  # хвост читает отчёт и лист устойчивости, не отбор


# ---------- п. 13: предупреждения о внутренних именах — словами ----------
def test_p13_imena_stolbcov_razvedki_perevedeny_slovami():
    SL.PREDUPREZHDENIYA.clear()
    for imya in ("sharpe_po_godam_2018_2021", "sharpe_bez_luchshej_bumagi_2018_2021", "variant"):
        assert ST.zagolovok(imya) != imya and not re.search(r"[a-z_]{6,}", ST.zagolovok(imya))
    assert SL.PREDUPREZHDENIYA == []
    ST.zagolovok("sovsem_novoe_imya")
    assert SL.PREDUPREZHDENIYA == ["`sovsem_novoe_imya`"]
    SL.PREDUPREZHDENIYA.clear()


def test_p13_real_sborka_bez_preduprezhdenij():
    M.sobrat_vse()
    assert SL.PREDUPREZHDENIYA == [], SL.PREDUPREZHDENIYA


# ---------- пп. 3–6: подход A, устойчивость с минимумом, два смысла «потолка», вывод раздела 2.1 ----------
def test_p3_p5_real_blok_podhoda_a_bez_reshenij_za_vladeltsa():
    t, i = M.sobrat(), M.sobrat_itog()
    assert "## Что следует для подхода A" in i and "Что следует для подхода A" in razdel(t, 0)
    g = razdel(t, 0)
    for metka in ("(а) ", "(б) ", "(в) ", "(г) ", "(д) "):
        assert metka in g and metka in i
    assert "«Верхняя граница задним числом»" in g and "«Получено подбором на тех же годах»" in g and "решений за владельца нет" in g
    assert not re.search(r"рекоменду|следует отказаться|предлагаем|надо (отказаться|прекратить)", g + i)


def test_p4_ustojchivost_s_minimumom_i_sharpe_na_godah_podbora(tmp_path):
    diap = para_p0(tmp_path)
    tablicy_m7(diap)
    i = M.sobrat_itog(diap)
    # синтетика: торговали A (0,1) и B (−0,1) — минимум Шарпа без одной бумаги у B; C и D не торговали и в счёт не идут
    assert "без одной торговавшей бумаги выше нуля у 1 из 2 (Шарп от −0,100 до 0,100, минимум — без B)" in i
    real = M.sobrat_itog()  # настоящие таблицы: минимум и Шарп лучшего по мере на 2018–2021 с выводом «выбран бы / не был бы выбран»
    assert re.search(r"минимум — без [A-Z]+\)?", real) and "Шарп на 2018–2021" in real
    assert "по годам до теста этот вариант не был бы выбран" in real or "по годам до теста этот вариант был бы выбран" in real


def test_p6_vyvod_razdela_2_1_kodom_iz_chisel_tablicy():
    t21 = razdel(M.sobrat(), 2).split("### 2.2")[0]
    assert "**Вывод:**" in t21 and "цель воспроизводится только при окне, включающем оцениваемый год" in t21
    assert re.search(r"мера \d+,\d %", t21)
