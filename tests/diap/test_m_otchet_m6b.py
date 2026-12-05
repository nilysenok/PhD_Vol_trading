"""M6b: правки отчёта владельцу по замечаниям круга 2 (`krugi/ch2_*.md`): у каждого замечания — тест, который его ловил бы, и, где есть
мутация, тест-мутация (подмена функции сборщика ломает то же утверждение). Синтетика во временной папке; ответы посчитаны руками."""
import json
import re
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import m_otchet as M  # noqa: E402
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_otchet_razbor as R  # noqa: E402
import m_otchet_slova as SL  # noqa: E402
from l9_format import Otkaz  # noqa: E402
from test_m_otchet_pomoshch import (ZAGOLOVOK, chitat, perezapisat_reestr, postroit, razdel, stroka, zapisat,  # noqa: E402
                                    zapisat_krug, zapisat_razvedku)

SHAPKA = ZAGOLOVOK + ["pustoj"]
SHAPKA2 = SHAPKA + ["sharpe_ew_2018_2021", "vhodov_vsego_2018_2021"]
S5_CEL = [1.0, 2.0, 1.0, 1.0, -2.0, 50.0]
S6_CEL = [2.0, 4.0, 3.0, 2.0, -5.0, 60.0]


def tab(diap, imya, zag, rows):
    zapisat(diap / "tables" / imya, zag, rows)


def _et(stroka_, s, znach, mera):
    return {"stroka": stroka_, "strategiya": s, **{p: str(z) for p, z in zip(C.POKAZ, znach)}, "mera": mera, "planka": "нет"}


V0 = {"S5": [0.95, 2.0, 1.0, 1.0, -2.0, 50.0], "S6": [2.0, 4.0, 3.0, 1.97, -5.0, 60.0]}  # меры стратегий 5,0 % и 1,5 %
V1 = {"S5": [-0.35, -0.35, 0.98, 0.73, -5.78, 47.0], "S6": [-0.34, -0.2, 3.37, 2.2, -11.55, 47.7]}  # меры 189,0 % и 131,0 %


def pishem_etalony(diap):
    """m_etalony.csv с мерой ПАРЫ (одно число на обе стратегии, как в настоящем файле), m_pustye_yachejki.csv и m_granicy_ryadom.csv."""
    zag = ["stroka", "strategiya"] + C.POKAZ + ["mera", "planka"]
    rows = [_et("V0 L7: окно включает год", s, V0[s], "0.05") for s in C.STRATEGII]
    rows += [_et("V1 L7: ступенчатый отбор", s, V1[s], "1.89") for s in C.STRATEGII]
    rows += [_et("E1 движок: окно до T (честный)", s, V1[s], "1.89") for s in C.STRATEGII]
    tab(diap, "m_etalony.csv", zag, rows)
    tab(diap, "m_pustye_yachejki.csv", ["strategiya"] + C.POKAZ,
        [{"strategiya": s, **{p: str(z) for p, z in zip(C.POKAZ, V1[s])}} for s in C.STRATEGII])
    tab(diap, "m_granicy_ryadom.csv", ["stroka", "strategiya"] + C.POKAZ + ["mera_strategii"],
        [{"stroka": "как в диссертации (окно включает год)", "strategiya": s, **{p: str(z) for p, z in zip(C.POKAZ, V0[s])},
          "mera_strategii": m} for s, m in (("S5", "0.05"), ("S6", "0.015"))])


def mera_s6_v_trekh_mestah(t):
    """Мера S6 «честный сейчас»: в таблице 2.1, в таблице 1 и (мера «как в диссертации») в разделе 6."""
    t21 = re.search(r"\| S6 \| окно строго до года \(честный сейчас\) \| [^|]+ \| ([^|]+) \|", t)[1].strip()
    t1 = [x for x in razdel(t, 1).splitlines() if x.startswith("| мера стратегии")][0].split("|")[7].strip()
    t6 = [x for x in razdel(t, 6).split("**S6**")[1].splitlines() if x.startswith("| как в диссертации")][0].split("|")[-2].strip()
    return t21, t1, t6


# ---------- п. 1: мера стратегии, а не пары ----------
def test_p1_mera_s6_v_2_1_ravna_mere_v_tablice_1_i_razdele_6(tmp_path):
    diap = postroit(tmp_path)
    pishem_etalony(diap)
    t = M.sobrat(diap)
    m21, m1, m6 = mera_s6_v_trekh_mestah(t)
    assert m21 == m1 == "131,0 %"  # просадка S6: |−11,55 − (−5)| / 5 = 1,31; мера ПАРЫ в файле — 189,0 % (просадка S5)
    assert m6 == "1,5 %" and "| S6 | окно включает год (как в диссертации) | 2,000 | 1,5 % |" in t
    # сообщение «всё сошлось» — служебное: в приложении (M8b), в основном отчёте только расхождение
    assert "Сверка: мера каждой стратегии в этой таблице, в таблице 1 и в разделе 6 равна (проверок: 4)." in M.sobrat_prilozhenie(diap)
    assert "Сверка: мера" not in t


def test_p1_mutaciya_mera_pary_vmesto_mery_strategii_lovitsya(tmp_path, monkeypatch):
    """С мерой пары (189,0 % у S6) то же утверждение падает, а сборщик возвращает код 1."""
    diap = postroit(tmp_path)
    pishem_etalony(diap)
    monkeypatch.setattr(R, "_mera_iz_pokazatelej", lambda ctx, s, pk: Decimal("1.89"))
    t = M.sobrat(diap)
    m21, m1, _ = mera_s6_v_trekh_mestah(t)
    assert m21 == "189,0 %" and m21 != m1  # утверждение «2.1 = таблица 1» нарушено
    assert "РАСХОЖДЕНИЕ меры стратегии" in t and M.main(["--diap", str(diap)]) == 1


# ---------- п. 3: число попыток ----------
def _chisla(g, nachalo):
    return [int(x) for x in re.findall(r"\d+", g.split(nachalo)[1].split(";")[0])]


def test_p3_znamenateli_soglasovany_mezhdu_punktami_glavnogo(tmp_path):
    """Честных попыток S5 = 1 (E1) + 3 = 4; в п. 7 знаменатель = 4 − 1 (E1 без таблицы) − 1 (пустой) = 2: арифметика видна в тексте."""
    g = razdel(M.sobrat(postroit(tmp_path, nechestnyh=2)), 0)
    assert "честных попыток на тестовом периоде 2022–2025: S5 — 4, S6 — 4" in g
    assert "S5 — 1 из 2 (из 4 честных попыток не вошли: строка круга 0 с честным окном — 1, пустых вариантов — 1)" in g
    assert "не вошли: 2 нечестные строки круга 0" in g and "по стратегиям с нечестными строками круга 0: S5 — 6, S6 — 6" in g


def test_p3_mutaciya_nechestnye_stroki_v_chestnye_lovitsya(tmp_path, monkeypatch):
    diap = postroit(tmp_path, nechestnyh=2)
    monkeypatch.setattr(C, "_da", lambda x: True)  # все строки реестра «честные»
    pop = C.popytki(C.Kontekst(diap))
    assert pop["chestnyh"]["S5"] == 6 != 4  # то же утверждение (4 честных) нарушено


# ---------- п. 4: общие параметры — отдельной строкой ----------
def test_p4_obshchie_parametry_otdelnymi_strokami_v_svodke_i_v_rychagah(tmp_path):
    diap = postroit(tmp_path)
    (diap / "kartochki").mkdir()
    (diap / "kartochki" / "K1_varianty.json").write_text(
        json.dumps({"varianty": {"02": {"pole": {"ob_ekt": "obshchie"}}, "01": {"pole": {}}, "03": {"pole": {"okno": "fiks_do_2021"}}}}),
        encoding="utf-8")
    (diap / "rychagi_vladelca.csv").write_text(  # M9b: правило отнесения (поле и значения), номеров в файле нет
        'rychag,pole,znacheniya,krome\n"рычаг А",(пусто),,\n"рычаг А2",ob_ekt,obshchie,\n"рычаг В",okno,fiks_do_2021,\n', encoding="utf-8")
    t = M.sobrat(diap)
    t4 = M.sobrat_prilozhenie(diap)  # строки по группам — в приложении, раздел П3
    # свои: № 01 (база: 130,0 % / 140,0 %) и пустой № 03; общие: № 02 (80,0 % / 105,0 %)
    assert "| 1: параметры у каждой бумаги — свои | 4 (2 + 2) | 130,0 % (№ 01) | 140,0 % (№ 01) | 140,0 % |" in t4
    assert "| 1: одни параметры на 17 бумаг | 2 (1 + 1) | 80,0 % (№ 02) | 105,0 % (№ 02) | 105,0 % |" in t4
    t5 = razdel(t, 5)
    svoi, obshchie = t5.split("**Общие параметры — одни на все 17 бумаг**")
    assert "| лучший с параметрами по каждой бумаге (все круги) |" in svoi and "| лучший с общими параметрами на 17 бумаг (все круги) |" in obshchie
    assert "| рычаг А | круг 1: 01 | это база |" in svoi and "| рычаг А2 | круг 1: 02 | 80,0 % (круг 1, № 02) |" in obshchie
    assert "рычаг А2 | круг 1: 02" not in svoi and "| рычаг В | круг 1: 03 |" in svoi and "рычаг В" not in obshchie


# ---------- п. 5: язык ----------
def test_p5_vnutrennie_imena_perevedeny_i_neizvestnoe_ne_pryachetsya():
    s = SL.perevod("новый рычаг: `vybor_ex = blok` и `vybor_sig = blok`, ансамбль 10")
    assert "vybor" not in s and "точки слоя исполнения и сигнала выбираются по среднему результату всех их конфигураций" in s
    assert "точка слоя исполнения выбирается по среднему результату всех её конфигураций на прошлом окне" in SL.perevod("`vybor_ex = blok`")
    assert "sostav" not in SL.perevod("`sostav = po_srednemu_setki_okna` + разные ряды")
    SL.PREDUPREZHDENIYA.clear()
    assert "`novoe_pole = 1`" in SL.perevod("вариант `novoe_pole = 1`") and SL.PREDUPREZHDENIYA == ["`novoe_pole = 1`"]


def test_p5_otchet_bez_vnutrennih_imen_terminy_i_fraza_pro_planku(tmp_path):
    k2 = [stroka(2, 214, s, [0.2 if s == "S5" else -0.1, 2.0, 1.0, 1.0, -2.0, 50.0], vhodov=50, gruppa="новый рычаг",
                 otlichie="`vybor_ex = blok`, ансамбль 10",
                 pustoj="нет", sharpe_ew_2018_2021="0.4", vhodov_vsego_2018_2021="30") for s in ("S5", "S6")]
    t = M.sobrat(postroit(tmp_path, krug2=k2))
    do_11 = t.split("## 11.")[0]
    assert not re.search(r"vybor_ex|_rm_type|consec_entry|ansambl|kriterij|sostav|okno =", do_11)
    for termin in ("**Слой исполнения** — 24 сочетания", "**Ансамбль по разным рядам**", "**Куст**"):
        assert termin in t.split("## 0.")[0]  # объяснены один раз, до разделов
    assert "точка слоя исполнения выбирается по среднему результату" in t
    # у S5 лучший Шарп 0,200 > 0, у S6 лучший −0,100 ≤ 0: фраза с числами из таблиц
    assert "планка 0 не взята: Шарп S6 не выше нуля (S5 — 0,200)" in razdel(t, 0)
    assert "У варианта без единой сделки мера ровно 100 %" in t and "обратное неверно" in t


def test_p5_okruglenie_odno_pravilo_ot_shesti_znakov():
    """1,072500 → 107,3 % (половина вверх от шести знаков таблицы), и 1,0724996 → тоже 107,3 %: сначала 6 знаков, потом 1."""
    assert F.pct(Decimal("1.072500")) == "107,3 %" and F.pct(Decimal("1.0724996")) == "107,3 %"
    assert F.pct(Decimal("1.0724994")) == "107,2 %" and F.pct("0.050000") == "5,0 %"


# ---------- п. 6: оговорки ----------
def test_p6_ogovorki_iz_dannyh_razvedka_i_ubytochnyj_s5(tmp_path):
    k2 = [stroka(2, 201, "S5", S5_CEL, vhodov=50, pustoj="нет", sharpe_ew_2018_2021="-0.107", vhodov_vsego_2018_2021="33"),
          stroka(2, 201, "S6", S6_CEL, vhodov=50, pustoj="нет", sharpe_ew_2018_2021="0.453", vhodov_vsego_2018_2021="36")]
    diap = postroit(tmp_path, krug2=k2)
    k2s = "Просмотрено 933 способа. Максимум 0,549 / 0,479, медиана 1,16 / 1,20, p = 0,97 / 0,98."
    zapisat_razvedku(diap, [
        {"krug": "2", "strategiya": "S5", "sposobov_prosmotreno": "933", "luchshij_sharp": "0.549", "mediana_maksimuma_pri_nule": "1.16",
         "p": "0.97", "frag": k2s},
        {"krug": "2", "strategiya": "S6", "sposobov_prosmotreno": "933", "luchshij_sharp": "0.479", "mediana_maksimuma_pri_nule": "1.20",
         "p": "0.98", "frag": k2s},
        {"krug": "1", "strategiya": "S5", "sposobov_prosmotreno": "659", "luchshij_sharp": "-0.19", "frag": "Из 659 методов лучший Шарп −0,19."}],
        tekst=k2s + " Из 659 методов лучший Шарп −0,19.\n")
    t = M.sobrat(diap)
    t8 = razdel(t, 8)
    assert "S5: просмотрено 933 способов, лучший Шарп 0,549; медиана максимума при нулевом истинном Шарпе 1,16, p = 0,97" in t8
    assert "допущено с не менее чем 17 входами: S5 — 1, S6 — 1" in t8
    assert "поэтому выбор по 2018–2021 — оценка ближе к честной, но не чистая" in t8
    assert "S5: выбранный вариант (круг 2, № 201) убыточен и на 2018–2021: Шарп −0,107 при 33 входах" in t8
    assert "S6: выбранный вариант" not in t8  # у S6 Шарп 2018–2021 выше нуля — этой оговорки нет
    assert "| Шарп 2018–2021 (годы подбора) | — | — | -" not in razdel(t, 1) and "−0,107" in razdel(t, 1)  # Шарп годов подбора рядом
    (diap / "razvedka_do_testa.csv").unlink()
    assert "ещё не посчитано (нет `razvedka_do_testa.csv`)" in razdel(M.sobrat(diap), 8)


# ---------- п. 7: масштаб ----------
def test_p7_masshtab_chislami(tmp_path):
    """S5: № 2 мера 80,0 % < 100 % (1 из 2 торгующих; № 3 пустой не считается); S6: лучший торгующий 105,0 % — не ближе пустого."""
    g = razdel(M.sobrat(postroit(tmp_path)), 0)
    assert ("S5: ближе к цели, чем вариант без сделок (мера ниже 100 %), 1 из 2 честных торгующих вариантов; лучший — круг 1, № 02, "
            "мера 80,0 %, экспозиция 0,90 % при цели 1,00 %") in g
    assert "S6: любой торгующий вариант не ближе к цели, чем вариант без сделок (мера не ниже 100 %; лучший — 105,0 %" in g


def test_p7_granica_ravno_100_ne_blizhe(tmp_path):
    """Торгующий вариант с мерой ровно 100,0 % (Шарп S6 = 0 при остальных у цели) не ближе пустого; 99,9999 % — ближе."""
    for sharpe, ozhid in ((0.0, "любой торгующий вариант не ближе"), (0.000002, "ближе к цели, чем вариант без сделок")):
        k2 = [stroka(2, 201, "S5", S5_CEL, vhodov=50, pustoj="нет"), stroka(2, 201, "S6", [sharpe, 4.0, 3.0, 2.0, -5.0, 60.0], vhodov=50, pustoj="нет")]
        k2 = [{**r, "sharpe_ew_2018_2021": "", "vhodov_vsego_2018_2021": ""} for r in k2]
        diap = postroit(tmp_path / str(sharpe), krug2=k2)
        # у круга 1 S6 нет мер ниже 100 %, поэтому S6-строка зависит только от варианта № 201
        s6 = [x for x in razdel(M.sobrat(diap), 0).splitlines() if x.strip().startswith("- S6:")][0]
        assert ozhid in s6, s6


# ---------- п. 8: пункты 1.4 и 1.5 блока ----------
def _tablicy_ustojchivosti(diap, se=0.35, q25=-0.5, q75=0.5):
    tab(diap, "m_ustojchivost_svodka.csv", ["strategiya", "komissiya", "spirmen", "mesto_luchshej_goda_v_proshlom",
                                            "mesto_vybrannoj_po_proshlomu_v_godu", "sovpadenie_desyatok", "sharp_vybrannoj_v_proshlom",
                                            "sharp_vybrannoj_v_godu", "sharp_luchshej_goda"],
        [{"strategiya": s, "komissiya": "0.004", "spirmen": sp, "mesto_luchshej_goda_v_proshlom": "0.57",
          "mesto_vybrannoj_po_proshlomu_v_godu": "0.29", "sovpadenie_desyatok": "0.0", "sharp_vybrannoj_v_proshlom": "0.59",
          "sharp_vybrannoj_v_godu": "-0.22", "sharp_luchshej_goda": "1.54"} for s, sp in (("S5", "0.341"), ("S6", "0.277"))])
    tab(diap, "m_ustojchivost_po_bumagam.csv", ["strategiya", "ticker", "god", "komissiya", "spirmen", "mesto_luchshej_goda_v_proshlom",
                                                "sovpadenie_desyatok"],
        [{"strategiya": s, "ticker": "AFLT", "god": g, "komissiya": "0.004", "spirmen": "0.3", "mesto_luchshej_goda_v_proshlom": "0.5",
          "sovpadenie_desyatok": "0"} for s in C.STRATEGII for g in (2022, 2023, 2024, 2025)])
    tab(diap, "m_sdelki_vyvod.csv", ["strategiya", "se_sharpe_goda_iid", "dolya_konf_menshe_5", "dolya_konf_menshe_20",
                                     "vhodov_desyatki_proshlogo_mediana", "se_sharpe_na_sdelku"],
        [{"strategiya": s, "se_sharpe_goda_iid": str(se), "dolya_konf_menshe_5": "0.3", "dolya_konf_menshe_20": "0.6",
          "vhodov_desyatki_proshlogo_mediana": "4", "se_sharpe_na_sdelku": "0.5"} for s in C.STRATEGII])
    tab(diap, "m_sdelki_konfiguracij.csv", ["strategiya", "ticker", "god", "komissiya", "dnej_okna", "okno_mediana", "god_mediana",
                                            "desyatka_proshlogo_vhodov_mediana"],
        [{"strategiya": s, "ticker": "AFLT", "god": g, "komissiya": "0.004", "dnej_okna": "1700", "okno_mediana": "10",
          "god_mediana": "1", "desyatka_proshlogo_vhodov_mediana": "3"} for s in C.STRATEGII for g in (2022,)])
    tab(diap, "m_nizhnyaya_granica.csv", ["strategiya", "pokazatel", "konfiguracij", "srednee", "mediana", "q05", "q25", "q75", "q95", "dolya_polozh"],
        [{"strategiya": s, "pokazatel": p, "konfiguracij": "1000", "srednee": "-0.5", "mediana": "-0.4", "q05": "-1", "q25": str(q25),
          "q75": str(q75), "q95": "0.1", "dolya_polozh": "0.1"} for s in C.STRATEGII for p in ("sharpe_ew", "dohodnost_pct")])
    tab(diap, "l7_svod.csv", ["variant", "strategiya", "period", "sdelok_vhodov"],
        [{"variant": v, "strategiya": "S5", "period": "P1", "sdelok_vhodov": n} for v, n in (("V0", "53"), ("V1", "52"))])


def test_p8_punkt_1_4_pryamoj_otvet_po_rangam_i_znacheniyam(tmp_path):
    diap = postroit(tmp_path)
    _tablicy_ustojchivosti(diap)
    t = razdel(M.sobrat(diap), 2)
    assert "Прямой ответ на пункт 1.4 блока" in t and "S5: связь рангов (Спирмен) 0,341" in t
    assert "по значениям параметров — не посчитано (таблицы `tables/m_sovpadenie_parametrov.csv` нет" in t
    assert "место выбранной по прошлому в ранжировании года" in t and "Шарп лучшей конфигурации года (задним числом)" in t
    assert "лет в среднем" not in t  # везде 4 — столбец не показывается
    tab(diap, "m_sovpadenie_parametrov.csv", ["strategiya", "sovpalo"], [{"strategiya": "S5", "sovpalo": "3.5"}])
    t = razdel(M.sobrat(diap), 2)
    assert "по значениям параметров — см. таблицу ниже." in t and "3,500" in t


def test_p8_punkt_1_5_vsego_sdelok_i_pravilo_hvataet(tmp_path):
    diap = postroit(tmp_path)
    _tablicy_ustojchivosti(diap, se=0.35)  # разброс q75 − q25 = 1,0 > 0,35: хватает
    t = razdel(M.sobrat(diap), 2)
    assert "напечатанный вариант (окно включает год) — 53" in t and "«честный сейчас» (ступенчатый отбор исходного кода) — 52" in t
    assert "база кругов (круг 1, № 01, движок) — 40" in t
    assert "S5: **хватает** — ошибка оценки Шарпа на окне 0,350 меньше межквартильного разброса" in t
    assert "не меньше межквартильного разброса Шарпа между конфигурациями (q75 − q25); иначе — «хватает»" in t  # правило записано
    _tablicy_ustojchivosti(diap, se=1.0)  # ошибка равна разбросу — «не хватает» (граница включительна)
    assert "S5: **не хватает** — ошибка оценки Шарпа на окне 1,000 не меньше" in razdel(M.sobrat(diap), 2)


@pytest.mark.parametrize("oshibka,razbros,slovo", [("0.5", "0.5", "не хватает"), ("0.4999", "0.5", "хватает"), ("0.5001", "0.5", "не хватает")])
def test_p8_hvataet_granica(oshibka, razbros, slovo):
    assert R.hvataet(Decimal(oshibka), Decimal(razbros)) == slovo  # мутация «>» вместо «>=» даёт «хватает» на первой строке


# ---------- п. 10: толкования Д-011 и веса ----------
def test_p10_tolkovaniya_d011_v_pravile_i_vesa_v_nesdelannom(tmp_path):
    diap = postroit(tmp_path)
    t = M.sobrat(diap)
    t3 = M.sobrat_prilozhenie(diap).split("## П2.")[0]  # дословные цитаты журнала — в приложении, раздел П1
    assert "> 1. Последний бар периода — цена первого бара следующего года." in t3 and "> 2. Порог голосования не меняется." in t3
    assert "> 4. Других схем весов не ввожу." in t3 and "Вопрос аналитика не цитируется" not in t3 and "Своя ошибка не цитируется" not in t3
    assert "цитаты журнала — в приложении (раздел П1)" in razdel(t, 3)
    t11 = razdel(t, 11)
    assert "Других схем весов не вводилось (толкование 4, Д-011)" in t11 and "от весов не зависят" in t11
    assert "не пробовались" not in t and "не опробован" not in t  # вес — факт: мера при равных весах, Шарп S5 при весах, обратных волатильности
    z = diap / "ZHURNAL.md"
    z.write_text(z.read_text(encoding="utf-8").replace("Порог голосования не меняется.", "Порог голосования МЕНЯЕТСЯ."), encoding="utf-8")
    assert "Порог голосования МЕНЯЕТСЯ." in M.sobrat_prilozhenie(diap)


# ---------- п. 11: сборщик ----------
def _pary_d010(diap, nomer_s6):
    tab(diap, "m_pary.csv", ["krug", "nomer_S5", "nomer_S6", "mera", "pravilo"],
        [{"krug": "1", "nomer_S5": "2", "nomer_S6": str(nomer_s6), "mera": "1.0", "pravilo": "Д-010"}])


def test_p11_rashozhdenie_daet_kod_1_i_stroku_v_stderr(tmp_path, capsys):
    diap = postroit(tmp_path)
    _pary_d010(diap, 2)
    assert M.main(["--diap", str(diap)]) == 0
    _pary_d010(diap, 3)  # пара с пустым S6 № 3 — не совпадает с пересчётом
    assert M.main(["--diap", str(diap)]) == 1
    assert "РАСХОЖДЕНИЕ в таблицах (код 1)" in capsys.readouterr().err
    assert (diap / "OTCHET_CHESTNYJ.md").is_file()  # отчёт записан, но код 1: владелец видит расхождение
    assert M.main(["--diap", str(diap), "--check"]) == 1


def test_p11_mutaciya_rashozhdenie_s_kodom_0_lovitsya(tmp_path, monkeypatch):
    diap = postroit(tmp_path)
    _pary_d010(diap, 3)
    assert M.main(["--diap", str(diap)]) == 1
    monkeypatch.setattr(M, "problemy", lambda tekst: [])  # мутация: расхождения не считаются
    assert M.main(["--diap", str(diap)]) == 0  # то же утверждение (код 1) нарушено — тест выше его ловит


def test_p11_propusk_nomera_kruga_otkaz(tmp_path):
    diap = postroit(tmp_path)
    zapisat_krug(diap, 3, [stroka(3, 301, s, S5_CEL if s == "S5" else S6_CEL, vhodov=50, pustoj="нет") for s in C.STRATEGII], SHAPKA)
    with pytest.raises(Otkaz, match="пропущен номер круга"):
        M.sobrat(diap)
    assert M.main(["--diap", str(diap)]) == 2


def test_p11_krug_tolko_v_reestre_ili_tolko_v_fajlah_otkaz(tmp_path):
    diap = postroit(tmp_path, krug2=[stroka(2, 201, s, S5_CEL if s == "S5" else S6_CEL, vhodov=50, pustoj="нет") for s in C.STRATEGII])
    (diap / "tables" / "m_krug2_varianty.csv").unlink()  # круг 2 остался в реестре, файла нет — молчаливая потеря
    with pytest.raises(Otkaz, match="не совпадают"):
        M.sobrat(diap)
    diap2 = postroit(tmp_path / "b", krug2=[stroka(2, 201, s, S5_CEL if s == "S5" else S6_CEL, vhodov=50, pustoj="нет") for s in C.STRATEGII])
    perezapisat_reestr_bez_kruga2(diap2)
    with pytest.raises(Otkaz, match="не совпадают"):
        M.sobrat(diap2)


def perezapisat_reestr_bez_kruga2(diap):
    f = diap / "reestr_popytok.csv"
    rows = [r for r in chitat(f) if r["krug"] != "2"]
    zapisat(f, list(rows[0]), rows)


def test_p11_chislo_popytok_kruga_iz_reestra_i_perekos_otkaz(tmp_path):
    diap = postroit(tmp_path)
    f = diap / "reestr_popytok.csv"
    rows = chitat(f)
    zapisat(f, list(rows[0]), rows[:-1])  # из реестра пропала строка круга 1 — число попыток круга не сходится с таблицей
    with pytest.raises(Otkaz, match="в реестре"):
        M.sobrat(diap)


def test_p11_podmena_stroki_tablicy_na_cel_otkaz(tmp_path):
    """Строка № 2 S5 подменена на «цель» (мера 0, хэш прежний), реестр не тронут: отказ, а не «0,0 % (№ 2)» в отчёте."""
    diap = postroit(tmp_path)
    f = diap / "tables" / "m_krug1_varianty.csv"
    rows = chitat(f)
    i = next(k for k, r in enumerate(rows) if r["strategiya"] == "S5" and r["nomer"] == "2")
    rows[i] = stroka(1, 2, "S5", S5_CEL, vhodov=41)
    zapisat(f, SHAPKA, rows)
    with pytest.raises(Otkaz, match="не равна строке реестра"):
        M.sobrat(diap)
    perezapisat_reestr(diap)  # честная перезапись реестра из таблиц — отчёт собирается
    assert "S5 — круг 1, № 02" in razdel(M.sobrat(diap), 0)


def test_p11_podmena_heshha_otkaz(tmp_path):
    diap = postroit(tmp_path)
    f = diap / "tables" / "m_krug1_varianty.csv"
    rows = chitat(f)
    rows[0]["hash"] = "podmena"
    zapisat(f, SHAPKA, rows)
    with pytest.raises(Otkaz, match="нет в реестре попыток"):
        M.sobrat(diap)


def test_p11_novyj_krug_3_poyavlyaetsya_v_svodke_i_sverka_ego_pary(tmp_path):
    """Круг 3 (номера 301+) идёт в сводку кругов, в число попыток и в сверку `m_pary.csv`; строки Д-010 для него нет — явная строка."""
    diap = postroit(tmp_path, krug2=[stroka(2, 201, s, S5_CEL if s == "S5" else S6_CEL, vhodov=50, pustoj="нет") for s in C.STRATEGII])
    zapisat_krug(diap, 3, [stroka(3, 301, s, S5_CEL if s == "S5" else S6_CEL, vhodov=50, pustoj="нет") for s in C.STRATEGII], SHAPKA)
    t4 = razdel(M.sobrat(diap), 4)
    assert re.search(r"^\| 3 \| 2 \(1 \+ 1\) \|", t4, re.M)
    tab(diap, "m_pary.csv", ["krug", "nomer_S5", "nomer_S6", "mera", "pravilo"],
        [{"krug": "1", "nomer_S5": "2", "nomer_S6": "2", "mera": "1.05", "pravilo": "Д-010"}])
    assert "Круг 3: в `m_pary.csv` строки по правилу Д-010 нет — сверка ещё не посчитано" in razdel(M.sobrat(diap), 4)
