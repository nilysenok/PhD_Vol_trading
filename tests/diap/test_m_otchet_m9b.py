"""M9b: правки отчёта владельцу по замечаниям аналитиков круга 4 (`krugi/ch4_chisla.md`, `ch4_rychagi.md`, `ch4_kod.md`): у каждой
правки — тест; где есть мутация — тест, в котором подмена функции сборщика ломает то же утверждение. Синтетика во временной папке,
ответы посчитаны руками; настоящие таблицы — только чтение."""
import csv
import json
import re
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import m_itog_fakty as K  # noqa: E402
import m_itog_ustojch as U  # noqa: E402
import m_itog_vesa as VS  # noqa: E402
import m_otchet as M  # noqa: E402
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_format as F  # noqa: E402
import m_otchet_istochnik as IST  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
import m_otchet_rychagi as RY  # noqa: E402
from l9_format import Otkaz  # noqa: E402
from l9_format import fmt as fmt_l9  # noqa: E402
from test_m_itog import S5_OK, S6_OK, para_p0, tablicy_m7, v2  # noqa: E402
from test_m_otchet_pomoshch import (ZAGOLOVOK, chitat, perezapisat_reestr, postroit, razdel, stroka, zapisat,  # noqa: E402
                                    zapisat_krug, zapisat_razvedku)

SHAPKA2 = ZAGOLOVOK + ["pustoj", "sharpe_ew_2018_2021", "vhodov_vsego_2018_2021"]
S5_L = [0.2, 0.9, 0.9, 0.6, -2.5, 40.0]  # мера S5 80,0 %
REAL = Path(__file__).resolve().parents[2] / "docs/plany/diap"


def dobavit_stolbec(diap, krug, imya, znach):
    """Дописать в таблицу круга столбец `imya`: значения по стратегиям {стратегия: строка}; реестр не меняется."""
    f = diap / "tables" / f"m_krug{krug}_varianty.csv"
    rows = chitat(f)
    for r in rows:
        r[imya] = znach.get(r["strategiya"], "")
    zapisat(f, list(rows[0]), rows)


# ---------- п. 1: оговорка к Шарпу S5 при весах, обратных волатильности ----------
FAKT_PERESTANOVKA = "прирост дают у 98,5 % способов; обратные вол. выше равных у 733 способов (81 %); 908 различных способов"
FAKT_636 = "Шарп выше нуля только у 1 из 636 способов — A14: 0,273 (≥ 2,5 %)"
FAKT_CHESTNYJ = "доля веса у таких бумаг в 2023, 2024 и 2025 годах — ровно 1,0"
FAKTY = [{"krug": "4", "strategiya": "S5", "fakt": "ves_perestanovka", "sposobov_prosmotreno": "908", "chislo_a": "98.5", "chislo_b": "81",
          "frag": FAKT_PERESTANOVKA},
         {"krug": "4", "strategiya": "S5", "fakt": "ves_1_iz_636", "sposobov_prosmotreno": "636", "porog_ekspozicii_pct": "2.5",
          "luchshij_sharp_pri_ekspozicii": "0.273", "chislo_a": "1", "frag": FAKT_636},
         {"krug": "4", "strategiya": "S5", "fakt": "ves_chestnyj_sejchas", "chislo_a": "1.0", "frag": FAKT_CHESTNYJ}]
TEKST_FAKTOV = FAKT_PERESTANOVKA + "\n" + FAKT_636 + "\n" + FAKT_CHESTNYJ + "\n"


def diap_s_vesami(tmp_path, stolbec=True, fakty=True):
    diap = para_p0(tmp_path)
    if stolbec:
        dobavit_stolbec(diap, 2, "obr_vol_ves_bez_sdelok_pct", {"S5": "87.5"})
    if fakty:
        zapisat_razvedku(diap, FAKTY, tekst=TEKST_FAKTOV)
    return diap


def est_ogovorka(diap):
    """Оговорка с долей веса и фактами разведки есть и в итоге, и в основном отчёте."""
    t, i = M.sobrat(diap), M.sobrat_itog(diap)
    nuzhno = ("Оговорка к весам", "1 / max(σ, 1e-10)", "87,5 %", "честный сейчас» 100,0 %", "у 98,5 % способов против 81 % у схемы",
              "1 из 636 способов", "дан годом с равными весами",
              "прирост Шарпа при этих весах — механика схемы, а не свойство отбора; мера считается при равных весах")
    return all(x in razdel(t, 0) and x in i for x in nuzhno)


def test_p1_ogovorka_o_vesah_s_dolej_vesa_i_faktami_razvedki(tmp_path):
    diap = diap_s_vesami(tmp_path)
    assert est_ogovorka(diap)
    i = M.sobrat_itog(diap)
    # строка таблицы владельца: доля веса рядом с Шарпом при обратных весах (честный сейчас — факт разведки; лучший по мере — столбец)
    assert "| наибольшая по годам доля веса на бумагах без сделок, S5 (при весах, обратных волатильности) | — | 100,0 % | 87,5 % |" in i
    assert len(i.splitlines()) <= 60


def test_p1_net_stolbca_ili_faktov_yavnoe_eshche_ne_poschitano(tmp_path):
    diap = diap_s_vesami(tmp_path / "a", stolbec=False)
    g = razdel(M.sobrat(diap), 0)
    assert "лучший по мере (круг 2, № 201) ещё не посчитано" in g and "нет столбца — ещё не посчитано" in g
    diap = diap_s_vesami(tmp_path / "b", fakty=False)
    g = razdel(M.sobrat(diap), 0)
    assert "честный сейчас» ещё не посчитано" in g and "перестановка весов на 2018–2021: ещё не посчитано" in g and "87,5 %" in g


def test_p1_mutaciya_ogovorka_ne_vyvoditsya_pri_nalichii_stolbca_lovitsya(tmp_path, monkeypatch):
    diap = diap_s_vesami(tmp_path)
    assert est_ogovorka(diap)
    monkeypatch.setattr(VS, "ogovorka", lambda ctx: "")  # подложенная ошибка: оговорки нет
    assert not est_ogovorka(diap)


def test_p1_ogovorka_ne_zavisit_ot_pustogo_chisla_podmena_dolya_v_tablice_menyaet_otchet(tmp_path):
    a = M.sobrat_itog(diap_s_vesami(tmp_path / "a"))
    diap = diap_s_vesami(tmp_path / "b")
    dobavit_stolbec(diap, 2, "obr_vol_ves_bez_sdelok_pct", {"S5": "12.5"})
    b = M.sobrat_itog(diap)
    assert "87,5 %" in a and "12,5 %" in b and "87,5 %" not in b


# ---------- п. 2: сравнение рычага с той же сборкой без рычага ----------
def diap_pary(tmp_path):
    """S6: № 01 база (мера 140,0 %); № 02 — «критерий» (105,0 %); № 03 — «критерий + только прибыльные» (125,0 %): лучше базы, но хуже
    своей пары № 02. S5 — только база и № 02."""
    z = {"01": [-0.8, -0.8, 1.7, 1.3, -7.5, 46.0], "02": [-0.1, -0.1, 0.8, 0.4, -2.5, 31.0], "03": [-0.5, -0.4, 0.8, 0.4, -2.5, 31.0]}
    rows = [stroka(1, int(n), "S6", z[n], vhodov=40 + int(n), gruppa="г", otlichie="о", pustoj="нет") for n in z]
    rows += [stroka(1, 1, "S5", [-0.3, -0.2, 0.5, 0.5, -3.0, 36.0], vhodov=40, pustoj="нет"), stroka(1, 2, "S5", S5_L, vhodov=41, pustoj="нет")]
    diap = postroit(tmp_path, krug1=rows)
    (diap / "kartochki").mkdir()
    (diap / "kartochki" / "K1_varianty.json").write_text(json.dumps({"varianty": {
        "01": {"pole": {}}, "02": {"pole": {"kriterij": "dohodnost_k_prosadke"}},
        "03": {"pole": {"kriterij": "dohodnost_k_prosadke", "sostav": "tolko_pribylnye_na_okne"}}}}), encoding="utf-8")
    (diap / "rychagi_vladelca.csv").write_text(
        'rychag,pole,znacheniya,krome\n"критерии",kriterij,*,\n"только прибыльные",sostav,tolko_pribylnye_na_okne,\n', encoding="utf-8")
    return diap


def stroka_rychaga(t5, imya):
    return next(x for x in t5.splitlines() if x.startswith(f"| {imya} |") and "круг 1:" in x)


def test_p2_rychag_sravnivaetsya_s_toj_zhe_sborkoj_bez_rychaga_a_ne_s_bazoj(tmp_path):
    t5 = razdel(M.sobrat(diap_pary(tmp_path)), 5)
    s = stroka_rychaga(t5, "только прибыльные")
    # S6: № 03 (круг 1, в одиночку) лучше базы (125,0 % < 140,0 %), но хуже № 02 (105,0 %): против той же сборки без рычага — «хуже 1»;
    # S5: варианта № 03 нет (в одиночку не считался), пары нет; в сочетаниях (круги 2 и далее) вариантов нет — «—»
    assert "| № 03: 125,0 %, Шарп −0,500; лучше базы (140,0 %) | — | лучше 0, так же 0, хуже 1 |" in s and s.count("нет пар") == 1
    assert s.count("в одиночку не считался") == 1 and "улучшил" not in t5  # слово «улучшил» рычагу не приписывается
    # рычаг «критерии»: № 02 против базы (описание без поля критерия = пустое = № 01): лучше у обеих стратегий; № 03 — пары без критерия нет
    k = stroka_rychaga(t5, "критерии")
    assert k.count("лучше 1, так же 0, хуже 0") == 2


def test_p2_mutaciya_sravnenie_s_bazoj_vmesto_pary_lovitsya(tmp_path, monkeypatch):
    diap = diap_pary(tmp_path)
    ozhidanie = "лучше 0, так же 0, хуже 1"
    assert ozhidanie in stroka_rychaga(razdel(M.sobrat(diap), 5), "только прибыльные")
    baza = lambda pr, v, vs, op: next(b for b in vs if (b["krug"], b["nomer"], b["strategiya"]) == (1, 1, v["strategiya"]))  # noqa: E731
    monkeypatch.setattr(RY, "para_bez_rychaga", baza)  # подложенная ошибка: «пара» — всегда база
    assert ozhidanie not in stroka_rychaga(razdel(M.sobrat(diap), 5), "только прибыльные")


def test_p2_otnesenie_nomerov_vyvoditsya_iz_opisanij_perenos_nomera_nevozmozhen(tmp_path):
    diap = diap_pary(tmp_path)
    ry = {r["imya"]: r["spisok"] for r in RY.rychagi(C.Kontekst(diap))}
    assert ry["критерии"] == {1: [2, 3]} and ry["только прибыльные"] == {1: [3]}
    (diap / "rychagi_vladelca.csv").write_text('rychag,krug,nomera\n"критерии",1,01 02 03\n', encoding="utf-8")  # старый формат: номера руками
    with pytest.raises(Otkaz):
        RY.rychagi(C.Kontekst(diap))


def test_p2_real_otnesenie_ravno_prezhnemu_i_ne_zavisit_ot_nomerov_v_fajle():
    ctx = C.Kontekst()
    rows = list(csv.DictReader((REAL / "rychagi_vladelca.csv").open(encoding="utf-8")))
    assert set(rows[0]) == {"rychag", "pole", "znacheniya", "krome"}  # номеров в файле нет
    ry = {r["imya"]: r["spisok"] for r in RY.rychagi(ctx)}
    komissiya = next(v for k, v in ry.items() if k.startswith("комиссия отбора"))
    assert komissiya[1] == [16, 17, 18] and komissiya[4] == [407, 408, 410]  # номера — по описаниям вариантов, не из файла
    assert next(v for k, v in ry.items() if k.startswith("только прибыльные"))[4] == [401, 402, 403, 404, 405]


# ---------- п. 2: повторы результата ----------
def diap_povtor(tmp_path, stolbec=None):
    k2 = [stroka(2, 201, s, S5_OK if s == "S5" else S6_OK, vhodov=50, gruppa="г2", otlichie="о2", pustoj="нет",
                 sharpe_ew_2018_2021="", vhodov_vsego_2018_2021="") for s in ("S5", "S6")]
    k3 = [stroka(3, 302, s, S5_OK if s == "S5" else S6_OK, vhodov=50, gruppa="г3", otlichie="о3", pustoj="нет",
                 sharpe_ew_2018_2021="", vhodov_vsego_2018_2021="") for s in ("S5", "S6")]
    diap = postroit(tmp_path, krug2=k2)
    zapisat_krug(diap, 3, k3, SHAPKA2, reestr=False)
    perezapisat_reestr(diap)
    if stolbec is not None:
        dobavit_stolbec(diap, 3, "povtor_rezultata", stolbec)
    return diap


def test_p2_povtor_rezultata_pometka_ravno_nomeru_bez_stolbca_po_sovpadeniyu_shesti_pokazatelej_i_vhodov(tmp_path):
    diap = diap_povtor(tmp_path)
    vs = C.varianty(C.Kontekst(diap))
    assert {(v["nomer"], v["strategiya"]): v["povtor"] for v in vs if v["krug"] == 3} == {(302, "S5"): 201, (302, "S6"): 201}
    assert all(v["povtor"] == 0 for v in vs if v["krug"] != 3)
    pril = M.sobrat_prilozhenie(diap)
    assert pril.split("### Круг 3")[1].count("о3 (= № 201)") == 2


def test_p2_povtor_iz_stolbca_imeet_prioritet_i_vhodov_nado_sovpadat(tmp_path):
    diap = diap_povtor(tmp_path / "a", stolbec={"S5": "201", "S6": ""})
    vs = C.varianty(C.Kontekst(diap))
    assert {v["strategiya"]: v["povtor"] for v in vs if v["krug"] == 3} == {"S5": 201, "S6": 0}
    # другое число входов — не повтор
    k3 = [stroka(3, 302, "S5", S5_OK, vhodov=51, gruppa="г3", otlichie="о3", pustoj="нет", sharpe_ew_2018_2021="", vhodov_vsego_2018_2021="")]
    diap = diap_povtor(tmp_path / "b")
    zapisat_krug(diap, 3, k3, SHAPKA2, reestr=False)
    perezapisat_reestr(diap)
    assert [v["povtor"] for v in C.varianty(C.Kontekst(diap)) if v["krug"] == 3] == [0]


def test_p2_mutaciya_povtor_ne_pomechaetsya_lovitsya(tmp_path, monkeypatch):
    diap = diap_povtor(tmp_path)
    assert "(= № 201)" in M.sobrat_prilozhenie(diap)
    monkeypatch.setattr(C, "_povtory", lambda vs: [v.update(povtor=0) for v in vs if v["povtor"] is None])
    assert "(= № 201)" not in M.sobrat_prilozhenie(diap)


# ---------- п. 3: подписи бутстрапа ----------
def test_p3_podpisi_butstrapa_po_dnyam_prostoj_pervym_stacionarnyj_blokami(tmp_path):
    diap = para_p0(tmp_path)
    tablicy_m7(diap)  # простой 75,0 % / −0,2; стационарный 80,0 % / −0,19
    i, t9 = M.sobrat_itog(diap), razdel(M.sobrat(diap), 9)
    nuzhno = "по дням (простой): выше нуля 75,0 %, 5-й перцентиль −0,200; стационарный (блоками): выше нуля 80,0 %, 5-й перцентиль −0,190"
    assert nuzhno in i and nuzhno in t9
    assert "бутстрап: по дням (простой) и стационарный (блоками)" in t9


def test_p3_mutaciya_podpis_butstrapa_pereputana_lovitsya(tmp_path, monkeypatch):
    diap = para_p0(tmp_path)
    tablicy_m7(diap)
    nuzhno = "по дням (простой): выше нуля 75,0 %"
    assert nuzhno in M.sobrat_itog(diap)
    monkeypatch.setattr(U, "PODPISI_BUTSTRAPA", (("prostoj", "стационарный (блоками)"), ("stacionarnyj", "по дням (простой)")))
    assert nuzhno not in M.sobrat_itog(diap)


def test_p3_real_podpisi_i_chisla_butstrapa():
    i = M.sobrat_itog()  # числа — из таблицы бутстрапа любого варианта: проверяются порядок и подписи, не номер варианта
    chislo = r"[−\d,]+"
    shablon = (rf"по дням \(простой\): выше нуля [\d,]+ %, 5-й перцентиль {chislo}; "
               rf"стационарный \(блоками\): выше нуля [\d,]+ %, 5-й перцентиль {chislo}")
    assert len(re.findall(shablon, i)) >= 2  # по одной строке на стратегию


# ---------- п. 4: знак ----------
@pytest.mark.parametrize("x,nd,ozhidanie", [
    ("-0.001175", 2, "−0,001"), ("-0.0004", 3, "−0,0004"), ("-0.0004", 4, "−0,0004"), ("-0.00004", 3, "−0,00004"),
    ("-0.004", 2, "−0,004"), ("-0.005", 2, "−0,01"), ("-0.0049", 2, "−0,005"), ("0.0004", 3, "0,000"), ("-0.0000", 2, "0,00"),
    ("0", 2, "0,00"), ("-1.236", 2, "−1,24"), ("1.005", 2, "1,01"), ("", 2, "нет данных")])
def test_p4_znak_ne_teryaetsya_pri_okruglenii_do_nulya(x, nd, ozhidanie):
    assert F.fmt(x, nd) == ozhidanie
    assert F.fmt(Decimal(x), nd) == ozhidanie if x else True


def test_p4_pct_i_znak_plyus():
    assert F.pct(Decimal("-0.0000049")) == "−0,001 %" and F.pct(Decimal("-0.5")) == "−50,0 %"
    assert F.fmt("-0.0004", 3, sign=True) == "−0,0004" and F.fmt("0.5", 1, sign=True) == "+0,5"


def test_p4_znak_v_otchete_i_mutaciya_znak_teryaetsya_lovitsya(tmp_path, monkeypatch):
    diap = para_p0(tmp_path, v5=v2(201, "S5", S5_OK, dohodnost_pct="-0.001175"))
    rows = chitat(diap / "tables" / "m_krug2_varianty.csv")
    for r in rows:
        if r["strategiya"] == "S5":
            r["dohodnost_pct"] = "-0.001175"
            r["otkl_dohodnost_pct"] = format(abs(Decimal("-0.001175") - Decimal("2.0")) / Decimal("2.0"), ".6f")
            r["mera_strategii"] = format(max(Decimal(r["otkl_" + p]) for p in C.POKAZ), ".6f")
    zapisat(diap / "tables" / "m_krug2_varianty.csv", list(rows[0]), rows)
    perezapisat_reestr(diap)
    def tekst():
        return M.sobrat_itog(diap) + M.sobrat(diap) + M.sobrat_prilozhenie(diap)
    t = tekst()
    assert "−0,001" in t and "| −0,00 |" not in t
    monkeypatch.setattr(F, "fmt", fmt_l9)  # подложенная ошибка: знак теряется (прежнее поведение)
    assert "−0,001" not in tekst()


@pytest.mark.parametrize("x", ["-0.001175", "-0.0004", "-0.004", "-0.0049", "-0.00001", "-0.4999"])
def test_p4_znak_sohranyaetsya_u_lyubogo_chisla_okruglyaemogo_do_nulya(x):
    """Свойство, не привязанное к номеру варианта: отрицательное число, округляемое до нуля, остаётся отрицательным в каждом показателе."""
    for p in C.POKAZ:
        s = F.pok(p, x)
        assert s.startswith("−") and s.replace("−", "").replace(",", "").strip("0") != "", (p, x, s)


def test_p4_real_znak_ne_teryaetsya_ni_v_odnoj_yachejke_tablic_variantov():
    """Инвариант на настоящих таблицах: у каждого варианта и показателя знак числа таблицы равен знаку числа в отчёте; «−0,00» и
    «0,00» у отрицательного числа не встречаются (какой вариант лучший или выбранный — не важно)."""
    fajly = sorted((REAL / "tables").glob("m_krug*_varianty.csv"))
    assert fajly
    for f in fajly:
        for r in csv.DictReader(f.open(encoding="utf-8")):
            for p in C.POKAZ:
                x = Decimal(r[p])
                s = F.pok(p, r[p])
                assert (x < 0) == s.startswith("−") or x.quantize(Decimal("0.000001")) == 0, (f.name, r["nomer"], p, r[p], s)
    i = M.sobrat_itog()
    assert "| −0,00 |" not in i and "−0,00 " not in i


# ---------- п. 5: данные, введённые руками ----------
def test_p5_razvedka_istochnik_podmena_chisla_otkaz_sborki(tmp_path):
    tekst = "Всего 1 030 строк у S5. Лучший Шарп −0,524."
    zapisat_razvedku(tmp_path, [{"krug": "3", "strategiya": "S5", "sposobov_prosmotreno": "1030", "luchshij_sharp": "-0.524", "frag": tekst}],
                     tekst=tekst)
    rows = chitat(tmp_path / "razvedka_do_testa.csv")
    assert IST.proverit(rows, tmp_path) == rows  # 1 030 в тексте = 1030 в таблице
    for imya, chislo in (("sposobov_prosmotreno", "2030"), ("luchshij_sharp", "-0.254"), ("p", "0.5")):
        plohie = [{**rows[0], imya: chislo}]
        with pytest.raises(Otkaz):
            IST.proverit(plohie, tmp_path)


def test_p5_razvedka_istochnik_frahment_ne_nayden_ili_net_istochnika(tmp_path):
    zapisat_razvedku(tmp_path, [{"krug": "3", "strategiya": "S5", "sposobov_prosmotreno": "1030", "frag": "Всего 1 030 строк"}],
                     tekst="Всего 1 030 строк у S5.")
    r = chitat(tmp_path / "razvedka_do_testa.csv")[0]
    IST.proverit_stroku(r, tmp_path)
    for plohaya in ({**r, "istochnik_stroka_tekst": "Всего 1 031 строк"}, {**r, "istochnik_fajl": "net/takogo.md"},
                    {**r, "istochnik_fajl": "", "istochnik_stroka_tekst": ""}, {**r, "istochnik_stroka_tekst": "Всего 1 030 строк || ещё"}):
        with pytest.raises(Otkaz):
            IST.proverit_stroku(plohaya, tmp_path)


def test_p5_sborka_otkazyvaetsya_pri_podmene_v_fajle_razvedki(tmp_path):
    diap = diap_s_vesami(tmp_path)
    assert M.main(["--diap", str(diap)]) == 0
    f = diap / "razvedka_do_testa.csv"
    f.write_text(f.read_text(encoding="utf-8").replace(",636,,,", ",2636,,,", 1), encoding="utf-8")
    assert "2636" in f.read_text(encoding="utf-8") and M.main(["--diap", str(diap)]) == 2  # отказ сборки
    f.write_text("krug,strategiya,sposobov_prosmotreno,istochnik\n3,S5,1030,ист\n", encoding="utf-8")  # без столбцов источника
    assert M.main(["--diap", str(diap)]) == 2


def test_p5_real_razvedka_proveryaetsya_podmena_1030_na_2030_otkaz():
    rows = list(csv.DictReader((REAL / "razvedka_do_testa.csv").open(encoding="utf-8")))
    assert len(IST.proverit(rows, REAL)) == len(rows)  # настоящий файл: все фрагменты на месте, все числа те же
    r3 = next(r for r in rows if r["krug"] == "3" and r["strategiya"] == "S5")
    assert r3["sposobov_prosmotreno"] == "1030"
    r3["sposobov_prosmotreno"] = "2030"
    with pytest.raises(Otkaz):
        IST.proverit([r3], REAL)


def test_p5_real_stroki_kruga_4_i_fakty_o_vesah():
    ctx = C.Kontekst()
    # строки круга 4 — по номеру круга, а не «последние»: появление строк следующих кругов тест не ломает
    s5, s6 = (next(r for r in C.razvedka_stroki(ctx) if r["krug"] == "4" and r["strategiya"] == s and not r.get("fakt")) for s in C.STRATEGII)
    assert (s5["krug"], s5["sposobov_prosmotreno"], s5["razlichnyh"]) == ("4", "1069", "989")
    assert (s6["krug"], s6["sposobov_prosmotreno"], s6["razlichnyh"]) == ("4", "1076", "908")
    assert (s5["luchshij_sharp_pri_ekspozicii"], s6["luchshij_sharp_pri_ekspozicii"]) == ("-0.524", "-0.587")  # границы без изменений
    sd = C.razvedka_fakt(ctx, "S6", "sdvig_granicy")
    assert (sd["porog_ekspozicii_pct"], sd["luchshij_sharp_pri_ekspozicii"], sd["chislo_a"]) == ("3.5", "-0.280", "4.03")
    vp = C.razvedka_fakt(ctx, "S5", "ves_perestanovka")
    assert (vp["chislo_a"], vp["chislo_b"]) == ("98.5", "81")
    assert C.razvedka_fakt(ctx, "S5", "ves_1_iz_636")["sposobov_prosmotreno"] == "636"
    assert C.razvedka_luchshij_sharp(ctx, "S5") == (Decimal("0.549"), 2)  # лучший Шарп S5 — по последней строке, где он указан (круг 2)


# ---------- п. 6: «по существу» дополнено фактом разведки ----------
def test_p6_po_sushchestvu_fakt_razvedki_edinstvennyj_sdvig_nizhe_nulya(tmp_path):
    diap = para_p0(tmp_path)
    assert "Разведка на 2018–2021" not in K.stroka_po_sushchestvu(C.Kontekst(diap))  # нет строки — факта нет, выдумки нет
    tekst = "S6, экспозиция ≥ 3,5 %: лучший стал −0,280 (U06, экспозиция 4,03 %)"
    zapisat_razvedku(diap, [{"krug": "4", "strategiya": "S6", "fakt": "sdvig_granicy", "porog_ekspozicii_pct": "3.5",
                             "luchshij_sharp_pri_ekspozicii": "-0.280", "chislo_a": "4.03", "frag": tekst}], tekst=tekst)
    fakt = "единственный способ, сдвинувший границу к цели (S6, экспозиция 4,03 % при пороге 3,5 %, Шарп −0,280), — ниже нуля"
    assert fakt in K.stroka_po_sushchestvu(C.Kontekst(diap)) and fakt in M.sobrat_itog(diap) and fakt in razdel(M.sobrat(diap), 0)


def test_p6_real_po_sushchestvu():
    assert "(S6, экспозиция 4,03 % при пороге 3,5 %, Шарп −0,280), — ниже нуля" in razdel(M.sobrat(), 0)


# ---------- п. 7: круг 5, счёт остановки по m_pary.csv ----------
def diap_krugi(tmp_path, x_po_krugam, mery_pary=None, krugov=None):
    """Круг 1 — по умолчанию; круги 2…: у S6 один вариант с Шарпом x (мера S6 = max(|x − 2| / 2, 1,025)), у S5 № k01 = лучший круга 1
    (мера 80,0 %); m_pary.csv — по мерам кругов (`mery_pary` — подмена)."""
    diap = postroit(tmp_path)
    mery = {1: Decimal("1.05")}
    for k, x in enumerate(x_po_krugam, start=2):
        rows = [stroka(k, k * 100 + 1, "S5", S5_L, vhodov=50, gruppa=f"г{k}", otlichie=f"о{k}", pustoj="нет", sharpe_ew_2018_2021="",
                       vhodov_vsego_2018_2021=""),
                stroka(k, k * 100 + 1, "S6", [x, -0.1, 0.8, 0.4, -2.5, 31.0], vhodov=50 + k, gruppa=f"г{k}", otlichie=f"о{k}", pustoj="нет",
                       sharpe_ew_2018_2021="", vhodov_vsego_2018_2021="")]
        zapisat_krug(diap, k, rows, SHAPKA2, reestr=False)
        mery[k] = max(abs(Decimal(str(x)) - 2) / 2, Decimal("1.025"))
    perezapisat_reestr(diap)
    mery.update(mery_pary or {})
    pary = [{"krug": k, "nomer_S5": 2 if k == 1 else k * 100 + 1, "nomer_S6": 2 if k == 1 else k * 100 + 1, "mera_S5": "0.8", "mera_S6": str(m),
             "mera": str(m), "planka": "нет", "pravilo": "Д-010"} for k, m in mery.items()]
    zapisat(diap / "tables" / "m_pary.csv", ["krug", "nomer_S5", "nomer_S6", "mera_S5", "mera_S6", "mera", "planka", "pravilo"], pary)
    return diap


def test_p7_schet_ostanovki_po_m_pary_tri_kruga_bez_uluchsheniya_pervaya_stroka(tmp_path):
    diap = diap_krugi(tmp_path, [-0.09, -0.08, -0.07])  # снижение лучшей меры пары на 0,005 в каждом круге — меньше 0,01
    ctx = C.Kontekst(diap)
    k, sost, zam = P.schet(ctx, P.itog_krugov(ctx))
    assert (k, sost, zam) == (3, "остановка: три круга подряд без улучшения", None)
    assert K.zagolovok_otveta(ctx) == K.OSTANOVKA == "Остановка по правилу владельца: три круга подряд без улучшения меры. Цель не достигнута."
    i, t = M.sobrat_itog(diap), M.sobrat(diap)
    assert i.split("\n")[2] == K.OSTANOVKA and "кругов подряд без улучшения — 3 из 3" in i  # первая строка итога — слова владельца дословно
    assert razdel(t, 0).split("\n")[2] == "1. " + K.OSTANOVKA and "Сколько сделано" in razdel(t, 0)  # и первая строка основного отчёта


def test_p7_dva_kruga_bez_uluchsheniya_i_uluchshenie_v_posledenem_kruge_ne_ostanovka(tmp_path):
    diap = diap_krugi(tmp_path / "a", [-0.09, -0.08])
    ctx = C.Kontekst(diap)
    assert P.schet(ctx, P.itog_krugov(ctx))[:2] == (2, "круги продолжаются") and K.zagolovok_otveta(ctx) != K.OSTANOVKA
    assert K.zagolovok_otveta(ctx).endswith("Круги продолжаются.")
    diap = diap_krugi(tmp_path / "b", [-0.09, -0.08, 0.05])  # мера S6 1,025 (−0,015 к 1,04): улучшение, счёт обнуляется
    ctx = C.Kontekst(diap)
    assert P.schet(ctx, P.itog_krugov(ctx))[:2] == (0, "круги продолжаются")


def test_p7_mutaciya_uluchsheniem_sluzhit_snizhenie_menshe_0_01_lovitsya(tmp_path, monkeypatch):
    diap = diap_krugi(tmp_path, [-0.09, -0.08, -0.07])
    assert K.zagolovok_otveta(C.Kontekst(diap)) == K.OSTANOVKA
    monkeypatch.setattr(P, "SHAG_UL", Decimal("0.001"))  # подложенная ошибка: снижение на 0,005 считается улучшением
    ctx = C.Kontekst(diap)
    assert P.schet(ctx, P.itog_krugov(ctx))[0] == 0 and K.zagolovok_otveta(ctx) != K.OSTANOVKA


def test_p7_schet_iz_m_pary_raskhozhdenie_s_tablicami_variantov_kod_1(tmp_path, capsys):
    diap = diap_krugi(tmp_path, [-0.09, -0.08, -0.07], mery_pary={4: Decimal("0.9")})  # m_pary.csv: круг 4 «улучшил» (1,04 → 0,9)
    ctx = C.Kontekst(diap)
    k, _, zam = P.schet(ctx, P.itog_krugov(ctx))
    assert k == 0 and "не совпадает с пересчётом по таблицам вариантов (3)" in zam
    assert M.main(["--diap", str(diap)]) == 1
    assert "не совпадает" in capsys.readouterr().err


def test_p7_krug_5_pokazyvaetsya_v_svodke_i_tablicah_prilozheniya(tmp_path):
    diap = diap_krugi(tmp_path, [-0.09, -0.08, -0.07, -0.06])  # круги 2–5
    t4 = razdel(M.sobrat(diap), 4)
    assert "| 5 | 2 (1 + 1) |" in t4 and "кругов подряд без улучшения — 4" not in t4
    assert "### Круг 5" in M.sobrat_prilozhenie(diap) and "кругов подряд без улучшения — 4 из 3" in M.sobrat_itog(diap)


def test_p7_razvedka_sosedi_v_prilozhenii_s_pometkoj_ne_popytki_ili_eshche_ne_poschitano(tmp_path):
    diap = para_p0(tmp_path)
    zag = "### Разведка соседей на 2018–2021 (только 2018–2021, не попытки)"
    pril = M.sobrat_prilozhenie(diap)
    assert zag in pril and "ещё не посчитано: таблицы `tables/m_razvedka_sosedi.csv` пока нет" in pril.split(zag)[1].split("\n## ")[0]
    zapisat(diap / "tables" / "m_razvedka_sosedi.csv", ["opisanie", "sharpe_ew_2018_2021", "ekspoziciya_pct_2018_2021", "vhodov_vsego_2018_2021"],
            [{"opisanie": "ансамбль 5", "sharpe_ew_2018_2021": "0.123456", "ekspoziciya_pct_2018_2021": "0.51", "vhodov_vsego_2018_2021": "46"}])
    chast = M.sobrat_prilozhenie(diap).split(zag)[1].split("\n## ")[0]
    assert "| ансамбль 5 | 0,123 | 0,510 | 46 |" in chast and "ещё не посчитано" not in chast


# ---------- п. 8: таблицы «по 17 тикерам» для выбранных по 2018–2021 ----------
TIK_ZAG = ["krug", "strategiya", "nomer", "rol", "ticker", "sharpe_torgovyj", "dohodnost_pct", "ekspoziciya_pct", "vhodov_za_period",
           "dnej_v_pozicii", "parametry_po_periodam", "pravilo"]


def _tik(krug, s, nomer, rol, tiker="AFLT"):
    return {"krug": krug, "strategiya": s, "nomer": nomer, "rol": rol, "ticker": tiker, "sharpe_torgovyj": "0.4321", "dohodnost_pct": "1.5",
            "ekspoziciya_pct": "0.2", "vhodov_za_period": "3", "dnej_v_pozicii": "7", "parametry_po_periodam": "", "pravilo": "Д-010"}


def test_p8_stroki_vybrannyh_po_stolbcu_roli_poyavlyayutsya_v_prilozhenii(tmp_path):
    k2 = [stroka(2, 201, s, [0.2, 2.0, 1.0, 1.0, -2.0, 50.0], vhodov=50, pustoj="нет", sharpe_ew_2018_2021="0.9", vhodov_vsego_2018_2021="30")
          for s in ("S5", "S6")]
    diap = postroit(tmp_path, krug2=k2)
    zapisat(diap / "tables" / "m_luchshij_po_tikeram.csv", TIK_ZAG, [_tik("1", "S5", "2", "luchshij_po_mere")])
    assert "нет строк в `tables/m_luchshij_po_tikeram.csv`" in "\n".join(M.sobrat_itog(diap).splitlines())  # у выбранных строк ещё нет
    zapisat(diap / "tables" / "m_luchshij_po_tikeram.csv", TIK_ZAG,
            [_tik("1", "S5", "2", "luchshij_po_mere"), _tik("2", "S5", "201", "vybran_po_2018_2021"), _tik("2", "S6", "201", "vybran_po_2018_2021")])
    p4 = M.sobrat_prilozhenie(diap).split("## П4.")[1].split("## П5.")[0]
    assert "**S5, выбран по 2018–2021 (круг 2, № 201)**" in p4 and "**S6, выбран по 2018–2021 (круг 2, № 201)**" in p4
    assert "нет строк в `tables/m_luchshij_po_tikeram.csv`" not in M.sobrat_itog(diap)
    assert "таблица «по 17 тикерам» для выбранных" not in M.sobrat_itog(diap)


# ---------- п. 9: пределы длины на настоящих таблицах и модули ----------
def test_p9_real_dliny_i_sborka_proshla():
    t, i = M.sobrat(), M.sobrat_itog()
    assert len(i.splitlines()) <= 60 and len(t.splitlines()) <= 350, (len(i.splitlines()), len(t.splitlines()))


@pytest.mark.parametrize("fajl", ["m_otchet_istochnik.py", "m_otchet_rychagi.py", "m_itog_vesa.py", "m_otchet_krugi.py", "m_otchet_chtenie.py",
                                  "m_otchet_pravilo.py", "m_otchet_format.py", "m_itog_fakty.py", "m_itog.py", "m_otchet_glavnoe.py"])
def test_p9_moduli_do_500_strok(fajl):
    assert len((Path(__file__).resolve().parents[2] / "scripts/diap" / fajl).read_text(encoding="utf-8").splitlines()) <= 500
