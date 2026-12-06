"""M5: правило меры и планок, выбор по 2018–2021, рычаги, параметры словами, поправка на число попыток, цитата правила
в отчёте по честному варианту. Синтетика во временной папке; известные ответы — руками в комментариях."""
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
import m_otchet_param as PM  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
from test_m_otchet_pomoshch import ZAGOLOVOK, chitat, postroit, razdel, stroka, zapisat, zapisat_krug  # noqa: E402

SHAPKA = ZAGOLOVOK + ["pustoj"]


def sobrat(diap):
    return M.sobrat(diap)


@pytest.mark.parametrize("mera,oba,ozhidanie", [
    ("0.05", False, "П5"), ("0.0500001", True, "П10"), ("0.10", False, "П10"), ("0.1000001", False, "П20"),
    ("0.20", True, "П20"), ("0.2000001", True, "П50"), ("0.50", False, "П50"), ("0.5000001", True, "П0"),
    ("0.5000001", False, "нет"), ("3", True, "П0"), (None, True, "П0"), (None, False, "нет")])
def test_planka_granicy_vklyuchayut_porog(mera, oba, ozhidanie):
    """Планка — «не больше» порога: ровно 5 % — уже П5. Мутация «<» вместо «<=» даёт П10 на первой строке."""
    assert P.planka_para(None if mera is None else Decimal(mera), oba) == ozhidanie


def test_luchshij_ravenstvo_menshij_nomer_i_pustoj_isklyuchen():
    vs = [{"strategiya": "S5", "chestnyj": True, "pustoj": False, "mera": Decimal("0.5"), "nomer": 7},
          {"strategiya": "S5", "chestnyj": True, "pustoj": False, "mera": Decimal("0.5"), "nomer": 3},
          {"strategiya": "S5", "chestnyj": True, "pustoj": True, "mera": Decimal("0.1"), "nomer": 1},
          {"strategiya": "S5", "chestnyj": False, "pustoj": False, "mera": Decimal("0.2"), "nomer": 2}]
    assert P.luchshij(P.godnye(vs, "S5"))["nomer"] == 3


def _validaciya(diap, rows):
    zapisat(diap / "tables" / "m_validaciya.csv", ["krug", "nomer", "strategiya", "sharpe_ew", "vhodov_vsego"], rows)


def _val(n, s, sharpe, vhodov, krug=1):
    return {"krug": krug, "nomer": n, "strategiya": s, "sharpe_ew": sharpe, "vhodov_vsego": vhodov}


def test_vybor_po_validacii_porog_17_vhodov_vklyuchitelen(tmp_path):
    """Шарп 2018–2021: № 1 — 0,5, но 16 входов (не берётся); № 2 — 0,3 и ровно 17 (берётся); № 3 — 0,1 и 20."""
    diap = postroit(tmp_path)
    _validaciya(diap, [_val(n, s, sh, v) for s in ("S5", "S6") for n, sh, v in ((1, "0.5", 16), (2, "0.3", 17), (3, "0.1", 20))])
    g = razdel(sobrat(diap), 0)
    assert "S5 — круг 1, № 02 (отличие; Шарп 2018–2021 0,300" in g and "S6 — круг 1, № 02 (отличие; Шарп 2018–2021 0,300" in g
    _validaciya(diap, [_val(n, s, sh, v) for s in ("S5", "S6") for n, sh, v in ((1, "0.5", 17), (2, "0.3", 17), (3, "0.1", 20))])
    g = razdel(sobrat(diap), 0)
    assert "S5 — круг 1, № 01 (база: база; Шарп 2018–2021 0,500" in g
    t8 = razdel(sobrat(diap), 8)
    assert "Пара из выбранных по 2018–2021" in t8 and "ещё не посчитано" not in t8.split("Пара")[0]


def test_vybor_po_validacii_iz_stolbcov_kruga2_i_ostalnye_nichego_ne_vybirayut(tmp_path):
    k2 = [stroka(2, 201, s, [0.2, 2.0, 1.0, 1.0, -2.0, 50.0], vhodov=50, pustoj="нет", sharpe_ew_2018_2021="0.9", vhodov_vsego_2018_2021="30")
          for s in ("S5", "S6")]
    g = razdel(sobrat(postroit(tmp_path, krug2=k2)), 0)
    assert "S5 — круг 2, № 201 (отличие; Шарп 2018–2021 0,900" in g
    # у круга 1 нет данных проверки, а у круга 2 входов 5 < 17: вариант не выбран, текст объясняет
    k2 = [stroka(2, 201, s, [0.2, 2.0, 1.0, 1.0, -2.0, 50.0], vhodov=50, pustoj="нет", sharpe_ew_2018_2021="0.9", vhodov_vsego_2018_2021="5")
          for s in ("S5", "S6")]
    t8 = razdel(sobrat(postroit(tmp_path / "b", krug2=k2)), 8)
    assert "нет ни одного варианта с 17 и более входами" in t8


def test_chislo_vhodov_2018_2021_iz_m_validaciya_esli_net_v_stolbcah(tmp_path):
    k2 = [stroka(2, 201, s, [0.2, 2.0, 1.0, 1.0, -2.0, 50.0], vhodov=50, pustoj="нет", sharpe_ew_2018_2021="0.9", vhodov_vsego_2018_2021="")
          for s in ("S5", "S6")]
    diap = postroit(tmp_path, krug2=k2)
    _validaciya(diap, [_val(201, s, "0.9", 30, krug=2) for s in ("S5", "S6")])
    assert "S5 — круг 2, № 201 (отличие; Шарп 2018–2021 0,900" in razdel(sobrat(diap), 0)


@pytest.mark.parametrize("soderzhimoe,fragment", [
    ("strategiya,krug,nomer\nS5,1,2\nS6,1,2\n", "совпал с пересчётом"),
    ("strategiya,krug,nomer\nS5,1,1\nS6,1,2\n", "РАСХОЖДЕНИЕ"),
    ("strategiya,variant\nS5,2\n", "сверка выбора не выполнена")])
def test_sverka_fajla_vybora(tmp_path, soderzhimoe, fragment):
    diap = postroit(tmp_path)
    _validaciya(diap, [_val(n, s, sh, v) for s in ("S5", "S6") for n, sh, v in ((1, "0.5", 16), (2, "0.3", 17))])
    (diap / "tables" / "m_vybor_po_validacii.csv").write_text(soderzhimoe, encoding="utf-8")
    if fragment == "совпал с пересчётом":  # «всё сошлось» — служебная строка приложения; в основном отчёте её нет
        assert fragment in M.sobrat_prilozhenie(diap) and fragment not in razdel(sobrat(diap), 8)
    else:
        assert fragment in razdel(sobrat(diap), 8)


@pytest.mark.parametrize("nomer6,fragment", [(2, "совпадает с пересчётом"), (3, "не совпадает с пересчётом")])
def test_m_pary_sverka(tmp_path, nomer6, fragment):
    """Пара круга 1 по правилу Д-010 с пустым S6 № 3 в роли лучшего не совпадает с пересчётом (пустой лучшим не считается)."""
    diap = postroit(tmp_path)
    zapisat(diap / "tables" / "m_pary.csv", ["krug", "nomer_S5", "nomer_S6", "mera", "pravilo"],
            [{"krug": "1", "nomer_S5": "2", "nomer_S6": str(nomer6), "mera": "1.0", "pravilo": "Д-010"}])
    t4 = razdel(sobrat(diap), 4)
    if nomer6 == 3:  # расхождение — в основном отчёте (и код 1); «совпадает» — только в приложении
        assert f"S5 № 02 × S6 № {nomer6:02d} — {fragment}" in t4
    else:
        assert fragment not in t4
    assert f"S5 № 02 × S6 № {nomer6:02d} — {fragment}" in M.sobrat_prilozhenie(diap) and "(правило «Д-010»)" in M.sobrat_prilozhenie(diap)


def test_m_pary_istoricheskaya_stroka_do_d010_ne_schitaetsya_rashozhdeniem(tmp_path):
    """Строка «до Д-010» (пустой вариант тогда мог быть лучшим) — история, а не расхождение: код возврата 0."""
    diap = postroit(tmp_path)
    zapisat(diap / "tables" / "m_pary.csv", ["krug", "nomer_S5", "nomer_S6", "mera", "pravilo"],
            [{"krug": "1", "nomer_S5": "2", "nomer_S6": "3", "mera": "1.0", "pravilo": "до Д-010"},
             {"krug": "1", "nomer_S5": "2", "nomer_S6": "2", "mera": "1.05", "pravilo": "Д-010"},
             {"krug": "все", "nomer_S5": "2", "nomer_S6": "2", "mera": "1.05", "pravilo": "Д-010"}])
    t4 = razdel(sobrat(diap), 4) + M.sobrat_prilozhenie(diap)
    assert "историческая строка" in t4 and "не совпадает" not in t4
    assert "Круг все, `m_pary.csv` (правило «Д-010»): S5 № 02 × S6 № 02 — совпадает с пересчётом" in t4
    assert M.main(["--diap", str(diap)]) == 0


def test_rychagi_i_uluchshenie_bazy(tmp_path):
    diap = postroit(tmp_path)  # круг 1: № 01 база, № 02 лучше базы, № 03 пустой; M9b: номера выводятся из описаний в карточке
    (diap / "kartochki").mkdir()
    (diap / "kartochki" / "K1_varianty.json").write_text(json.dumps({"varianty": {
        "01": {"pole": {}}, "02": {"pole": {"ansambl": 5}}, "03": {"pole": {"ansambl": 20}}, "04": {"pole": {"ansambl": 1}}}}), encoding="utf-8")
    (diap / "rychagi_vladelca.csv").write_text(
        'rychag,pole,znacheniya,krome\n"рычаг А",ansambl,5 20,\n"рычаг Б",okno,fiks_do_2021,\n"все веса",(все),,\n', encoding="utf-8")
    t5 = razdel(sobrat(diap), 5)
    # S5: № 2 мера 80,0 % < база 130,0 % — в одиночку лучше базы; № 3 пустой; против той же сборки без рычага (база № 01) — лучше 1, пустых 1
    assert "| рычаг А | круг 1: 02 03 | № 02: 80,0 %, Шарп" in t5
    assert "; лучше базы (130,0 %) | — | лучше 1, так же 0, хуже 0, пустых 1 |" in t5  # в сочетаниях вариантов нет — «—»
    assert "рычаг Б" not in t5  # вариантов с таким полем нет — строки нет, номеров «из головы» нет
    assert "Варианты, не отнесённые ни к одному рычагу файла `rychagi_vladelca.csv`" in t5 and "круг 1 № 01" in t5
    f = diap / "tables" / "m_krug1_varianty.csv"
    rows = chitat(f)
    i = next(k for k, r in enumerate(rows) if r["strategiya"] == "S5" and r["nomer"] == "2")
    rows[i] = stroka(1, 2, "S5", [-0.9, -0.2, 0.5, 0.5, -3.0, 36.0], vhodov=41)  # хуже базы: мера 190,0 % > 130,0 %
    zapisat_krug(diap, 1, rows, SHAPKA)
    t5 = razdel(sobrat(diap), 5)
    assert "| рычаг А | круг 1: 02 03 | № 02: 190,0 %, Шарп" in t5 and "; хуже базы (130,0 %) | — | лучше 0, так же 0, хуже 1, пустых 1 |" in t5
    # рычаг «веса» — не «не опробован», а факт: мера при равных весах; обратные веса рычагом не берутся (M9b)
    assert "Рычаг «все веса»: мера считается при равных весах по 17 бумагам" in t5 and "не опробован" not in t5


def test_net_fajla_rychagov(tmp_path):
    t5 = razdel(sobrat(postroit(tmp_path)), 5)
    assert "rychagi_vladelca.csv` не найден: ещё не посчитано" in t5


def test_obshchie_parametry_otdelnoj_podtablicej(tmp_path):
    diap = postroit(tmp_path)
    t4 = M.sobrat_prilozhenie(diap).split("### Круг 1")[1]  # таблицы вариантов кругов — в приложении
    assert "общие параметры" not in t4
    (diap / "kartochki").mkdir()
    (diap / "kartochki" / "K1_varianty.json").write_text(
        json.dumps({"varianty": {"02": {"pole": {"ob_ekt": "obshchie"}}, "01": {"pole": {}}}}), encoding="utf-8")
    t4 = M.sobrat_prilozhenie(diap).split("### Круг 1")[1]
    chasti = re.split(r"\*\*S5: общие параметры", t4)
    assert len(chasti) == 2 and "| 02 |" in chasti[1].split("**S6")[0] and "| 02 |" not in chasti[0].split("**S5: свои")[-1]


def test_tsitata_pravila_iz_zhurnala(tmp_path):
    diap = postroit(tmp_path)
    t3 = M.sobrat_prilozhenie(diap).split("## П2.")[0]  # дословные цитаты — приложение, раздел П1
    assert "> 8. Лучший вариант круга — с наименьшей мерой среди честных." in t3
    assert "> 2. Улучшение — снижение не меньше чем на 0,01." in t3
    assert "не входит в цитату" not in t3 and "следующая строка не цитируется" not in t3
    z = diap / "ZHURNAL.md"
    z.write_text(z.read_text(encoding="utf-8").replace("с наименьшей мерой", "с НАИБОЛЬШЕЙ мерой"), encoding="utf-8")
    assert "с НАИБОЛЬШЕЙ мерой" in M.sobrat_prilozhenie(diap)
    z.unlink()
    assert "Журнала `docs/plany/diap/ZHURNAL.md` нет: ещё не посчитано" in M.sobrat_prilozhenie(diap)


def test_popytki_po_reestru(tmp_path):
    """Круг 0: 1 честная строка + 2 нечестные; в круге 1 по 3 варианта на стратегию. Всего на стратегию 2 + 1 + 3 = 6, честных 4;
    всего строк реестра 1 + 2 + 6 = 9. Мутация «нечестные строки круга 0 входят в честные» даёт 6 вместо 4."""
    t10 = razdel(sobrat(postroit(tmp_path, nechestnyh=2)), 10)
    assert "честных попыток на тестовом периоде 2022–2025: S5 — 4, S6 — 4" in t10
    assert "Всего строк реестра 9; по стратегиям с нечестными строками круга 0: S5 — 6, S6 — 6" in t10
    assert "не вошли: 2 нечестные строки круга 0" in t10 and "(6 + 6 = 12) больше числа строк реестра (9)" in t10


def test_popytki_razlichnye_po_rezultatu_do_shesti_znakov(tmp_path):
    """Вариант № 2 повторяет показатели базы до 6 знаков: попыток 4 + 1 = 5 честных на S5, различных — 4. Расхождение в
    седьмом знаке различие не создаёт; в шестом — создаёт."""
    baza = [-0.3, -0.2, 0.5, 0.5, -3.0, 36.0]
    k1 = [stroka(1, 1, "S5", baza, vhodov=40, gruppa="база", otlichie="—"), stroka(1, 2, "S5", baza, vhodov=40),
          stroka(1, 3, "S5", [0, 0, 0, 0, 0, 0], vhodov=0), stroka(1, 1, "S6", [-0.8, -0.8, 1.7, 1.3, -7.5, 46.0], vhodov=40),
          stroka(1, 2, "S6", [-0.1, -0.1, 0.8, 0.4, -2.5, 31.0], vhodov=41), stroka(1, 3, "S6", [0, 0, 0, 0, 0, 0], vhodov=0)]
    diap = postroit(tmp_path, krug1=k1)
    g = razdel(sobrat(diap), 0)
    assert "S5 — 4, S6 — 4" in g.split("различных по результату")[1] or "S5 — 3, S6 — 4" in g.split("различных по результату")[1]
    pop = C.popytki(C.Kontekst(diap))
    assert pop["chestnyh"] == {"S5": 4, "S6": 4} and pop["razlichnyh"] == {"S5": 3, "S6": 4}
    k1[1] = stroka(1, 2, "S5", [-0.3000004, -0.2, 0.5, 0.5, -3.0, 36.0], vhodov=40)  # седьмой знак — та же попытка
    zapisat_krug(diap, 1, k1, SHAPKA)
    assert C.popytki(C.Kontekst(diap))["razlichnyh"]["S5"] == 3
    k1[1] = stroka(1, 2, "S5", [-0.30001, -0.2, 0.5, 0.5, -3.0, 36.0], vhodov=40)  # пятый знак — другая попытка
    zapisat_krug(diap, 1, k1, SHAPKA)
    assert C.popytki(C.Kontekst(diap))["razlichnyh"]["S5"] == 4


def _l6_po_godam(diap, s5_2026=True):
    zag = ["strategiya", "god", "dnej"]
    rows = [{"strategiya": "S5", "god": str(g), "dnej": "252"} for g in range(2022, 2026)]
    rows += [{"strategiya": "S6", "god": "2022", "dnej": "252"}]
    if s5_2026:
        rows += [{"strategiya": "S5", "god": "2026", "dnej": "27"}]  # хвост в длину периода не входит
    zapisat(diap / "tables" / "l6_po_godam.csv", zag, rows)


def _yacheyki10(t10):
    return [[c.strip() for c in x.strip("|").split("|")] for x in t10.splitlines() if x.startswith("| S")]


def test_popravka_na_chislo_popytok_izvestnye_otvety(tmp_path):
    """T = 4 года, σ = 1/√4 = 0,5; N = 4: z(0,75) = 0,67449, z(1 − 1/(4e)) = 1,32872, γ = 0,5772 →
    E[max] = 0,5·(0,4228·0,67449 + 0,5772·1,32872) = 0,526. S5: лучший Шарп 0,2 → 1 − Φ(0,4)^4 = 0,8155; S6: −0,1 → 0,9687."""
    diap = postroit(tmp_path)
    _l6_po_godam(diap)
    s5, s6 = _yacheyki10(razdel(sobrat(diap), 10))
    assert s5[1] == "4 (различных 4)" and s5[2].startswith("0,200") and s5[3] == "0,500" and s5[4] == "0,526" and s5[6] == "81,5 %"
    assert s6[2].startswith("−0,100") and s6[6] == "96,9 %"  # пустой № 3 с Шарпом 0 лучшим Шарпом не считается
    assert "4,00 года" in razdel(sobrat(diap), 10)


def test_popravka_ne_zavisit_ot_hvosta_i_trebuet_tablicu(tmp_path):
    diap = postroit(tmp_path)
    assert "ещё не посчитано" in razdel(sobrat(diap), 10).split("Попытки по стратегиям")[1]
    _l6_po_godam(diap, s5_2026=False)
    a = razdel(sobrat(diap), 10)
    _l6_po_godam(diap, s5_2026=True)
    assert razdel(sobrat(diap), 10) == a


def test_ozhidaemyj_maksimum_rastet_s_chislom_popytok_i_p_dlya_nulya():
    import m_otchet_razbor as R
    s1, e1 = R._beta_max(2, 4.0)
    s2, e2 = R._beta_max(50, 4.0)
    assert s1 == pytest.approx(0.5) and e2 > e1 > 0
    assert R._verojatnost(0.0, 0.5, 1) == pytest.approx(0.5)  # Φ(0) = 0,5 при одной попытке
    assert R._verojatnost(5.0, 0.5, 50) < 1e-6


_PAR_ZAG = (["strategiya", "krug", "nomer", "ticker", "data_pereotbora", "mesto_v_ansamble", "nomer_konfiguracii", "bez_pozicii",
             "sig.filter_set", "sig.pivot_period", "sig.pivot_type", "rm._rm_type", "rm.breakeven_trigger", "rm.cooldown_bars",
             "rm.max_hold", "rm.sl_mult", "rm.time_decay", "rm.tp_mult", "ex.consec_entry", "ex.cooldown_bars", "ex.min_hold",
             "ex.min_strength"])


def _par(data, mesto=1, tiker="AFLT", min_hold="5", tp="0.3", strategiya="S5", krug="2", nomer="209", **dop):
    """Строка `m_luchshij_parametry.csv`: выход по ATR, у остальных ступеней — значения как в настоящем файле."""
    r = {"strategiya": strategiya, "krug": krug, "nomer": nomer, "ticker": tiker, "data_pereotbora": data,
         "mesto_v_ansamble": str(mesto), "nomer_konfiguracii": str(100 + mesto), "bez_pozicii": "нет", "sig.filter_set": "3",
         "sig.pivot_period": "monthly", "sig.pivot_type": "classic", "rm._rm_type": "atr", "rm.breakeven_trigger": "",
         "rm.cooldown_bars": "5", "rm.max_hold": "5", "rm.sl_mult": "0.75", "rm.time_decay": "False", "rm.tp_mult": tp,
         "ex.consec_entry": "2", "ex.cooldown_bars": "0", "ex.min_hold": min_hold, "ex.min_strength": "0.3"}
    r.update(dop)
    return r


def test_konfiguraciya_iz_stroki_slovami_i_pustoj_bezubytok_eto_net_triggera():
    s = PM.tekst_konfiguracii(PM.konfig_iz_stroki(_par("2022-01-01")))
    for x in ("уровни месячные классические, фильтры — набор 3", "цель 0,3 ATR, стоп 0,75 ATR", "не дольше 5 дн.",
              "без перевода стопа в безубыток", "минимальное удержание 5 дн.", "минимальная сила сигнала 0,3"):
        assert x in s
    assert not re.search(r"consec_entry|_rm_type|min_hold|vybor", s)  # внутренних имён в тексте нет


def test_parametry_po_datam_ne_skleivayut_konfiguracii_ansamblya():
    """Мутация «склейка конфигураций ансамбля»: на дату берётся конфигурация с места 1 целиком; значения мест 2…10 в ячейку не попадают.
    Место 1: удержание 5, цель 0,3; место 2: удержание 0, цель 1,5 — в тексте только первое. Остаток ансамбля — число, не поля."""
    stroki = [_par("2022-01-01", 1), _par("2022-01-01", 2, min_hold="0", tp="1.5"), _par("2022-01-01", 3, min_hold="0", tp="1.5")]
    tekst, ostalo = PM.parametry_po_datam(stroki)
    assert "минимальное удержание 5 дн." in tekst and "минимальное удержание 0 дн." not in tekst
    assert "цель 0,3 ATR" in tekst and "цель 1,5 ATR" not in tekst and ostalo == {2}
    # порядок строк в файле не важен: место определяется столбцом
    tekst2, _ = PM.parametry_po_datam(stroki[::-1])
    assert tekst2 == tekst


def test_parametry_neizvestnoe_znachenie_ne_pryachetsya_gody_slivayutsya_i_neizvestnyj_vyhod_otkaz():
    tekst, _ = PM.parametry_po_datam([_par("2022-01-01", **{"sig.pivot_type": "mystery"}), _par("2022-01-01", 2)])
    assert "pivot_type = mystery" in tekst
    tekst, _ = PM.parametry_po_datam([_par("2022-01-01"), _par("2022-04-01"), _par("2022-07-01", min_hold="0")])
    assert "С 1 января 2022 по 1 апреля 2022 (на каждом переотборе те же)" in tekst and "С 1 июля 2022:" in tekst
    with pytest.raises(PM.NeRazobrano):
        PM.parametry_po_datam([_par("2022-01-01", **{"rm._rm_type": "novyj"})])
    pusto, _ = PM.parametry_po_datam([{**_par("2022-01-01"), "mesto_v_ansamble": "", "bez_pozicii": "да"}])
    assert "позиций нет" in pusto


_TIK_ZAG = ["krug", "strategiya", "nomer", "ticker", "sharpe_torgovyj", "dohodnost_pct", "ekspoziciya_pct", "vhodov_za_period",
            "dnej_v_pozicii", "parametry_po_periodam", "pravilo"]


def _tik(krug, s, nomer, tiker="AFLT", sharpe="0.4321"):
    return {"krug": krug, "strategiya": s, "nomer": nomer, "ticker": tiker, "sharpe_torgovyj": sharpe, "dohodnost_pct": "1.5",
            "ekspoziciya_pct": "0.2", "vhodov_za_period": "3", "dnej_v_pozicii": "7", "parametry_po_periodam": "", "pravilo": "Д-010"}


def test_luchshij_po_tikeram_chetyre_tablicy_i_yacheyka_parametrov_iz_fajla(tmp_path):
    """Лучший по мере S5 — круг 1, № 02 (мера 80 %; № 201 с той же мерой старше по номеру), S6 — круг 2, № 201 (90 % против 105 %);
    выбранный по 2018–2021 — круг 2, № 201 у обеих. Ячейка параметров сверяется с файлом параметров: AFLT, место 1, удержание 5
    (пример аналитика № 209). Таблицы по тикерам для № 201 нет — явная строка."""
    k2 = [stroka(2, 201, s, [0.2, 2.0, 1.0, 1.0, -2.0, 50.0], vhodov=50, pustoj="нет", sharpe_ew_2018_2021="0.9",
                 vhodov_vsego_2018_2021="30") for s in ("S5", "S6")]
    diap = postroit(tmp_path, krug2=k2)
    zapisat(diap / "tables" / "m_luchshij_po_tikeram.csv", _TIK_ZAG, [_tik("1", "S5", "2")])
    zapisat(diap / "tables" / "m_luchshij_parametry.csv", _PAR_ZAG,
            [_par("2022-01-01", 1, krug="1", nomer="2"), _par("2022-01-01", 2, krug="1", nomer="2", min_hold="0")])
    # основной отчёт: только какие варианты лучшие (без таблиц по тикерам — они по пределу длины в приложении, раздел П4)
    t7 = razdel(sobrat(diap), 7)
    assert "S5 — круг 1, № 02" in t7 and "S6 — круг 2, № 201" in t7 and "| AFLT |" not in t7 and "раздел П4" in t7
    p4 = M.sobrat_prilozhenie(diap).split("## П4.")[1].split("## П5.")[0]
    for zagolovok in ("S5, лучший по мере (круг 1, № 02)", "S6, лучший по мере (круг 2, № 201)",
                      "S5, выбран по 2018–2021 (круг 2, № 201)", "S6, выбран по 2018–2021 (круг 2, № 201)"):
        assert f"**{zagolovok}**" in p4
    s5 = p4.split("**S5, лучший по мере (круг 1, № 02)**")[1].split("**S6, лучший")[0]
    assert "| AFLT | 0,432 | 1,50 | 0,20 | 3 | 7 | С 1 января 2022:" in s5 and "минимальное удержание 5 дн." in s5
    assert "минимальное удержание 0 дн." not in s5 and "В ансамбле ещё конфигураций: 1" in s5
    assert "нет строк варианта (круг 2, № 201)" in p4  # таблица по тикерам для выбранного по 2018–2021 ещё не посчитана
    assert "для выбранных по 2018–2021 (круг 2, № 201, S5; круг 2, № 201, S6: нет строк" in razdel(sobrat(diap), 11)  # и в «не сделано»


def test_pustoj_variant_ne_pokazyvaetsya_kak_luchshij_v_razdele_7(tmp_path):
    """Строки таблицы по тикерам для пустого № 3 (S6) есть, но пустой лучшим не считается (Д-010): таблицы S6 по нему нет."""
    diap = postroit(tmp_path)
    zapisat(diap / "tables" / "m_luchshij_po_tikeram.csv", _TIK_ZAG, [_tik("1", "S6", "3", sharpe="0")])
    t7 = razdel(sobrat(diap), 7)
    assert "S6 — круг 1, № 03" not in t7 and "S6 — круг 1, № 02" in t7
    p4 = M.sobrat_prilozhenie(diap).split("## П4.")[1].split("## П5.")[0]
    assert "**S6, лучший по мере (круг 1, № 03)**" not in p4 and "**S6, лучший по мере (круг 1, № 02)**" in p4


def test_razdel_7_ne_bolshe_treti_otcheta(tmp_path):
    diap = postroit(tmp_path)
    zapisat(diap / "tables" / "m_luchshij_po_tikeram.csv", _TIK_ZAG, [_tik("1", s, "2", tk) for s in ("S5", "S6") for tk in "ABCDEF"])
    t = sobrat(diap)
    assert len(razdel(t, 7).splitlines()) * 3 <= len(t.splitlines())
    assert "| A |" not in razdel(t, 7) and "| A |" in M.sobrat_prilozhenie(diap)  # таблицы по тикерам — в приложении


def test_neizvestnye_tablicy_kruga9_vyvodyatsya_kak_est(tmp_path):
    diap = postroit(tmp_path)
    zapisat(diap / "tables" / "m_hvost.csv", ["pokazatel", "znachenie"], [{"pokazatel": "x", "znachenie": "0.123456"}])
    zapisat(diap / "tables" / "m_ustojch_novaya.csv", ["a"], [{"a": "7.5"}])
    t9 = razdel(sobrat(diap), 9)
    pril = M.sobrat_prilozhenie(diap)
    assert "0,123" in pril and "### Хвост: 05.01–03.02.2026 (27 сессий): только смотреть, по нему ничего не выбиралось" in pril  # таблицы — в приложении
    assert "### Второй период и хвост" in t9 and "Второй период — ещё не посчитано" in t9  # в основном — одна строка, второй период не посчитан
    assert "### Устойчивость: другие таблицы" in pril and "7,500" in pril  # неизвестная таблица устойчивости не теряется (приложение)
    assert "### Устойчивость: выводы по четырём вариантам" in t9
    for zagolovok in ("Второй период: 2022 — 03.02.2026", "Устойчивость: Шарп по годам 2022–2025", "Устойчивость: без каждой бумаги по очереди",
                      "Устойчивость: сдвиг параметров на один шаг сетки", "Устойчивость: бутстрап по дням",
                      "Устойчивость: исполнение сигнала дня d по закрытию дня d+1"):
        assert f"### {zagolovok}" in pril
    assert "правил" not in t9.split("### Второй период и хвост")[0].lower()  # без ссылки на правило, которое отсрочку не предписывает


def test_real_tablicy_sobirayutsya():
    """Дымовая проверка на настоящих таблицах (только чтение): 12 разделов; дат после 03.02.2026 нет; в текст попадают только
    даты второго периода и хвоста до 03.02.2026."""
    t = M.sobrat()
    assert re.findall(r"^## (\d+)\. ", t, re.M) == [str(i) for i in range(14)]
    assert all(d <= "2026-02-03" for d in re.findall(r"\b2026-\d\d-\d\d\b", t))
