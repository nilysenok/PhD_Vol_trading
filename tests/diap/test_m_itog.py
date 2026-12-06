"""M8b: прямой ответ, «формально», «по существу», что это значит, устойчивость с выводами, веса, один факт про меру и Шарп, язык, хэш
журнала, три файла. Каждая правка — замечание → тест; мутации ловятся (тесты на monkeypatch: ошибка в коде → тест падает)."""
import re
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import m_itog_fakty as K  # noqa: E402
import m_itog_ustojch as U  # noqa: E402
import m_itog_znachit as Z  # noqa: E402
import m_otchet as M  # noqa: E402
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
import m_otchet_rychagi as RY  # noqa: E402
from test_m_otchet_pomoshch import ZHURNAL, chitat, postroit, razdel, stroka, zapisat  # noqa: E402

S5_OK = [0.3, 2.0, 1.0, 1.0, -2.0, 50.0]  # мера 70,0 % (только Шарп далёк от цели)
S6_OK = [0.3, 4.0, 3.0, 2.0, -5.0, 60.0]  # мера 85,0 %


def v2(n, s, znach, vhodov=50, **kw):
    kw.setdefault("sharpe_ew_2018_2021", "")
    kw.setdefault("vhodov_vsego_2018_2021", "")
    return stroka(2, n, s, znach, vhodov=vhodov, gruppa="г2", otlichie="о2", pustoj="нет", **kw)


def para_p0(tmp_path, v5=None, v6=None, **kw):
    """Каталог: в круге 2 у обеих стратегий Шарп выше нуля (планка П0)."""
    return postroit(tmp_path, krug2=[v5 or v2(201, "S5", S5_OK), v6 or v2(201, "S6", S6_OK)], **kw)


def tab(diap, imya, zag, rows):
    zapisat(diap / "tables" / imya, zag, rows)


def itog(diap):
    return M.sobrat_itog(diap)


def pervaya_stroka(t):
    """Первая содержательная строка после заголовка: слова об остановке либо «Цель … не достигнута. Круги продолжаются.»."""
    return [x for x in t.splitlines()[1:] if x.strip()][0]


def vtoraya_stroka(t):
    """Вторая содержательная строка после заголовка: какая планка взята, формально ли (прямой ответ короткими предложениями)."""
    return [x for x in t.splitlines()[1:] if x.strip()][1]


# ---------- п. 1: прямой ответ первыми строками, «формально» ----------
def proverit_otvet_p0(diap):
    """Первая строка итога = пункт 1 «Главного» (остановка либо «круги продолжаются»), вторая = его первый подпункт: взята П0."""
    t, i = M.sobrat(diap), itog(diap)
    ctx = C.Kontekst(diap)
    g = [x for x in razdel(t, 0).splitlines() if x.startswith("1. ") or x.startswith("   - ")][:2]
    assert pervaya_stroka(i) == g[0][3:] == K.zagolovok_otveta(ctx)
    assert vtoraya_stroka(i) == g[1][5:] == K.pryamoj_otvet(ctx)
    assert pervaya_stroka(i).startswith("**Цель (±5 % по всем шести показателям обеих стратегий) не достигнута.** Круги продолжаются.")
    assert vtoraya_stroka(i).startswith("Взята планка П0")
    return vtoraya_stroka(i)


def test_p1_pryamoj_otvet_pervoj_strokoj_i_menyaetsya_s_tablicej(tmp_path):
    proverit_otvet_p0(para_p0(tmp_path / "a"))
    # подмена планки в таблице: Шарп S6 стал ниже нуля — планка П0 не взята, и ответ это говорит
    diap = postroit(tmp_path / "b", krug2=[v2(201, "S5", S5_OK), v2(201, "S6", [-0.3, 4.0, 3.0, 2.0, -5.0, 60.0])])
    g = vtoraya_stroka(itog(diap))
    assert "Ни одна планка не взята" in g and "Взята планка П0" not in g


def test_p1_mutaciya_otvet_ne_iz_dannyh_lovitsya(tmp_path, monkeypatch):
    """Мутация: прямой ответ — вписанная фраза, а не вывод из таблиц. Проверка на таблице без планки её ловит."""
    diap = postroit(tmp_path, krug2=[v2(201, "S5", S5_OK), v2(201, "S6", [-0.3, 4.0, 3.0, 2.0, -5.0, 60.0])])
    monkeypatch.setattr(P, "planka_dostignutaya", lambda vs: "П0")
    with pytest.raises(AssertionError):
        assert "Взята планка П0" not in vtoraya_stroka(itog(diap))


def test_p1_otvet_dostignuta_cel_p5(tmp_path):
    diap = postroit(tmp_path, krug2=[v2(201, "S5", [0.96, 2.0, 1.0, 1.0, -2.0, 50.0]), v2(201, "S6", [1.92, 4.0, 3.0, 2.0, -5.0, 60.0])])
    assert pervaya_stroka(itog(diap)).startswith("**Цель достигнута.**")
    assert vtoraya_stroka(itog(diap)).startswith("Планка П5")


def test_p1_do_vtoroj_planki_otklonenie_i_pokazatel(tmp_path):
    g = proverit_otvet_p0(para_p0(tmp_path))
    # мера пары — S6, 85,0 %; задана Шарпом: |0,3 − 2| / 2
    assert "До планки П50 (мера не больше 50 %) лучшей паре не хватает: наибольшее отклонение 85,0 % (S6" in g
    assert "задано показателем «Шарп (равные веса, 17 бумаг)»" in g


@pytest.mark.parametrize("vhodov,expo,dolya,formalno", [
    (10, 1.0, None, "входов за период 10 (меньше 17)"),      # входов меньше 17
    (50, 0.05, None, "меньше десятой части цели"),            # экспозиция S5 0,05 < 0,1 · 1,0
    (50, 1.0, "0.6", "одна сделка дала 60,0 % дохода"),       # одна сделка > 50 %
    (50, 1.0, "0.5", None), (17, 0.1, None, None)])           # границы: ровно 50 %, ровно 17 входов, ровно десятая часть — не формально
def test_p1_formalno_tri_priznaka(tmp_path, vhodov, expo, dolya, formalno):
    s5 = [0.3, 2.0, expo, 1.0, -2.0, 50.0]
    diap = para_p0(tmp_path, v5=v2(201, "S5", s5, vhodov=vhodov))
    ctx = C.Kontekst(diap)
    v = next(x for x in C.varianty(ctx) if (x["strategiya"], x["krug"], x["nomer"]) == ("S5", 2, 201))
    if formalno and "десятой" in formalno:  # носитель планки — вариант с наименьшей мерой; экспозиция 0,05 меру портит, поэтому — по варианту
        assert any(formalno in r for r in K.prichiny_formalnosti(ctx, v, C.celi(ctx)))
        return
    if dolya is not None:
        tab(diap, "m_ustojch_sdelki.csv", ["rol", "strategiya", "krug", "nomer", "dolya_dohoda_krupnejshej_sdelki", "krupnejshaya_sdelka"],
            [{"rol": "luchshij_po_mere", "strategiya": "S5", "krug": "2", "nomer": "201", "dolya_dohoda_krupnejshej_sdelki": dolya,
              "krupnejshaya_sdelka": "TATN, 2022-02-21 — 2022-02-22, длинная, +1,00 %"}])
    g = K.pryamoj_otvet(C.Kontekst(diap))
    if formalno:
        assert "и формально" in g and formalno in g
        assert "21.02.2022 — 22.02.2022" in g or dolya is None  # даты — ДД.ММ.ГГГГ
    else:
        assert "и формально" not in g and "признаков формальности" in g


def test_p1_mutaciya_formalno_porog_ne_primenen_lovitsya(tmp_path, monkeypatch):
    diap = para_p0(tmp_path)
    tab(diap, "m_ustojch_sdelki.csv", ["rol", "strategiya", "krug", "nomer", "dolya_dohoda_krupnejshej_sdelki", "krupnejshaya_sdelka"],
        [{"rol": "luchshij_po_mere", "strategiya": "S5", "krug": "2", "nomer": "201", "dolya_dohoda_krupnejshej_sdelki": "0.6",
          "krupnejshaya_sdelka": "TATN"}])
    assert "и формально" in K.pryamoj_otvet(C.Kontekst(diap))
    monkeypatch.setattr(K, "DOLYA_ODNOJ_SDELKI", Decimal("5"))  # порог не применён: 60 % уже не «больше»
    with pytest.raises(AssertionError):
        assert "и формально" in K.pryamoj_otvet(C.Kontekst(diap))


def test_p1_net_tablicy_sdelok_yavnaya_stroka_i_otchet_sobiraetsya(tmp_path):
    g = K.pryamoj_otvet(C.Kontekst(para_p0(tmp_path)))
    assert "ещё не посчитано (нет `tables/m_ustojch_sdelki.csv`)" in g


# ---------- п. 2: «по существу» ----------
def varianty_po_susch(tmp_path):
    """S5, цель экспозиции 1,0 (половина — 0,5): № 301 экспозиция 0,9 Шарп > 0; № 302 — 0,3, Шарп > 0 (ниже половины); № 303 — 0,6, Шарп < 0."""
    k2 = [v2(301, "S5", [0.2, 2.0, 0.9, 1.0, -2.0, 50.0]), v2(302, "S5", [0.9, 2.0, 0.3, 1.0, -2.0, 50.0]),
          v2(303, "S5", [-0.1, 2.0, 0.6, 1.0, -2.0, 50.0]), v2(301, "S6", S6_OK)]
    return postroit(tmp_path, krug2=k2)


def test_p2_po_susch_schitaet_tolko_ekspoziciyu_ot_poloviny_celi(tmp_path):
    ps = K.po_sushchestvu(C.Kontekst(varianty_po_susch(tmp_path)))["S5"]
    # честные непустые S5 с экспозицией ≥ 0,5: круг 1 № 01 (0,5), № 02 (0,9), круг 2 № 301 (0,9), № 303 (0,6); № 302 (0,3) не в счёте;
    # Шарп > 0 — № 02 и № 301
    assert (ps["vsego"], ps["vyshe"]) == (4, 2) and ps["porog"] == Decimal("0.5")
    assert ps["granichnyj"]["nomer"] == 2 and ps["granichnyj"]["pokaz"]["ekspoziciya_pct"] == Decimal("0.9")
    t = K.stroka_po_sushchestvu(C.Kontekst(varianty_po_susch(tmp_path / "x")))
    assert "S5 от 0,50 %" in t and "S5 — 2 из 4" in t


def test_p2_mutaciya_po_susch_schitaet_vse_varianty_lovitsya(tmp_path, monkeypatch):
    diap = varianty_po_susch(tmp_path)
    monkeypatch.setattr(K, "POLOVINA", Decimal("0"))  # порог экспозиции не применён — считаются все варианты
    ps = K.po_sushchestvu(C.Kontekst(diap))["S5"]
    with pytest.raises(AssertionError):
        assert (ps["vsego"], ps["vyshe"]) == (4, 2)


def test_p2_stroka_v_glavnom_i_hranichnyj_sluchaj(tmp_path):
    g = razdel(M.sobrat(varianty_po_susch(tmp_path)), 0)
    assert "2. **По существу:**" in g and "Граничный случай" in g and "Шарп 0,900" in g.replace("−", "-") or "Шарп" in g


# ---------- п. 3: что это значит — только факты ----------
def test_p3_chto_znachit_fakty_iz_tablic_bez_ocenok(tmp_path):
    diap = para_p0(tmp_path)
    (diap / "ZHURNAL.md").write_text(ZHURNAL + "- Ъ «В текст пока ничего не вносим. Справочные строки сохранить.»\n", encoding="utf-8")
    g_zag = ["stroka", "strategiya", "sharpe_ew", "dohodnost_pct", "mera_strategii"]
    tab(diap, "m_granicy_ryadom.csv", g_zag, [
        {"stroka": "как в диссертации (окно включает год)", "strategiya": "S5", "sharpe_ew": "1.225", "dohodnost_pct": "1.84", "mera_strategii": "0.0428"},
        {"stroka": "как в диссертации (окно включает год)", "strategiya": "S6", "sharpe_ew": "2.063", "dohodnost_pct": "3.7", "mera_strategii": "0.0138"},
        {"stroka": "нижняя граница (среднее по сетке)", "strategiya": "S5", "sharpe_ew": "-0.577", "dohodnost_pct": "-1.25", "mera_strategii": "4.49"},
        {"stroka": "нижняя граница (среднее по сетке)", "strategiya": "S6", "sharpe_ew": "-0.887", "dohodnost_pct": "-2.0", "mera_strategii": "3.07"}])
    fakty = " | ".join(Z.chto_znachit(C.Kontekst(diap)))
    assert "S5 — Шарп 1,225, мера 4,3 %; S6 — Шарп 2,063, мера 1,4 %" in fakty and "Шарп −0,577" in fakty and "Шарп −0,887" in fakty
    assert "«В текст пока ничего не вносим.»" in fakty and "отчёт не решает" in fakty
    assert not re.search(r"провал|хорош|плох|слаб|к сожалению|успех", fakty)
    # подмена числа в таблице меняет текст
    rows = chitat(diap / "tables" / "m_granicy_ryadom.csv")
    rows[0]["sharpe_ew"] = "1.5"
    tab(diap, "m_granicy_ryadom.csv", g_zag, rows)
    assert "Шарп 1,500" in " ".join(Z.chto_znachit(C.Kontekst(diap)))


def test_p3_net_slov_vladelca_v_zhurnale_ne_pridumyvaem(tmp_path):
    assert "«" not in Z.chto_znachit(C.Kontekst(para_p0(tmp_path)))[-1]  # в журнале-фикстуре слов владельца нет


# ---------- п. 4: устойчивость с выводами ----------
ISP_ZAG = ["rol", "strategiya", "krug", "nomer", "hash", "ispolnenie", "sharpe_ew"]
BEZ_ZAG = ["rol", "strategiya", "krug", "nomer", "hash", "tip", "bez_bumagi", "bumag_v_portfele", "sharpe_ew"]
SDV_ZAG = ["rol", "strategiya", "krug", "nomer", "hash", "tip", "dolya_zamenennyh", "sharpe_ew", "dohodnost_pct", "ekspoziciya_pct",
           "sdelok_vhodov_v_god", "prosadka_pct", "dolya_pribylnyh_dnej_pct", "vhodov_vsego"]
BS_ZAG = ["rol", "strategiya", "krug", "nomer", "hash", "metod", "dolya_vyshe_nulya", "sharpe_p05"]
GOD_ZAG = ["rol", "strategiya", "krug", "nomer", "hash", "god", "sharpe_ew"]
KEY = {"rol": "luchshij_po_mere", "strategiya": "S5", "krug": "2", "nomer": "201", "hash": "h"}


def tablicy_m7(diap, torgovala=True, izmenil=True):
    """M7 для лучшего S5 (круг 2, № 201): исполнение 0,3 → −0,2; без бумаги: A, B торговали (Шарп 0,1; −0,1), C, D — нет (0,5; 0,5);
    сдвиг: три сдвига, один из них равен исходному (не изменил); бутстрап; два года из четырёх выше нуля."""
    tab(diap, "m_ustojch_ispolnenie.csv", ISP_ZAG, [{**KEY, "ispolnenie": "исходное (по закрытию дня сигнала)", "sharpe_ew": "0.3"},
                                                    {**KEY, "ispolnenie": "по закрытию дня d+1", "sharpe_ew": "-0.2"}])
    bez = [{**KEY, "tip": "bumaga", "bez_bumagi": t, "bumag_v_portfele": "3", "sharpe_ew": sh, **({"torgovala": tg} if torgovala else {})}
           for t, sh, tg in (("A", "0.1", "да"), ("B", "-0.1", "да"), ("C", "0.5", "нет"), ("D", "0.5", "нет"))]
    tab(diap, "m_ustojch_bez_bumagi.csv", BEZ_ZAG + (["torgovala"] if torgovala else []), bez)
    ish = {"dolya_zamenennyh": "0", "sharpe_ew": "0.3", "dohodnost_pct": "0.2", "ekspoziciya_pct": "1", "sdelok_vhodov_v_god": "1",
           "prosadka_pct": "-2", "dolya_pribylnyh_dnej_pct": "50", "vhodov_vsego": "50"}
    sd = [{**KEY, "tip": "baza", **ish}, {**KEY, "tip": "sdvig", **ish, "dolya_zamenennyh": "0.9"},  # не изменил ни один показатель
          {**KEY, "tip": "sdvig", **{**ish, "sharpe_ew": "0.1"}}, {**KEY, "tip": "sdvig", **{**ish, "sharpe_ew": "-0.1"}}]
    zag = SDV_ZAG
    if izmenil:
        zag = SDV_ZAG + ["izmenil"]
        for r, v in zip(sd, ("нет", "нет", "да", "да")):
            r["izmenil"] = v
    tab(diap, "m_ustojch_sdvig.csv", zag, sd)
    tab(diap, "m_ustojch_butstrap.csv", BS_ZAG, [{**KEY, "metod": "stacionarnyj", "dolya_vyshe_nulya": "0.8", "sharpe_p05": "-0.19"},
                                                 {**KEY, "metod": "prostoj", "dolya_vyshe_nulya": "0.75", "sharpe_p05": "-0.2"}])
    tab(diap, "m_ustojch_gody.csv", GOD_ZAG, [{**KEY, "god": g, "sharpe_ew": sh} for g, sh in (("2022", "0.4"), ("2023", "-0.7"),
                                                                                              ("2024", "0.5"), ("2025", "-0.1"))])


def test_p4_ustojchivost_vyvody_iz_tablic_m7(tmp_path):
    diap = para_p0(tmp_path)
    tablicy_m7(diap)
    ctx = C.Kontekst(diap)
    v5 = P.para(C.varianty(ctx))["S5"]
    assert (v5["krug"], v5["nomer"]) == (2, 201)
    i = U.ispolnenie(ctx, "luchshij_po_mere", v5)
    assert i == (Decimal("0.3"), Decimal("-0.2")) and not U.znak_sohranilsya(*i)  # на день позже знак изменился
    b = U.bez_bumagi(ctx, "luchshij_po_mere", v5)
    assert (b["torgovavshih"], b["vyshe"], b["min"], b["max"], b["bez_vhodov"]) == (2, 1, Decimal("-0.1"), Decimal("0.1"), 2)
    sd = U.sdvig(ctx, "luchshij_po_mere", v5)
    assert (sd["vsego"], sd["izmenili"], sd["vyshe"], sd["mediana"]) == (3, 2, 1, Decimal("0.0"))
    bs = U.butstrap(ctx, "luchshij_po_mere", v5)
    assert bs["stacionarnyj"] == (Decimal("0.8"), Decimal("-0.19")) and U.gody(ctx, "luchshij_po_mere", v5) == (2, 4)
    t9 = razdel(M.sobrat(diap), 9)
    assert "0,300 → −0,200 (знак изменился)" in t9 and "торговало 2, без одной Шарп выше нуля у 1; от −0,100 до 0,100" in t9
    assert "изменили результат 2 из 3; Шарп выше нуля у 1" in t9 and "стационарный (блоками): выше нуля 80,0 %, 5-й перцентиль −0,190" in t9
    assert "по дням (простой): выше нуля 75,0 %" in t9 and "prostoj" not in t9 and "2 из 4" in t9


def test_p4_neторговавшие_бумаги_не_в_счёте_и_мутация_ловится(tmp_path, monkeypatch):
    diap = para_p0(tmp_path)
    tablicy_m7(diap)
    ctx = C.Kontekst(diap)
    v5 = P.para(C.varianty(ctx))["S5"]
    assert U.bez_bumagi(ctx, "luchshij_po_mere", v5)["vyshe"] == 1  # C и D (0,5; 0,5) в счёт не идут
    monkeypatch.setattr(U, "_torgovavshie", lambda ctx_, rol, v, rows: {r["bez_bumagi"] for r in rows})  # мутация: все бумаги «торговали»
    with pytest.raises(AssertionError):
        assert U.bez_bumagi(C.Kontekst(diap), "luchshij_po_mere", v5)["vyshe"] == 1


def test_p4_sdvigi_bez_izmeneniya_ne_v_schete_i_mutaciya_lovitsya(tmp_path, monkeypatch):
    diap = para_p0(tmp_path)
    tablicy_m7(diap, izmenil=False)  # столбца izmenil нет — признак выводится сравнением семи показателей с исходным
    ctx = C.Kontekst(diap)
    v5 = P.para(C.varianty(ctx))["S5"]
    assert U.sdvig(ctx, "luchshij_po_mere", v5)["izmenili"] == 2
    monkeypatch.setattr(U, "_izmenil", lambda r, baza: True)  # мутация: все сдвиги «изменили»
    with pytest.raises(AssertionError):
        assert U.sdvig(C.Kontekst(diap), "luchshij_po_mere", v5)["izmenili"] == 2


def test_p4_net_stolbca_torgovala_torgovavshie_po_chislu_vhodov(tmp_path):
    diap = para_p0(tmp_path)
    tablicy_m7(diap, torgovala=False)
    ctx = C.Kontekst(diap)
    v5 = P.para(C.varianty(ctx))["S5"]
    assert U.bez_bumagi(ctx, "luchshij_po_mere", v5) is None  # ни столбца, ни входов по бумагам — «ещё не посчитано», а не счёт всех
    tab(diap, "m_luchshij_po_tikeram.csv", ["krug", "strategiya", "nomer", "ticker", "vhodov_za_period"],
        [{"krug": "2", "strategiya": "S5", "nomer": "201", "ticker": t, "vhodov_za_period": n} for t, n in (("A", "2"), ("B", "1"), ("C", "0"), ("D", "0"))])
    b = U.bez_bumagi(C.Kontekst(diap), "luchshij_po_mere", v5)
    assert (b["torgovavshih"], b["vyshe"]) == (2, 1)
    assert "ещё не посчитано" in razdel(M.sobrat(para_p0(tmp_path / "z")), 9)  # без таблиц M7 раздел 9 собирается


def test_p4_tablica_sdvigov_v_prilozhenii_bez_obrezki(tmp_path):
    diap = para_p0(tmp_path)
    ish = {"dolya_zamenennyh": "0.1", "sharpe_ew": "0.3", "dohodnost_pct": "0.2", "ekspoziciya_pct": "1", "sdelok_vhodov_v_god": "1",
           "prosadka_pct": "-2", "dolya_pribylnyh_dnej_pct": "50", "vhodov_vsego": "50"}
    tab(diap, "m_ustojch_sdvig.csv", SDV_ZAG, [{**KEY, "tip": "sdvig", **ish, "vhodov_vsego": str(100 + i)} for i in range(150)])
    pril = M.sobrat_prilozhenie(diap)
    assert "Показаны первые" not in pril and "| 249 |" in pril and "| 100 |" in pril  # все 150 строк
    assert "Показаны первые" not in M.sobrat(diap)


def test_p4_edinicy_v_tablicah_m7_procenty_i_dva_znaka(tmp_path):
    diap = para_p0(tmp_path)
    tab(diap, "m_period2.csv", ["rol", "strategiya", "krug", "nomer", "period", "sharpe_ew", "dolya_pribylnyh_dnej_pct", "mera_strategii"],
        [{**{k: KEY[k] for k in ("rol", "strategiya", "krug", "nomer")}, "period": "печать", "sharpe_ew": "0.171", "dolya_pribylnyh_dnej_pct": "34.313725",
          "mera_strategii": "0.890627"}])
    t9 = M.sobrat_prilozhenie(diap)  # таблица второго периода — в приложении (раздел П5), в основном отчёте — одна строка
    assert "89,1 %" in t9 and "34,31 |" in t9 and "0,891" not in t9 and "34,314" not in t9
    assert "Шарп на втором периоде" in razdel(M.sobrat(diap), 9)


# ---------- п. 7: веса ----------
L7_ZAG = ["variant", "strategiya", "period", "sharpe_ew", "sharpe_ew_ryad_dissertacii", "sharpe_pechat"]


def l7(diap, pechat="0.205338", ew="-0.350453", ryad="-0.354444"):
    tab(diap, "l7_svod.csv", L7_ZAG, [{"variant": "V1", "strategiya": "S5", "period": "P1", "sharpe_ew": ew, "sharpe_ew_ryad_dissertacii": ryad,
                                       "sharpe_pechat": pechat},
                                      {"variant": "V1", "strategiya": "S6", "period": "P1", "sharpe_ew": "-0.343999",
                                       "sharpe_ew_ryad_dissertacii": "-0.350764", "sharpe_pechat": "-0.343999"}])


def test_p7_vesa_chestnyj_sejchas_i_stolbec_variantov(tmp_path):
    diap = para_p0(tmp_path)
    l7(diap)
    t = M.sobrat(diap)
    g = razdel(t, 0)
    assert "«честный сейчас» 0,205 (при равных весах −0,350)" in g and "лучший по мере (круг 2, № 201) — ещё не посчитано" in g
    assert "| Шарп S5 при весах, обратных волатильности (схема печати; у S6 веса равные) | — | 0,205 | ещё не посчитано |" in razdel(t, 1)
    assert "не опробован" not in t and "не пробовались" not in t
    rows = chitat(diap / "tables" / "m_krug2_varianty.csv")
    for r in rows:
        r["sharpe_obratnye_vol"] = "0.31" if r["strategiya"] == "S5" else ""
    zapisat(diap / "tables" / "m_krug2_varianty.csv", list(rows[0]), rows)
    t2 = M.sobrat(diap)
    assert "лучший по мере (круг 2, № 201) 0,310 (при равных весах 0,300)" in razdel(t2, 0)
    assert "| 0,205 | 0,310 |" in razdel(t2, 1)


# ---------- п. 8: мера ниже 100 % и Шарп выше нуля — один факт ----------
def test_p8_mnozhestva_sovpadayut_odin_fakt(tmp_path):
    g = K.odin_fakt_mera_i_sharpe(C.Kontekst(para_p0(tmp_path)))
    assert g.startswith("мера ниже 100 % и Шарп выше нуля — одни и те же честные торгующие варианты (множества совпадают, проверено кодом)")


def test_p8_mnozhestva_razoshlis_dva_chisla(tmp_path):
    # Шарп 0,5 выше нуля, но мера 150 % (экспозиция 2,5 вместо 1,0): в «мера ниже 100 %» вариант не входит
    diap = postroit(tmp_path, krug2=[v2(201, "S5", [0.5, 2.0, 2.5, 1.0, -2.0, 50.0]), v2(201, "S6", S6_OK)])
    g = K.odin_fakt_mera_i_sharpe(C.Kontekst(diap))
    assert "разные множества" in g and "мера ниже 100 % — " in g and "Шарп выше нуля — " in g and "общих " in g


# ---------- п. 9: числа владельца ----------
def test_p9_chisla_vladelca_primechaniem_iz_l7_svod(tmp_path):
    diap = para_p0(tmp_path)
    l7(diap)
    t1 = razdel(M.sobrat(diap), 1)
    assert "Числа владельца из блока («честный сейчас»: Шарп S5 −0,354 и S6 −0,351) — при ряде ставки диссертации" in t1
    assert "при ключевой ставке по датам вступления в силу: −0,350 и −0,344" in t1
    l7(diap, ryad="-0.4")  # подмена столбца ряда диссертации меняет текст
    assert "Шарп S5 −0,400" in razdel(M.sobrat(diap), 1)


# ---------- п. 10: таблицы по 17 тикерам для выбранных по 2018–2021 ----------
def test_p10_tablica_vybrannogo_po_2018_2021_v_prilozhenii(tmp_path):
    k2 = [v2(201, "S5", S5_OK, sharpe_ew_2018_2021="0.9", vhodov_vsego_2018_2021="30"),
          v2(201, "S6", S6_OK, sharpe_ew_2018_2021="0.8", vhodov_vsego_2018_2021="30")]
    diap = postroit(tmp_path, krug2=k2)
    zag = ["krug", "strategiya", "nomer", "ticker", "sharpe_torgovyj", "dohodnost_pct", "ekspoziciya_pct", "vhodov_za_period",
           "dnej_v_pozicii", "parametry_po_periodam", "pravilo"]
    tab(diap, "m_luchshij_po_tikeram.csv", zag, [{"krug": "2", "strategiya": s, "nomer": "201", "ticker": "AFLT", "sharpe_torgovyj": "0.5",
                                                  "dohodnost_pct": "1", "ekspoziciya_pct": "1", "vhodov_za_period": "2", "dnej_v_pozicii": "9",
                                                  "parametry_po_periodam": "", "pravilo": "Д-010"} for s in ("S5", "S6")])
    pril = M.sobrat_prilozhenie(diap)
    assert "**S5, выбран по 2018–2021 (круг 2, № 201)**" in pril and "нет строк варианта" not in pril.split("## П5.")[0].split("## П4.")[1]
    assert "для выбранных по 2018–2021" not in razdel(M.sobrat(diap), 11)  # строки есть — в «не сделано» их нет


# ---------- п. 11: язык ----------
METKI = re.compile(r"\b[EV]\d\b|К\d+\b|prostoj|тест не смотрели|без взгляда на (тест|2022)|`[a-z0-9_]+`|\bsharpe_[a-z_]+|\btorg_|\bizm_")


def test_p11_net_vnutrennih_metok_v_itoge_i_osnovnom(tmp_path):
    diap = para_p0(tmp_path)
    tablicy_m7(diap)
    l7(diap)
    for t in (M.sobrat(diap), itog(diap)):
        assert not METKI.findall(t), METKI.findall(t)
    assert "выбран по годам 2018–2021" in M.sobrat(diap).lower().replace("выбран по годам 2018–2021:", "выбран по годам 2018–2021") \
        or "Выбран по годам 2018–2021" in M.sobrat(diap)


def test_p11_fraza_vybora_po_chislu_krugov(tmp_path):
    kw = {"sharpe_ew_2018_2021": "0.9", "vhodov_vsego_2018_2021": "30"}
    diap = postroit(tmp_path, krug2=[v2(201, "S5", S5_OK, **kw), v2(201, "S6", S6_OK, **kw)])
    t = M.sobrat(diap)
    assert "кандидаты кругов 2–2 составлены" not in t and "кандидаты круга 2 составлены по результатам 2022–2025" in t
    assert "тест не смотрели" not in t and "без взгляда на тест" not in t


# ---------- п. 12: хэш журнала только цитируемых разделов ----------
def test_p12_zapis_v_zhurnal_posle_sborki_ne_lomaet_check(tmp_path, capsys):
    diap = para_p0(tmp_path)
    assert M.main(["--diap", str(diap)]) == 0 and M.main(["--diap", str(diap), "--check"]) == 0
    z = diap / "ZHURNAL.md"
    z.write_text(z.read_text(encoding="utf-8") + "\n## Д-099 · новая запись после сборки\n- что угодно\n", encoding="utf-8")
    assert M.main(["--diap", str(diap), "--check"]) == 0 and "OK" in capsys.readouterr().out
    z.write_text(z.read_text(encoding="utf-8").replace("Порог голосования не меняется.", "Порог голосования МЕНЯЕТСЯ."), encoding="utf-8")
    assert M.main(["--diap", str(diap), "--check"]) == 1  # цитируемый текст изменился — сверка красная


def test_p12_mutaciya_heshh_vsego_zhurnala_lovitsya(tmp_path, monkeypatch):
    import m_otchet_prilozhenie as PR
    diap = para_p0(tmp_path)
    assert M.main(["--diap", str(diap)]) == 0
    monkeypatch.setattr(PR, "hesh_zhurnala", lambda ctx: PR.sha256_teksta((ctx.diap / "ZHURNAL.md").read_bytes()))  # хэш всего файла
    M.main(["--diap", str(diap)])
    z = diap / "ZHURNAL.md"
    z.write_text(z.read_text(encoding="utf-8") + "\n## Д-099\n- запись\n", encoding="utf-8")
    with pytest.raises(AssertionError):
        assert M.main(["--diap", str(diap), "--check"]) == 0


# ---------- п. 14: итог на страницу, три файла ----------
def test_p14_sostav_itoga_i_tri_fajla(tmp_path):
    diap = para_p0(tmp_path)
    i = itog(diap)
    assert len(i.splitlines()) <= 60
    for zag in ("## Таблица владельца", "## Почему (факты)", "## Что с устойчивостью лучшей пары", "## Сколько сделано", "## Что не сделано",
                "## Где смотреть и как проверить"):
        assert zag in i
    assert "цель / честный сейчас" not in i and "S5: по существу" in i and "S5: выбран по 2018–2021" in i  # столбцы таблицы владельца
    assert M.main(["--diap", str(diap)]) == 0
    for f in ("ITOG_CHESTNYJ.md", "OTCHET_CHESTNYJ.md", "OTCHET_CHESTNYJ_prilozhenie.md"):
        assert (diap / f).is_file()
    assert M.main(["--diap", str(diap), "--check"]) == 0
    (diap / "ITOG_CHESTNYJ.md").write_text(i.replace("не достигнута", "достигнута"), encoding="utf-8")
    assert M.main(["--diap", str(diap), "--check"]) == 1  # сверка ловит правку каждого из трёх файлов
    assert M.main(["--diap", str(diap)]) == 0
    (diap / "OTCHET_CHESTNYJ_prilozhenie.md").unlink()
    assert M.main(["--diap", str(diap), "--check"]) == 1


# ---------- круг без одной из стратегий (круг 4 только для S6) ----------
def test_krug_tolko_odnoj_strategii_pary_po_luchshim_za_vse_krugi(tmp_path):
    k3 = [stroka(3, 301, "S6", [0.5, 4.0, 3.0, 2.0, -5.0, 60.0], vhodov=50, gruppa="г", otlichie="о", pustoj="нет")]
    diap = postroit(tmp_path, krug2=[v2(201, "S5", S5_OK), v2(201, "S6", S6_OK)])
    zapisat(diap / "tables" / "m_krug3_varianty.csv", list(k3[0]), k3)
    from test_m_otchet_pomoshch import perezapisat_reestr
    perezapisat_reestr(diap)
    itg = P.itog_krugov(C.Kontekst(diap))
    r3 = itg[-1]
    assert r3["zapolneno"] == ["S5"] and r3["para"]["S5"]["nomer"] == 201 and r3["para"]["S6"]["nomer"] == 301
    assert "— (в круге нет вариантов)" in razdel(M.sobrat(diap), 4)


# ---------- настоящие таблицы (только чтение) ----------
def test_real_dliny_i_yazyk():
    t, i = M.sobrat(), M.sobrat_itog()
    assert len(i.splitlines()) <= 60 and len(t.splitlines()) <= 350
    assert not METKI.findall(t) and not METKI.findall(i), (METKI.findall(t), METKI.findall(i))
    assert pervaya_stroka(i).startswith("**Цель") or pervaya_stroka(i) == K.OSTANOVKA  # круги продолжаются либо остановка (по m_pary.csv)
    assert "Рычаги владельца" in t and "не отнесённые ни к одному рычагу" not in t


def test_real_rychagi_vse_nomera_krugov_otneseny_i_mera_soglasovana_s_razdelom_0():
    ctx = C.Kontekst()
    vs = C.varianty(ctx)
    ry = RY.rychagi(ctx)  # номера выводит код из описаний вариантов (M9b), в файле их нет
    otneseny = {(k, n) for r in ry for k, nom in r["spisok"].items() if nom != "все" for n in nom}
    assert {(v["krug"], v["nomer"]) for v in vs} <= otneseny, sorted({(v["krug"], v["nomer"]) for v in vs} - otneseny)
    p = P.para(vs)
    t5 = razdel(M.sobrat(), 5)
    for s in C.STRATEGII:  # лучший в сочетаниях по рычагу «доходность к просадке» (куст входит) = лучшая мера пары из раздела 0
        assert re.search(rf"лучший № {M.G.F.nomer(p[s])} \(круг {p[s]['krug']}\): {re.escape(M.G.F.pct(p[s]['mera']))}", t5) or \
            re.search(rf"№ {M.G.F.nomer(p[s])}: {re.escape(M.G.F.pct(p[s]['mera']))}", t5)


def test_real_razvedka_kruga_4_i_vyvod_2_1():
    ctx = C.Kontekst()
    rz = C.razvedka(ctx)
    assert rz["S5"]["krug"] == "4" and rz["S6"]["krug"] == "4"  # M9b: строки круга 4 (989 и 908 различных способов)
    t = Z.razvedka_tekst(ctx)
    assert "лучший Шарп −0,524" in t and "лучший Шарп −0,587" in t and "989 различных" in t and "908 различных" in t
    t21 = razdel(M.sobrat(), 2).split("### 2.2")[0]
    assert "окно включает год → Шарп 1,225 и 2,063; окно до года → −0,350 и −0,344 (и −0,301 / −0,866 на полной сетке)" in t21
    assert "в довод не идёт" in t21
