"""M8c: мутации замечаний круга 3 (ch3_chisla № 2, 3, 6; ch3_kod № 6, 8), внесённые в ИСХОДНЫЙ КОД модуля (замена фрагмента текста,
`mutant`), а не подменой функции: «без бумаги» по торговавшим, сводка сдвигов по изменившим, бутстрап (индексы, зерно, повторы, длина
блока, пять зёрен), делитель хвоста, граница карты выбора 01.01.2026. Каждая мутация: тест на исходном коде проходит, на мутанте падает."""
import inspect
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_otbor as M  # noqa: E402
import m_ustojch as U  # noqa: E402
import m_ustojch_sdvig as SD  # noqa: E402
import m_ustojch_stat as ST  # noqa: E402
import m_ustojch_varianty as V  # noqa: E402
import test_m_ustojch_stat as TS  # noqa: E402


def mutant(modul, staroe, novoe):
    """Копия модуля с текстовой правкой исходного кода; фрагмента нет — тест падает (мутация обязана примениться)."""
    src = Path(modul.__file__).read_text(encoding="utf-8")
    assert staroe in src, f"мутация не применилась: нет фрагмента {staroe!r}"
    m = types.ModuleType(modul.__name__ + "_mut")
    m.__file__ = modul.__file__
    exec(compile(src.replace(staroe, novoe), modul.__file__, "exec"), m.__dict__)
    return m


def lovitsya(proverka, modul, staroe, novoe):
    """Проверка проходит на исходном модуле и падает (AssertionError) на мутанте."""
    proverka(modul)
    with pytest.raises((AssertionError, pytest.fail.Exception)):  # второе — «не было отказа» внутри pytest.raises проверки
        proverka(mutant(modul, staroe, novoe))


# ---------- «без бумаги»: торговавшие бумаги (ch3_chisla № 2) ----------
def _tablica_s_netorgovavshej():
    d = TS.sintez(["A", "B"])
    d["C"] = (np.zeros(len(TS.DNI)), np.zeros(len(TS.DNI)))
    return d


def _proverka_torgovala(ST_):
    d = _tablica_s_netorgovavshej()
    rows = ST_.stroki_bez_bumagi(TS.tablica(d), TS.ryad_rf())
    por = {r["bez_bumagi"]: r for r in rows if r["tip"] == "bumaga"}
    assert [por[t]["torgovala"] for t in "ABC"] == ["да", "да", "нет"]
    sv = rows[-1]
    tg = [por[t]["sharpe_ew"] for t in "AB"]
    assert sv["bumag_torgovalo"] == 2 and sv["torg_sharpe_min"] == min(tg) and sv["torg_sharpe_max"] == max(tg)
    assert sv["torg_vyshe_nulya"] == sum(x > 0 for x in tg) and sv["iz"] == 3
    assert sv["sharpe_min"] == min(por[t]["sharpe_ew"] for t in "ABC")  # прежние столбцы сводки — по всем бумагам


def test_m_ustojch_bez_bumagi_torgovala_izvestnyj_otvet():
    _proverka_torgovala(ST)


def test_m_ustojch_myutaciya_bez_bumagi_vse_schitayutsya_torgovavshimi_lovitsya():
    lovitsya(_proverka_torgovala, ST, 'for r in rows if r["torgovala"] == "да"]', 'for r in rows]')


def test_m_ustojch_myutaciya_bez_bumagi_torgovala_po_chuzhoj_bumage_lovitsya():
    lovitsya(_proverka_torgovala, ST, '{t: bool((g["position"] != 0).any())', '{t: True')


def _proverka_strogo_vyshe_nulya(ST_):
    z = np.zeros(len(TS.DNI))
    rows = ST_.stroki_bez_bumagi(TS.tablica({"A": (z, z), "B": (z, z)}), TS.ryad_rf())
    assert rows[-1]["vyshe_nulya"] == 0 and rows[-1]["torg_vyshe_nulya"] == 0 and rows[-1]["bumag_torgovalo"] == 0
    assert all(r["sharpe_ew"] == 0.0 for r in rows[:-1])  # избыточная доходность 0, Шарп ровно 0 — «выше нуля» строго


def test_m_ustojch_myutaciya_vyshe_nulya_nestrogo_lovitsya():
    lovitsya(_proverka_strogo_vyshe_nulya, ST, "vyshe_nulya\": int((sh > 0).sum())", "vyshe_nulya\": int((sh >= 0).sum())")


# ---------- сводка сдвигов только по изменившим (ch3_chisla № 3) ----------
BAZA = {k: 1.0 for k in M.POKAZ}


def test_m_ustojch_sdvig_izmenil_po_shesti_pokazatelyam():
    assert SD.izmenil(dict(BAZA), BAZA) == "нет"
    assert SD.izmenil({**BAZA, "sharpe_ew": 1.0 + 1e-12}, BAZA) == "нет"  # шум вычислений
    for k in M.POKAZ:
        assert SD.izmenil({**BAZA, k: 1.0 + 1e-6}, BAZA) == "да", k
        assert SD.izmenil({**BAZA, k: 1.0 - 1e-6}, BAZA) == "да", k
    assert [x["izmenil"] for x in SD.pometit_izmenivshih([dict(BAZA), {**BAZA, "sharpe_ew": 2.0}], BAZA)] == ["нет", "да"]


def _stroki_svodki():
    def s(dolya, sh, izm):
        return {"dolya_zamenennyh": dolya, "sharpe_ew": sh, "izmenil": izm}
    return [s(0.0, 9.0, "нет"), s(0.5, -1.0, "да"), s(1.0, 3.0, "да"), s(0.2, 1.0, "да"), s(0.9, 5.0, "нет"), s(0.9, 5.0, "нет"),
            s(0.4, 0.0, "да")]


def _proverka_svodki_izmenivshih(SD_):
    sv = SD_.svodka(_stroki_svodki())
    assert (sv["chislo_izmenivshih"], sv["chislo_neizmenivshih"]) == (4, 3)
    assert (sv["izm_sharpe_min"], sv["izm_sharpe_max"], sv["izm_sharpe_mediana"]) == (-1.0, 3.0, 0.5)
    assert sv["izm_dolya_sharpe_vyshe_nulya"] == pytest.approx(0.5)  # 3.0 и 1.0 из четырёх; ровно 0.0 — не выше нуля
    # прежние столбцы сводки — как были: все сдвиги с долей замен > 0
    assert (sv["chislo_sdvigov"], sv["chislo_bez_zameny"], sv["sharpe_mediana"]) == (6, 1, 2.0)  # медиана −1, 0, 1, 3, 5, 5
    assert sv["dolya_sharpe_vyshe_nulya"] == pytest.approx(4 / 6)


def test_m_ustojch_sdvig_svodka_izmenivshih_izvestnyj_otvet():
    _proverka_svodki_izmenivshih(SD)


def test_m_ustojch_myutaciya_svodka_sdviga_schitaet_neizmenivshih_lovitsya():
    lovitsya(_proverka_svodki_izmenivshih, SD, 'iz = [x for x in rows if x.get("izmenil") == "да"]',
             'iz = [x for x in rows if x["dolya_zamenennyh"] > 0]')


def test_m_ustojch_myutaciya_svodka_sdviga_nestrogo_vyshe_nulya_lovitsya():
    lovitsya(_proverka_svodki_izmenivshih, SD, "float((sh > 0).mean())", "float((sh >= 0).mean())")


def test_m_ustojch_sdvig_svodka_bez_izmenivshih_nan():
    sv = SD.svodka([{"dolya_zamenennyh": 0.5, "sharpe_ew": 1.0, "izmenil": "нет"}])
    assert sv["chislo_izmenivshih"] == 0 and sv["chislo_neizmenivshih"] == 1 and np.isnan(sv["izm_sharpe_mediana"])


# ---------- бутстрап: индексы, зерно, повторы, длина блока, пять зёрен (ch3_kod № 8, ch3_chisla № 6) ----------
def _ryad(seed=11, n=250):
    total = np.random.default_rng(seed).normal(0.0004, 0.01, n)
    return total - 0.0004, total


def _etalon_prostoj(excess, total, povtorov, zerno=20261205):
    """Независимый расчёт «по дням»: те же дни для обеих доходностей; потоки и куски — по определению (зерно, 2500 за раз)."""
    rng = np.random.default_rng([zerno, 1])
    n, res = len(total), []
    for k in [min(2500, povtorov - i) for i in range(0, povtorov, 2500)]:
        for row in rng.integers(0, n, size=(k, n)):
            res.append(excess[row].mean() * np.sqrt(252) / total[row].std(ddof=1))
    return np.array(res)


def _proverka_butstrap_etalon(ST_):
    ex, tot = _ryad()
    assert np.allclose(ST_.butstrap(ex, tot, "prostoj", 3000), _etalon_prostoj(ex, tot, 3000), atol=1e-12)
    # зерно и метод фиксируют результат (воспроизводимость), другое зерно — другой результат
    assert np.array_equal(ST_.butstrap(ex, tot, "stacionarnyj", 300), ST_.butstrap(ex, tot, "stacionarnyj", 300))
    assert not np.array_equal(ST_.butstrap(ex, tot, "prostoj", 300), ST_.butstrap(ex, tot, "prostoj", 300, zerno=20261206))
    assert ST_.butstrap(ex, tot, "stacionarnyj", 300).sum() == pytest.approx(19.691070805316905, abs=1e-6)  # зерно 20261205, блок 10
    assert ST_.butstrap(ex, tot, "prostoj", 300).sum() == pytest.approx(22.874380282859672, abs=1e-6)


def _proverka_zafiksirovano(ST_):
    assert (ST_.ZERNO, ST_.POVTOROV, ST_.SREDNYAYA_DLINA, ST_.KUSOK) == (20261205, 10000, 10, 2500)
    assert inspect.signature(ST_.butstrap).parameters["povtorov"].default == 10000
    assert inspect.signature(ST_.butstrap).parameters["srednyaya"].default == 10


def test_m_ustojch_butstrap_izvestnyj_otvet_i_zafiksirovannye_parametry():
    _proverka_butstrap_etalon(ST)
    _proverka_zafiksirovano(ST)


def test_m_ustojch_myutaciya_butstrap_sdvig_indeksov_odnoj_dohodnosti_lovitsya():
    """Избыточная доходность берётся по индексам, сдвинутым на 1 день (внутри butstrap), полная — по исходным."""
    lovitsya(_proverka_butstrap_etalon, ST, "sh.append(sharpe_po_indeksam(excess, total, idx))",
             "sh.append(sharpe_po_indeksam(np.roll(excess, 1), total, idx))")


def test_m_ustojch_myutaciya_butstrap_sdvig_indeksov_v_funkcii_sharpe_lovitsya(monkeypatch):
    """Сдвиг индексов избыточной доходности на 1 в sharpe_po_indeksam: ловят и эталон бутстрапа, и прежний тест одних индексов."""
    staroe, novoe = "e, t = excess[idx], total[idx]", "e, t = excess[(idx + 1) % len(excess)], total[idx]"
    lovitsya(_proverka_butstrap_etalon, ST, staroe, novoe)
    TS._proverka_odnih_indeksov()
    monkeypatch.setattr(TS, "ST", mutant(ST, staroe, novoe))
    with pytest.raises(AssertionError):
        TS._proverka_odnih_indeksov()


@pytest.mark.parametrize("staroe,novoe", [("20261205, 10000, 10, 2500", "20261206, 10000, 10, 2500"),
                                          ("20261205, 10000, 10, 2500", "20261205, 1000, 10, 2500"),
                                          ("20261205, 10000, 10, 2500", "20261205, 10000, 5, 2500")])
def test_m_ustojch_myutaciya_butstrap_zerno_povtory_blok_lovyatsya(staroe, novoe):
    lovitsya(_proverka_zafiksirovano, ST, staroe, novoe)
    if "20261206" in novoe:  # зерно меняет и числа
        lovitsya(_proverka_butstrap_etalon, ST, staroe, novoe)


def test_m_ustojch_butstrap_povtory_i_blok_v_stroke_tablicy():
    rows = ST.stroki_butstrap(TS.tablica(TS.sintez(["A", "B"])), TS.ryad_rf(), povtorov=500)
    assert [(r["metod"], r["srednyaya_dlina_bloka"], r["povtorov"], r["zerno"]) for r in rows] == [
        ("stacionarnyj", 10, 500, 20261205), ("prostoj", 1, 500, 20261205)]


def _proverka_5_zeren(ST_):
    ex, tot = _ryad()
    ozh = float(np.mean([(ST.butstrap(ex, tot, "prostoj", 400, zerno=20261205 + i) > 0).mean() for i in range(5)]))
    assert ozh == pytest.approx(0.5655, abs=1e-9)  # пять отдельных долей: 0,5175 0,56 0,5775 0,57 0,6025
    sh = ST_.butstrap(ex, tot, "prostoj", 400)
    assert ST_.dolya_5_zeren(ex, tot, "prostoj", 400, sh) == pytest.approx(ozh, abs=1e-12)
    assert ozh != pytest.approx(float((sh > 0).mean()), abs=1e-6)  # число не равно доле по одному зерну


def test_m_ustojch_butstrap_5_zeren_izvestnyj_otvet():
    _proverka_5_zeren(ST)
    assert ST.ZERNA_5 == (20261205, 20261206, 20261207, 20261208, 20261209)


def test_m_ustojch_myutaciya_butstrap_5_zeren_odno_zerno_lovitsya():
    lovitsya(_proverka_5_zeren, ST, "ZERNA_5 = tuple(ZERNO + i for i in range(5))", "ZERNA_5 = (ZERNO,) * 5")


def test_m_ustojch_butstrap_stolbec_5_zeren_v_tablice():
    rows = ST.stroki_butstrap(TS.tablica(TS.sintez(["A", "B"])), TS.ryad_rf(), povtorov=400)
    assert all(0.0 <= r["dolya_vyshe_nulya_5_zeren"] <= 1.0 for r in rows) and list(rows[0])[-1] == "dolya_vyshe_nulya_5_zeren"


# ---------- хвост: делитель и граница карты выбора (ch3_kod № 8) ----------
def _hvost_tri_bumagi():
    dni = pd.bdate_range("2025-12-01", "2026-02-03")
    n = len(dni)
    r = np.random.default_rng(8)
    lr = {t: r.normal(0, 0.01, n) for t in "AB"}
    posA, posB = np.ones(n), np.zeros(n)
    posB[(dni >= "2026-01-12") & (dni <= "2026-01-16")] = 1.0
    z = np.zeros(n)
    d = TS.tablica({"A": (posA, lr["A"]), "B": (posB, lr["B"]), "C": (z, z)}, dni)
    t = dni >= "2026-01-05"
    summa = lr["A"][t].sum() + lr["B"][t].dot(posB[t]) - TS.COMM - TS.COMM  # входы и выходы B; A — первый бар вне хвоста
    return d, summa, int(t.sum())


def _proverka_delitel_hvosta(ST_):
    d, summa, sessij = _hvost_tri_bumagi()
    h = ST_.hvost(d)
    assert h["sessij"] == sessij and h["bumag_torgovalo"] == 2
    assert h["dohodnost_torgovaya_pct"] == pytest.approx(summa / 3 * 100.0, abs=1e-9)  # делитель — все три бумаги таблицы, не две торговавшие


def test_m_ustojch_hvost_delitel_chislo_bumag_tablicy():
    _proverka_delitel_hvosta(ST)


def test_m_ustojch_myutaciya_hvost_delitel_tolko_torgovavshie_lovitsya():
    lovitsya(_proverka_delitel_hvosta, ST, 'n = d["ticker"].nunique()',
             'n = int(h.groupby("ticker")["position"].apply(lambda x: (x != 0).any()).sum())')


def _proverka_granicy_karty(U_):
    assert U_.M.KONEC_OTBORA == pd.Timestamp("2026-01-01")
    U_.proverit_hvost_karty({"A": [("2022-01-01", [1]), ("2026-01-01", [2])]})  # сама граница допустима
    for data in ("2026-01-02", "2026-01-15", "2026-02-03"):  # любая дата переотбора позже 01.01.2026 — отказ
        with pytest.raises(V.OtkazVarianta):
            U_.proverit_hvost_karty({"A": [("2022-01-01", [1]), (data, [2])]})


def test_m_ustojch_hvost_granica_karty_mezhdu_01_01_i_03_02_2026():
    _proverka_granicy_karty(U)


def test_m_ustojch_myutaciya_granica_karty_03_02_2026_lovitsya():
    lovitsya(_proverka_granicy_karty, U, "> M.KONEC_OTBORA", '> pd.Timestamp("2026-02-03")')
