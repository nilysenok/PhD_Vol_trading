"""M9a, замечание 8 аналитика кода круга 4 (`krugi/ch4_kod.md`, п. 8): 24 мутации настоящего кода, выжившие в кругах 2–3. Для каждой —
тест, который падает на мутации и проходит на коде (подтверждается test_m_mutacii_krug5_integr.py: правка в копии → этот файл
красный); где мутация эквивалентна коду — строка «эквивалентная мутация» с обоснованием в M9a_OTCHET.md. Синтетика, сеть не нужна."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_blok as B  # noqa: E402
import m_klyuchi as KL  # noqa: E402
import m_krug as K  # noqa: E402
import m_obratnye_vol as OV  # noqa: E402
import m_otbor as M  # noqa: E402
import m_proverka_dop as D2  # noqa: E402
import m_rezhim as R  # noqa: E402
import m_tablicy2 as T2  # noqa: E402
import m_ustojch_sdelki as SDL  # noqa: E402
import m_vosstanov as VO  # noqa: E402
import test_m_krug2_oblochka as OBL  # noqa: E402
import test_m_krug4_proverka as P4  # noqa: E402
import test_m_sintez as S  # noqa: E402
import test_m_ustojch_sdelki as TSD  # noqa: E402
import test_m_ustojch_stat as TS  # noqa: E402


# --- режим валидации: кэш обязан быть обрезан по 31.12.2021 (ch2_proverit_kesh_net) -----------------------------------------------
def test_m_krug5_v_proverit_kesh_ne_obrezan_otkaz():
    daty = lambda t: np.array(["2021-12-31"], dtype="datetime64[D]")  # noqa: E731
    ok = SimpleNamespace(konec=R.DATA_OTSECHKI.to_datetime64(), tikery=["A"], daty=daty)
    R.proverit_kesh(ok)
    for konec in (None, np.datetime64("2022-01-03")):  # не обрезан / обрезан позже 31.12.2021 — а в рядах дат после нет
        with pytest.raises(R.OtkazRezhima, match="не обрезан"):
            R.proverit_kesh(SimpleNamespace(konec=konec, tikery=["A"], daty=daty))
    with pytest.raises(R.OtkazRezhima, match="есть даты после"):  # обрезан, но ряд содержит 2022
        R.proverit_kesh(SimpleNamespace(konec=ok.konec, tikery=["A"], daty=lambda t: np.array(["2022-01-03"], dtype="datetime64[D]")))


# --- блок: лучшая точка (ch2_blok_nichya_poslednij, ch2_blok_summa_vmesto_srednego, ch2_srednee_bez_maski) -------------------------
def test_m_krug5_v_blok_nichya_beret_menshij_nomer_tochki():
    tochka, dop = np.array([0, 1, 2, 0, 1, 2]), np.ones(6, dtype=bool)
    maska = B._luchshaya_tochka(dop, np.ones(6), tochka, 3)  # средние равны — точка 0 (меньший номер), не последняя
    assert list(np.flatnonzero(maska)) == [0, 3]


def test_m_krug5_v_blok_srednee_a_ne_summa_po_tochke():
    tochka, dop = np.array([0, 0, 0, 1]), np.ones(4, dtype=bool)
    ocenka = np.array([1.0, 1.0, 1.0, 2.0])  # точка 0: сумма 3, среднее 1; точка 1: сумма 2, среднее 2 — лучшая по среднему
    assert list(np.flatnonzero(B._luchshaya_tochka(dop, ocenka, tochka, 2))) == [3]
    maska = np.array([True, True, True, False])  # недопустимые конфигурации в среднем не участвуют
    assert list(np.flatnonzero(B._luchshaya_tochka(maska, ocenka, tochka, 2))) == [0, 1, 2]  # допустима одна точка


def test_m_krug5_v_srednij_sharp_setki_tolko_po_maske(monkeypatch):
    monkeypatch.setattr(B.YD, "ocenki", lambda st, n, kr: (np.array([1.0, 5.0, 9.0]), None))
    assert B.srednij_sharp_setki(None, np.array([0, 1, 2, 2]), 100, np.array([True, True, False, False])) == 3.0


# --- состав по среднему сетки: медиана по всем бумагам кэша, не по бумагам задачи (ch2_sostav_mediana_po_zadache) -----------------
def test_m_krug5_v_sostav_po_srednemu_ne_zavisit_ot_tikerov_zadachi_kazhdaya_bumaga():
    tikery = [f"T{i}" for i in range(5)]
    k = S.kesh_iz_cen({t: S.ceny(500 + i) for i, t in enumerate(tikery)})
    v = M.normirovat({"sostav": "po_srednemu_setki_okna", "komissiya_otbora": 0.0005, "strategiya": "S5"})
    karta_vse = []
    vse = M.pozicii_strategii(k, "S5", v, karta=karta_vse)
    assert any(c for (_, _, _, c) in karta_vse) and not all(c for (_, _, _, c) in karta_vse), "предпосылка: часть бумаг торгует, часть нет"
    for t in tikery:
        karta = []
        odna = M.pozicii_strategii(k, "S5", v, tikery=[t], karta=karta)
        assert karta == [x for x in karta_vse if x[1] == t] and np.array_equal(odna[t][1], vse[t][1]), t


# --- общие параметры с «разными рядами»: короткие окна не участвуют в сравнении (ch2_raznye_obshchie_korotkie) --------------------
def test_m_krug5_v_raznye_obshchie_korotkoe_okno_v_sravnenii_ne_uchastvuet():
    poz = {"A": (np.array([[1, 1, 1, 1] * 20, [1, 1, 1, 1] * 20]), np.array([0, 1])),
           "B": (np.array([[1] * 80, [-1] * 80]), np.array([0, 1]))}  # на A ряды конфигураций 0 и 1 разные строки кэша, но срез окна равен
    poz["A"] = (np.array([[1, 0] * 40, [1, 0] * 40]), np.array([0, 1]))  # на A — один и тот же срез на окне
    kesh = SimpleNamespace(poz=lambda s, t: poz[t])
    okna = {"A": (0, 60), "B": (0, 10)}  # B: окно 10 баров < 30 — в сравнение не входит, хотя ряды на нём различны
    res = M._top_raznye_obshchie(kesh, "S5", okna, np.array([2.0, 1.0]), np.zeros(2), np.ones(2, dtype=bool), 2)
    assert res == [0]  # конфигурация 1 — дубль лучшей по бумаге A; различие на коротком окне B не делает её «другой»
    okna["B"] = (0, 40)  # окно B длинное — различие учитывается
    assert M._top_raznye_obshchie(kesh, "S5", okna, np.array([2.0, 1.0]), np.zeros(2), np.ones(2, dtype=bool), 2) == [0, 1]


# --- таблицы вариантов: прошлые круги — строго до круга; параметры — только до конца периода печати --------------------------------
def test_m_krug5_v_luchshaya_proshlyh_tolko_krugi_do_nyneshnego():
    df = pd.DataFrame({"krug": [1, 1, 2, 3], "strategiya": ["S5"] * 4, "mera_strategii": [0.9, 0.7, 0.2, 0.1], "pustoj": ["нет"] * 4})
    assert T2._luchshaya_proshlyh(2, None, prezhnie=df) == {"S5": 0.7}  # круг 2 и позже не входят
    assert T2._luchshaya_proshlyh(1, None, prezhnie=df) == {}
    assert T2._luchshaya_proshlyh(4, None, prezhnie=df) == {"S5": 0.1}


def test_m_krug5_v_parametry_hvost_2026_ne_pechataetsya():
    karta = [("S5", "AAA", "2025-01-01", []), ("S5", "AAA", "2026-01-01", []), ("S5", "AAA", "2026-01-05", [])]
    rows = T2.stroki_parametrov(None, "S5", 3, 301, karta)
    assert [r["data_pereotbora"] for r in rows] == ["2025-01-01"]  # переотбор 2026 — хвост, после конца периода печати


# --- ключи: подтверждение действует только для своего режима и своего старого ключа (kl_podtverzhdenie_*) ------------------------
def _podtv(**kw):
    return {"rezhim": "test", "hash": "h", "staryj_klyuch": "S", "tekushchij_klyuch": "T", "pozicii_sovpali": "да", "krug": "1",
            "maks_raznost": "0.0", **kw}


def test_m_krug5_v_podtverzhdenie_dejstvuet_tolko_dlya_svoego_rezhima_i_starogo_klyucha():
    assert KL.podtverzhden([_podtv()], "test", "h", "S", "T")
    assert not KL.podtverzhden([_podtv()], "validaciya", "h", "S", "T")  # подтверждение режима test не действует в validaciya
    assert not KL.podtverzhden([_podtv()], "test", "h", "DRUGOJ", "T")  # другой старый ключ
    assert not KL.podtverzhden([_podtv()], "test", "h", "S", "DRUGOJ")
    assert not KL.podtverzhden([_podtv()], "test", "drugoj", "S", "T")
    assert not KL.klyuch_dejstvuet("validaciya", "h", "S", {"test": "T", "validaciya": "V"}, [_podtv()])
    assert KL.klyuch_dejstvuet("test", "h", "S", {"test": "T", "validaciya": "V"}, [_podtv()])


# --- карточки: строка реестра без описания в карточке (n_kart_stroka_reestra_bez_kartochki) -------------------------------------
def test_m_krug5_v_stroka_reestra_kruga_bez_opisaniya_v_kartochke_ne_ok(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "zagruzit_kartochku", lambda kartochka: OBL.KART)
    k = OBL.kesh_dve()
    OBL.progon(tmp_path, 1, kesh=k)
    ctx = SimpleNamespace(tabl=tmp_path / "tabl", reestr=tmp_path / "reestr.csv", kesh=tmp_path / "kesh")
    (tmp_path / "kartochki").mkdir()
    (tmp_path / "kartochki" / "K1_varianty.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(K, "KARTOCHKI", tmp_path / "kartochki")
    stroki = K.chitat_reestr(ctx.reestr)
    P4.zapisat_stroki(ctx.reestr, stroki + [{**stroki[0], "hash": "0123456789abcdef"}])  # строка круга 1, которой нет в карточке
    with pytest.raises(D2.Net, match="описания нет в карточке"):
        D2.sh_kartochki(ctx)


# --- восстановление: сверка со строкой по округлению до шести знаков и по числу входов (n_vosstan_*) ---------------------------------
def _sverka(monkeypatch, rezhim, znach, row, vhodov=5):
    monkeypatch.setattr(VO.M, "tablica_pozicij", lambda *a, **kw: None)
    z = {**znach, "vhodov_vsego": vhodov, "sdelok_vhodov": vhodov, "bumag_bez_pozicij": 0}
    monkeypatch.setattr(VO.R, "pokazateli_validacii", lambda tabl, rf: z)
    monkeypatch.setattr(VO.O, "ocenit", lambda tabl, rf, s, konec: (None, None, z))
    return VO.pokazateli_i_sverka(None, None, None, "S5", rezhim, row)[3]


def test_m_krug5_v_vosstanovlenie_sverka_do_shesti_znakov_i_chislo_vhodov_v_validacii(monkeypatch):
    znach = {k: 0.1234564 for k in M.POKAZ}
    row = {**{k: "0.123456" for k in M.POKAZ}, "vhodov_vsego": "5"}
    assert _sverka(monkeypatch, "validaciya", znach, row) == []  # равны после округления до шести знаков
    assert _sverka(monkeypatch, "validaciya", znach, {**row, "vhodov_vsego": "6"}) and \
        "vhodov_vsego" in _sverka(monkeypatch, "validaciya", znach, {**row, "vhodov_vsego": "6"})[0]  # число входов — режим validaciya
    row2 = {**row, "sharpe_ew": "0.133456"}  # расхождение 0,01 (раньше мутация с допуском 1e-2 его пропускала)
    assert len(_sverka(monkeypatch, "validaciya", znach, row2)) == 1
    row3 = {**row, "sharpe_ew": "0.123556"}  # расхождение 1e-4 — тоже расхождение: допуска нет, сверка по округлению
    assert len(_sverka(monkeypatch, "validaciya", znach, row3)) == 1


def test_m_krug5_v_vosstanovlenie_test_chislo_vhodov_ne_sveryaetsya(monkeypatch):
    """В режиме test показатель sdelok_vhodov — часть показателей строки, отдельного столбца vhodov_vsego нет."""
    znach = {k: 1.0 for k in M.POKAZ}
    row = {**{k: "1.0" for k in M.POKAZ}, **{f"S5_{k}": "1.0" for k in M.POKAZ}, "vhodov_vsego": "99"}
    assert _sverka(monkeypatch, "test", znach, row) == []


# --- сделки: границы (n_sdelki_vsego_ge, n_sdelki_pribylnye_ge, n_sdelki_dve_strogo, n_sdelki_obnulit_bez_poslednego) -------------
def _tablica_sdelok(d=None):
    return TS.tablica(d or TSD.dannye())


def test_m_krug5_v_sdelki_dohod_vsego_rovno_nulyu_dolya_ne_opredelena(monkeypatch):
    tab = _tablica_sdelok()
    nastoyashchie = SDL.sdelki

    def nulevye(d):
        tr = nastoyashchie(d)
        tr["rezultat"] = 0.0  # доход всего ровно 0: доля «дохода крупнейшей» делилась бы на нуль
        return tr

    monkeypatch.setattr(SDL, "sdelki", nulevye)
    r = SDL.stroka_sdelok(tab, TS.ryad_rf(), TSD.GODA)
    assert r["pometka"] == SDL.POMETKA_NE_PLYUS and np.isnan(r["dolya_dohoda_krupnejshej_sdelki"]) and r["sdelok"] == 3


def test_m_krug5_v_sdelki_sdelka_s_nulevym_dohodom_ne_pribylnaya(monkeypatch):
    tab = _tablica_sdelok()
    nastoyashchie = SDL.sdelki

    def s_nulem(d):
        tr = nastoyashchie(d)
        tr["rezultat"] = [0.024, 0.0, -0.01]  # по убыванию: прибыльная одна из трёх
        return tr

    monkeypatch.setattr(SDL, "sdelki", s_nulem)
    assert SDL.stroka_sdelok(tab, TS.ryad_rf(), TSD.GODA)["dolya_pribylnyh_sdelok"] == pytest.approx(1 / 3)


def test_m_krug5_v_sdelki_rovno_dve_sdelki_sharpe_bez_dvuh_est():
    d = TSD.dannye()
    d["A"][0][105:108] = 0.0  # остаются две сделки: A-длинная и B
    tab = TS.tablica(d)
    r = SDL.stroka_sdelok(tab, TS.ryad_rf(), TSD.GODA)
    assert r["sdelok"] == 2
    ozh = TS.ozhidaemyj_sharpe(TSD.bez_sdelok(d, ("B", 300, 309), ("A", 100, 104)), list("ABC"))
    assert r["sharpe_bez_dvuh_krupnejshih"] == pytest.approx(ozh, abs=1e-9)  # обе сделки обнулены — а не NaN


def test_m_krug5_v_obnulit_zanulyaet_i_poslednij_bar_sdelki():
    tab = _tablica_sdelok().sort_values(["ticker", "date"]).reset_index(drop=True)
    tr = SDL.sdelki(tab)
    top = tr.iloc[:1]
    d2 = SDL.obnulit(tab, top)
    r = top.iloc[0]
    zanyat = (d2["ticker"] == r.ticker) & (d2["date"] >= pd.Timestamp(r.vhod)) & (d2["date"] <= pd.Timestamp(r.posl_den))
    assert zanyat.sum() == 10 and (d2.loc[zanyat, "position"] == 0).all() and (d2.loc[zanyat, "daily_gross_return"] == 0).all()
    posle = (d2["ticker"] == r.ticker) & (d2["date"] > pd.Timestamp(r.posl_den))
    assert (d2.loc[posle, "daily_gross_return"] == tab.loc[posle, "daily_gross_return"]).all()  # соседние бары не тронуты


# --- Шарп схемы печати за 2018–2021 не зависит от данных вне периода (n_obratnye_val_s_2017) -----------------------------------
def test_m_krug5_v_obratnye_vol_validaciya_ne_zavisit_ot_dannyh_posle_2021():
    dni = pd.bdate_range("2017-01-02", "2023-12-29")
    tab = TS.tablica(TS.sintez(list("ABC"), dni=dni), dni=dni)
    rf = TS.ryad_rf("2016-06-01", "2026-02-03")
    polnyj = OV.validaciya(tab, rf, "S5")
    obrezannyj = OV.validaciya(tab[tab["date"] <= R.KONEC_OCENKI], rf, "S5")
    assert polnyj == pytest.approx(obrezannyj, abs=1e-12) and OV.validaciya(tab, rf, "S6") is None
    chuzhoj = tab.copy()
    chuzhoj.loc[chuzhoj["date"] > R.KONEC_OCENKI, "daily_gross_return"] *= 7.0  # другие данные после периода — тот же Шарп
    assert OV.validaciya(chuzhoj, rf, "S5") == pytest.approx(polnyj, abs=1e-12)
