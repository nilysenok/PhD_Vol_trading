"""M2: прогон круга — описания 26 вариантов против карточки, реестр попыток (формат, дубли, строки круга 0), мера стратегии,
пара, ускорение (общие статистики окон) против отдельных прогонов, части и таблицы на синтетическом кэше, сверка с E1.
Мутации: «пара берёт не лучший вариант», «ускорение подменяет результат»."""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import l7_ocenka as O  # noqa: E402
import m_krug as K  # noqa: E402
import m_krug_tablicy as T  # noqa: E402
import m_otbor as M  # noqa: E402
import m_yadro as YD  # noqa: E402
import test_m_sintez as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
KART = K.zagruzit_kartochku("K1")
CELI = {"S5": [1.28, 1.8, 1.1, 0.74, -1.9, 57.8], "S6": [2.06, 3.7, 3.1, 2.0, -4.7, 61.4]}
HASH_E1 = "2eb8e3f71aa70838"  # хэш описания E1 в реестре круга 0: новые поля его не меняют
ODNO_ODNOGO = {"09": {"ob_ekt", "kriterij"}, "22": {"setka", "ansambl"}, "23": {"setka", "ansambl"}, "24": {"setka", "ansambl"}}


# --- описания вариантов против карточки ---------------------------------------------------------------------------------
def test_m_krug_varianty_26_nomerov_i_hashi_razlichny():
    assert sorted(KART["varianty"]) == [f"{i:02d}" for i in range(1, 27)]
    spisok = K.spisok_variantov(KART)
    assert len(spisok) == 52 and len({h for _, _, _, h in spisok}) == 52  # 26 × 2, все описания различны
    assert M.hash_opisaniya(M.normirovat({})) == HASH_E1  # E1 круга 0 — прежний хэш, строки круга 0 не задвоятся


def test_m_krug_varianty_otlichie_ot_B0_v_odnom_rychage():
    baza = M.normirovat({})
    for n, s, v, _ in K.spisok_variantov(KART):
        otl = {k for k in baza if k not in ("chestnyj", "setka_uslovie") and v[k] != baza[k]}
        dop = ODNO_ODNOGO.get(n)
        assert otl <= dop if dop else len(otl) <= 1, (n, s, otl)
        assert (n == "01") == (not otl and not v.get("ansambl_po_raznym_ryadam")), (n, otl)
        assert v["strategiya"] == s and v["chestnyj"] is True


def test_m_krug_varianty_sovpadayut_s_tablicej_kartochki():
    tekst = (ROOT / "docs/plany/diap/kartochki/K1.md").read_text(encoding="utf-8")
    stroki = re.findall(r"^\| (\d\d) \| ([^|]+) \| ([^|]+) \|$", tekst, flags=re.M)
    assert len(stroki) == 26
    for n, gruppa, otlichie in stroki:
        assert KART["varianty"][n]["gruppa"] == gruppa.strip() and KART["varianty"][n]["otlichie"] == otlichie.strip(), n


# --- мера стратегии и пара ----------------------------------------------------------------------------------------------
def test_m_krug_mera_strategii_izvestnyj_otvet_i_perepytannyj_znak():
    otkl, m, pl = M.mera_strategii(CELI["S5"], CELI["S5"])
    assert m == 0.0 and pl == "П5" and len(otkl) == 6
    z = list(CELI["S6"])
    z[4] = 4.7  # просадка с обратным знаком: |4,7 − (−4,7)| / 4,7 = 200 %
    otkl, m, pl = M.mera_strategii(z, CELI["S6"])
    assert m == pytest.approx(2.0) and pl == "П0" and max(otkl) == m
    z[0] = 0.0
    assert M.mera_strategii(z, CELI["S6"])[2] == "нет"  # Шарп ровно ноль — не «выше нуля»
    z = [0.0] * 6
    assert M.mera_strategii(z, CELI["S5"])[1] == pytest.approx(1.0)  # нулевые показатели: все отклонения 100 %


def _df_variantov():
    rows = []
    for s, meras, sharpes in (("S5", [0.9, 0.3, 0.3, 0.5], [-0.1, 0.5, 0.6, 0.2]), ("S6", [0.2, 0.8, 0.1, 0.1], [1.0, 0.2, 2.0, 1.9])):
        rows += [{"strategiya": s, "nomer": i + 1, "mera_strategii": m, "sharpe_ew": sh}
                 for i, (m, sh) in enumerate(zip(meras, sharpes))]
    return pd.DataFrame(rows)


def narushenie_pary():
    """None, если лучшая пара — лучший S5 × лучший S6 (мера стратегии; при равенстве меньший номер), мера пары — наибольшая."""
    p = T.stroka_pary("1", _df_variantov())
    ozhid = {"nomer_S5": 2, "nomer_S6": 3, "mera_S5": 0.3, "mera_S6": 0.1, "mera": 0.3, "planka": "П50"}
    oshibki = {k: (p[k], v) for k, v in ozhid.items() if p[k] != v}
    return f"пара {oshibki}" if oshibki else None


def test_m_krug_para_luchshij_variant_kazhdoj_strategii():
    assert narushenie_pary() is None


def test_m_krug_mutaciya_para_ne_luchshij_variant_lovitsya(monkeypatch):
    assert narushenie_pary() is None
    monkeypatch.setattr(T, "luchshij_po_strategii",
                        lambda df: {s: g.sort_values(["mera_strategii", "nomer"]).iloc[-1] for s, g in df.groupby("strategiya")})
    assert narushenie_pary() is not None, "тест не поймал пару, собранную не из лучших вариантов"
    monkeypatch.setattr(T, "luchshij_po_strategii", lambda df: {s: g.iloc[0] for s, g in df.groupby("strategiya")})
    assert narushenie_pary() is not None, "тест не поймал выбор первого варианта вместо лучшего"


def test_m_krug_planka_pary_trebuet_oba_sharpa_vyshe_nulya():
    assert T.planka_pary(2.0, 0.1, 0.1) == "П0" and T.planka_pary(2.0, -0.1, 0.1) == "нет" and T.planka_pary(2.0, 0.1, 0.0) == "нет"
    assert [T.planka_pary(m, -1, -1) for m in (0.04, 0.09, 0.19, 0.45)] == ["П5", "П10", "П20", "П50"]


def test_m_krug_tablica_pary_dopolnyaetsya_po_krugam(tmp_path):
    put = tmp_path / "m_pary.csv"
    T.tablica_pary(1, _df_variantov(), put)
    luchshij = _df_variantov().assign(mera_strategii=lambda d: d["mera_strategii"] / 10)
    itog = T.tablica_pary(2, luchshij, put)
    T.tablica_pary(2, luchshij, put)  # повторная запись круга 2 заменяет его строку, не дублирует
    f = pd.read_csv(put, dtype={"krug": str})
    assert list(f["krug"]) == ["1", "2", "все"] and len(itog) == 3
    assert f.iloc[2]["mera"] == pytest.approx(0.03) and f.iloc[2]["nomer_S5"] == 2 and f.iloc[0]["mera"] == pytest.approx(0.3)
    # M3: справа добавлен столбец pravilo («Д-010»; строки до Д-010 хранят «до Д-010»); смена ожидания: было семь столбцов
    assert list(f.columns) == ["krug", "nomer_S5", "nomer_S6", "mera_S5", "mera_S6", "mera", "planka", "pravilo"]


# --- реестр попыток --------------------------------------------------------------------------------------------------------
def _staryj_reestr(put):
    kol = M.KOLONKI_REESTRA[:-2]  # реестр до круга 1: без столбцов strategiya и klyuch_vhodov
    with open(put, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(kol)
        for i in range(2):
            w.writerow(["2026-12-05 00:0%d:00" % i, f"h{i}", '{"a": 1}'] + [0.5] * 24 + [1.5, "нет", "да", 0])
    return put.read_bytes()


def test_m_krug_reestr_migraciya_ne_menyaet_stroki_kruga_0_i_ne_dubliruet(tmp_path):
    put = tmp_path / "reestr.csv"
    staroe = _staryj_reestr(put)
    import m_pechat as PE  # M8a: у реестра с прежними строками есть печать (строится один раз); без неё запись отказана
    with pytest.raises(PE.PechatNeSoshlas):
        M.zapisat_reestr(M.normirovat({"strategiya": "S5", "ansambl": 5}), {"S5": [0.5] * 6}, [0.1] * 6, 0.1, "П10", 1, put)
    assert put.read_bytes() == staroe  # отказ до записи: реестр без печати не дополняется
    PE.postroit(put, sverka_head=False)
    v = M.normirovat({"strategiya": "S5", "ansambl": 5})
    z = list(CELI["S5"])
    otkl, m, pl = M.mera_strategii(z, CELI["S5"])
    assert M.zapisat_reestr(v, {"S5": z}, otkl, m, pl, 1, put) == (True, 3)
    novoe = put.read_bytes()
    star, nov = staroe.split(b"\r\n"), novoe.split(b"\r\n")
    # M3: справа добавлены два столбца (strategiya — круг 1, klyuch_vhodov — правило Д5); смена ожидания: было «,strategiya» и «,»
    assert nov[0] == star[0] + b",strategiya,klyuch_vhodov"
    assert all(nov[i] == star[i] + b",," for i in (1, 2))  # прежние байты в прежних столбцах, справа пустые поля
    assert M.zapisat_reestr(v, {"S5": z}, otkl, m, pl, 1, put) == (False, 3) and put.read_bytes() == novoe  # повтор — без дубля
    f = pd.read_csv(put, dtype=str, keep_default_na=False)
    r = f.iloc[2]
    assert r["strategiya"] == "S5" and r["krug"] == "1" and r["S6_sharpe_ew"] == "" and r["otkl_S6_prosadka_pct"] == ""
    assert float(r["S5_sharpe_ew"]) == 1.28 and float(r["mera"]) == m and r["planka"] == "П5"
    assert list(f["strategiya"]) == ["", "", "S5"]


def test_m_krug_reestr_odinakovye_pokazateli_raznye_strategii_dve_popytki(tmp_path):
    put = tmp_path / "reestr.csv"
    z = list(CELI["S5"])
    otkl, m, pl = M.mera_strategii(z, CELI["S5"])
    for s in ("S5", "S6"):
        M.zapisat_reestr(M.normirovat({"strategiya": s}), {s: z}, otkl, m, pl, 1, put)
    assert len(pd.read_csv(put)) == 2  # вариант на каждой стратегии — отдельная попытка (толкование 1 карточки)


# --- ускорение, части и таблицы на синтетическом кэше --------------------------------------------------------------------------
KART_S = {"varianty": {"01": {"gruppa": "база", "otlichie": "—", "pole": {}},
                       "02": {"gruppa": "что выбирается", "otlichie": "ансамбль 5", "pole": {"ansambl": 5}},
                       "03": {"gruppa": "что выбирается", "otlichie": "ансамбль 1", "pole": {"ansambl": 1}},
                       "04": {"gruppa": "окно", "otlichie": "последние 2 года", "pole": {"okno": "poslednie_2_let"}}}}


@pytest.fixture(scope="module")
def kesh():
    return S.kesh_iz_cen({t: S.ceny(70 + i) for i, t in enumerate(("AAA", "BBB", "CCC"))})


def test_m_krug_obshchie_statistiki_dayut_te_zhe_pozicii_chto_otdelnye_progony(kesh, tmp_path, monkeypatch):
    spisok = K.spisok_variantov(KART_S, None, ("S5",))
    pk = K.papka_kruga(tmp_path, 1)
    vyzovy = []
    nastoyashchaya = YD.statistiki_okna
    monkeypatch.setattr(YD, "statistiki_okna", lambda *a: vyzovy.append(1) or nastoyashchaya(*a))
    K.vypolnit_zadachu(kesh, pk, "S5", kesh.tikery, [(h, v) for _, _, v, h in spisok], 16)  # 3 бумаги × 5 периодов = 15 окон
    obshchie = len(vyzovy)
    razdelno = []
    for _, _, v, h in spisok:
        vyzovy.clear()
        ozhid = M.pozicii_strategii(kesh, "S5", v, M.Statistiki(), tikery=kesh.tikery)  # отдельный прогон, свои статистики
        razdelno.append(len(vyzovy))
        itog, _ = K.prochitat_chasti(pk, h, kesh.tikery)
        for t in kesh.tikery:
            assert itog[t][0] == ozhid[t][0] and np.array_equal(itog[t][1], ozhid[t][1]), (h, t)
    assert obshchie < sum(razdelno)  # окна общие у вариантов 01–03 — статистики посчитаны один раз


def test_m_krug_mutaciya_obshchij_kesh_statistik_podmenyaet_rezultat(kesh, tmp_path, monkeypatch):
    """Подложенная ошибка: кэш статистик не различает окна (ключ без границ) — позиции разных окон путаются, тест это ловит."""
    spisok = K.spisok_variantov(KART_S, None, ("S5",))
    plohoj = lambda self, kesh_, s, t, a, b, comm: M.Statistiki.__dict__["poluchit"](self, kesh_, s, t, 0, 0, comm)  # noqa: E731
    pk = K.papka_kruga(tmp_path, 1)
    monkeypatch.setattr(M.Statistiki, "poluchit", plohoj)
    try:
        K.vypolnit_zadachu(kesh, pk, "S5", kesh.tikery, [(h, v) for _, _, v, h in spisok], 8)
    except Exception:  # noqa: BLE001  ошибка движка на подмене — тоже «поймали»
        return
    monkeypatch.undo()
    otlichie = 0
    for _, _, v, h in spisok:
        itog, _ = K.prochitat_chasti(pk, h, kesh.tikery)
        ozhid = M.pozicii_strategii(kesh, "S5", v, M.Statistiki(), tikery=kesh.tikery)
        otlichie += sum(not np.array_equal(itog[t][1], ozhid[t][1]) for t in kesh.tikery)
    assert otlichie > 0, "тест не поймал кэш статистик без границ окна"


def test_m_krug_gotovye_chasti_ne_schitayutsya_povtorno(kesh, tmp_path, monkeypatch):
    spisok = K.spisok_variantov(KART_S, None, ("S5",))
    pk = K.papka_kruga(tmp_path, 1)
    varianty = [(h, v) for _, _, v, h in spisok]
    K.vypolnit_zadachu(kesh, pk, "S5", kesh.tikery, varianty, 8)
    monkeypatch.setattr(M, "pozicii_strategii", lambda *a, **k: (_ for _ in ()).throw(AssertionError("пересчёт готового")))
    K.vypolnit_zadachu(kesh, pk, "S5", kesh.tikery, varianty, 8)


def test_m_krug_ocenka_reestr_tablica_i_povtor(kesh, tmp_path):
    spisok = K.spisok_variantov(KART_S, None, ("S5",))
    pk = K.papka_kruga(tmp_path, 1)
    reestr = tmp_path / "reestr.csv"
    rf = M.stavka_klyuchevaya()
    K.vypolnit_zadachu(kesh, pk, "S5", kesh.tikery, [(h, v) for _, _, v, h in spisok], 8)
    for _, _, v, h in spisok:
        K.ocenit_i_zapisat(kesh, rf, CELI, 1, pk, v, h, reestr)
        K.ocenit_i_zapisat(kesh, rf, CELI, 1, pk, v, h, reestr)  # повтор — строка реестра одна
    assert len(pd.read_csv(reestr)) == 4
    df = K.tablica_variantov(KART_S, 1, spisok, reestr, pk)
    assert len(df) == 4 and list(df["nomer"]) == [1, 2, 3, 4] and (df["strategiya"] == "S5").all()
    for n, s, v, h in spisok:  # показатели и мера строки = независимый расчёт из позиций варианта
        fr = M.vychislit(kesh, v)
        z = M.pokazateli(fr, rf)["S5"]
        otkl, m, _ = M.mera_strategii(z, CELI["S5"])
        r = df[df["nomer"] == int(n)].iloc[0]
        assert [r[k] for k in M.POKAZ] == pytest.approx([round(x, 6) for x in z], abs=1e-9)
        assert r["mera_strategii"] == pytest.approx(round(m, 6), abs=1e-9)
        assert r["sharpe_vyshe_nulya"] == ("да" if z[0] > 0 else "нет")
    baza = df[df["nomer"] == 1].iloc[0]["mera_strategii"]
    assert list(df["uluchshil_bazu"]) == ["нет"] + ["да" if m < baza else "нет" for m in df["mera_strategii"][1:]]
    assert (df["vhodov_vsego"] >= 0).all() and (df["bumag_bez_pozicij"] <= 3).all()


def test_m_krug_po_tikeram_pokazateli_i_parametry(kesh, tmp_path):
    spisok = K.spisok_variantov(KART_S, None, ("S5",))
    pk = K.papka_kruga(tmp_path, 1)
    n, s, v, h = spisok[1]  # ансамбль 5: параметров больше 3 — первая полностью и число остальных
    K.vypolnit_zadachu(kesh, pk, "S5", kesh.tikery, [(h, v)], 8)
    itog, karta = K.prochitat_chasti(pk, h, kesh.tikery)
    rows = T.stroki_po_tikeram(kesh, M.stavka_klyuchevaya(), 1, "S5", 2, itog, karta)
    assert [r["ticker"] for r in rows] == ["AAA", "BBB", "CCC"]
    d, _, _, t = O.ocenit(M.tablica_pozicij(kesh, itog, "S5_PivotPoints", "x"), M.stavka_klyuchevaya(), "S5", O.P1_END)
    for r in rows:
        g = d[d["ticker"] == r["ticker"]]
        assert r["dnej_v_pozicii"] == int((g["position"].abs() > 0).sum()) and r["vhodov_za_period"] == int(
            t.set_index("ticker").loc[r["ticker"], "entries"])
        # 4 даты переотбора в периоде печати (2022…2025); дата 01.01.2026 (хвост) в таблицу не входит
        assert r["parametry_po_periodam"].count("(+4 других)") == 4 and r["parametry_po_periodam"].count("|") == 3
        assert "2026" not in r["parametry_po_periodam"]


# --- границы рядом и сверка с E1 -------------------------------------------------------------------------------------------------
def test_m_krug_granicy_ryadom_iz_tablic_M1_bez_pereschyota():
    g = T.tablica_granic({s: CELI[s] for s in ("S5", "S6")})
    assert len(g) == 12 and list(g["stroka"][:6]) == [x for x, _ in T.GRANICY_STROKI]
    niz = pd.read_csv(T.TABL / "m_nizhnyaya_granica.csv")
    for s in ("S5", "S6"):
        for k in M.POKAZ:
            ozh = float(niz[(niz["strategiya"] == s) & (niz["pokazatel"] == k)]["srednee"].iloc[0])
            assert g[(g["strategiya"] == s) & (g["stroka"].str.startswith("нижняя"))][k].iloc[0] == pytest.approx(ozh)
        c = g[(g["strategiya"] == s) & (g["stroka"] == "цель")].iloc[0]
        assert [c[k] for k in M.POKAZ] == CELI[s] and c["mera_strategii"] == 0.0
    pot = pd.read_csv(T.TABL / "m_potolki.csv")
    a5 = g[(g["strategiya"] == "S5") & g["stroka"].str.startswith("потолок (а)")].iloc[0]
    assert a5["sharpe_ew"] == pytest.approx(float(pot[(pot["strategiya"] == "S5") & pot["stroka"].str.startswith("потолок (а)")]["sharpe_ew"].iloc[0]))


def _reestr_e1(put, sdvig=0.0):
    et = pd.read_csv(K.ETALON)
    kol = M.KOLONKI_REESTRA
    with open(put, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(kol)
        for s in ("S5", "S6"):
            e = et[et["stroka"].str.startswith("E1") & (et["strategiya"] == s)].iloc[0]
            znach = [float(e[k]) + (sdvig if k == "sdelok_vhodov_v_god" else 0.0) for k in M.POKAZ]
            v = K.opisanie(KART, "01", s)
            w.writerow(["x", M.hash_opisaniya(v), "{}"] + (znach + [""] * 6 if s == "S5" else [""] * 6 + znach) + [""] * 12 + [0, "нет", "да", 1, s])


def test_m_krug_sverka_e1_dopusk_1e9(tmp_path):
    put = tmp_path / "r.csv"
    _reestr_e1(put)
    assert K.sverka_e1("K1", 1, put) == 0.0
    _reestr_e1(put, 1e-6)
    with pytest.raises(SystemExit):
        K.sverka_e1("K1", 1, put)


def test_m_krug_chislo_uzkoj_setki_vyvod():
    import m_chtenie as C
    import m_kesh
    k = C.Kesh(poz={}, ryady={}, razmery={"S5": None, "S6": None}, opisanie=m_kesh.setki)
    assert K.chislo_uzkoj(k, KART) == {"S5": 12, "S6": 24}
    assert json.dumps(KART["chislo_konfiguracij_uzkoj"], sort_keys=True) == json.dumps({"S5": 12, "S6": 24}, sort_keys=True)
