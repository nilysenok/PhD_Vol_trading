"""M3, раздел А (крайние случаи и «пустой» вариант) и карточка K2: Шарп выше нуля — строго; условие узкой сетки без конфигураций —
отказ; ничья голосов; равные ранги; «только прибыльные» с учётом комиссии; короткое окно; граница планки «≤»; пустой вариант
(pustoj) не лучший и не «улучшение»; m_pary с правилом Д-010; описания K2 против таблицы карточки; выбор по 2018–2021.
Мутации: «Шарп ≥ 0», «голос ≥ 0,5», «ранг min», «состав без комиссии / ≥ 0», «окно 300 баров», «планка <»."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_chtenie as C  # noqa: E402
import m_kesh  # noqa: E402
import m_krug as K  # noqa: E402
import m_krug_tablicy as T  # noqa: E402
import m_otbor as M  # noqa: E402
import m_tablicy2 as T2  # noqa: E402
import m_vybor as VY  # noqa: E402
import test_m_sintez as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
KOM = 0.0005


def _karta(k, v):
    karta = []
    M.pozicii_strategii(k, "S5", M.normirovat(v), karta=karta)
    return karta


# --- условие узкой сетки: отказ, а не пустая стратегия ---------------------------------------------------------------------------
def test_m_krug2_uzkaya_setka_nol_konfiguracij_otkaz():
    k = C.Kesh(poz={}, ryady={}, razmery={"S5": None, "S6": None}, opisanie=m_kesh.setki)
    with pytest.raises(ValueError, match="не встречается"):
        k.maska_setki("S5", {"rm.max_hld": [5]})  # опечатка в имени поля: раньше — 0 конфигураций без ошибки
    with pytest.raises(ValueError, match="0 конфигураций"):
        k.maska_setki("S5", {"rm.max_hold": [99]})  # поле есть, значения такого в сетке нет
    with pytest.raises(ValueError):
        k.maska_setki("S5", {"rm.max_hold": []})
    assert k.maska_setki("S5", {"rm.max_hold": [5]}).any() and k.maska_setki("S5", None).all()


# --- ничья голосов -------------------------------------------------------------------------------------------------------------
def narushenie_golosa():
    pyat = np.array([[1]] * 5 + [[0]] * 5, dtype=np.int8)  # 5 из 10: средняя |p| ровно 0,5
    shest = np.array([[1]] * 6 + [[0]] * 4, dtype=np.int8)  # 6 из 10: 0,6 > 0,5
    protiv = np.array([[1]] * 5 + [[-1]] * 5, dtype=np.int8)  # средняя |p| 1, сумма 0 → позиции нет
    if M.golos(pyat)[0] != 0:
        return "ничья голосов (5 из 10) дала позицию: порог — строго больше 0,5"
    if M.golos(shest)[0] != 1 or M.golos(protiv)[0] != 0 or M.golos(-shest)[0] != -1:
        return "голос большинства / противоположные голоса / знак"
    return None


def test_m_krug2_golos_nichya_ne_daet_poziciyu():
    assert narushenie_golosa() is None


def test_m_krug2_mutaciya_golos_ge_lovitsya(monkeypatch):
    def golos_ge(P):
        P = np.asarray(P, dtype=np.float64)
        return (np.where(np.abs(P).mean(axis=0) >= 0.5, 1.0, 0.0) * np.sign(P.sum(axis=0))).astype(np.int8)
    monkeypatch.setattr(M, "golos", golos_ge)
    assert narushenie_golosa() is not None, "тест не поймал порог голоса «≥ 0,5»"


# --- равные ранги общих параметров ---------------------------------------------------------------------------------------------
def _kesh_ravnye_rangi():
    lr = 0.01 * (1.5 + np.sin(np.arange(len(S.DNI)))) * np.where(np.arange(len(S.DNI)) % 3 == 0, -1.0, 1.0)
    ideal = np.sign(lr).astype(np.int8)
    shag = lambda n: np.where(np.arange(len(lr)) % n == 0, ideal, 0).astype(np.int8)  # noqa: E731
    x = np.array([ideal, ideal.copy(), shag(3)])  # на X строки 0 и 1 совпадают: ничья за первое место
    y = np.array([shag(2), shag(5), ideal])  # на Y: лучшая 2, затем 0, затем 1
    return S.kesh_iz_rjadov({"X": x, "Y": y}, {"X": lr, "Y": lr})


def narushenie_rangov():
    k = _kesh_ravnye_rangi()
    v = {"ob_ekt": "obshchie", "ansambl": 5, "komissiya_otbora": KOM}
    iT = C.data_v_indeks(k.daty("X"), M.daty_pereotbora(M.normirovat(v))[0])
    rang = {t: rankdata([x[0] for x in S.otbor_etalon(k, t, iT, M.normirovat(v))]) for t in "XY"}
    if not (rang["X"][0] == rang["X"][1] == 1.5 and list(rang["Y"]) == [2, 3, 1] and rang["X"][2] == 3):
        return f"предпосылка теста нарушена: ранги {rang}"
    got = _karta(k, v)[0][3]
    return None if got == [0, 2, 1] else f"средний ранг (ничья = 1,5): ожидалось [0, 2, 1], получено {got}"


def test_m_krug2_ravnye_rangi_srednij_rang_a_ne_minimalnyj():
    assert narushenie_rangov() is None


def test_m_krug2_mutaciya_rang_min_lovitsya(monkeypatch):
    monkeypatch.setattr(M, "rankdata", lambda a, method="average": rankdata(a, method="min"))
    assert narushenie_rangov() is not None, "тест не поймал ранги «min» вместо среднего ранга при ничьей"


# --- «только прибыльные на окне» с учётом комиссии -------------------------------------------------------------------------------
def _kesh_tolko_pribylnye(zero=False):
    t = np.arange(len(S.DNI))
    lr = 0.003 * np.where(t % 2 == 0, -1.0, 1.0)  # знак меняется каждый бар: идеал переворачивается каждый бар (|Δp| = 2)
    row = np.zeros(len(lr), np.int8) if zero else np.sign(lr).astype(np.int8)
    return S.kesh_iz_rjadov({"AAA": np.array([row])}, {"AAA": lr})


def _torguyut(k, kom):
    return [bool(x[3]) for x in _karta(k, {"ansambl": 1, "sostav": "tolko_pribylnye_na_okne", "komissiya_otbora": kom})]


def narushenie_sostava():
    k = _kesh_tolko_pribylnye()
    if not all(_torguyut(k, 0.0005)) or any(_torguyut(k, 0.0040)):  # 0,05 % — прибыльна, 0,40 % — убыточна при той же валовой
        return "состав «только прибыльные»: прибыльность не учитывает комиссию отбора"
    if any(_torguyut(_kesh_tolko_pribylnye(True), 0.0005)):  # нулевая чистая сумма — не «выше нуля»
        return "состав: бумага с нулевой чистой доходностью окна стала торговаться (граница «> 0»)"
    return None


def test_m_krug2_sostav_tolko_pribylnye_uchityvaet_komissiyu_i_strogij_nol():
    assert narushenie_sostava() is None


def test_m_krug2_mutaciya_sostav_bez_komissii_lovitsya(monkeypatch):
    nastoyashchaya = M._pribylen
    monkeypatch.setattr(M, "_pribylen", lambda kesh, s, t, cfgs, a, b, comm: nastoyashchaya(kesh, s, t, cfgs, a, b, 0.0))
    assert narushenie_sostava() is not None, "тест не поймал состав без учёта комиссии"


def test_m_krug2_mutaciya_sostav_nol_pribylen_lovitsya(monkeypatch):
    def pribylen_ge(kesh, s, t, cfgs, a, b, comm):
        pos, index = kesh.poz(s, t)
        e = M.golos(np.asarray(pos)[[index[c] for c in cfgs], a:b]).astype(np.float64)
        return float((e * kesh.lr(t)[a:b] - comm * np.abs(np.diff(e, prepend=0.0))).sum()) >= 0.0
    monkeypatch.setattr(M, "_pribylen", pribylen_ge)
    assert narushenie_sostava() is not None, "тест не поймал границу «≥ 0» состава"


# --- короткое окно ---------------------------------------------------------------------------------------------------------------
def narushenie_okna():
    k = S.kesh_iz_cen({"AAA": S.ceny(720)})
    v, maska, a = M.normirovat({"ansambl": 5, "komissiya_otbora": KOM}), np.ones(12, bool), k.warmup
    vybor = lambda dlina: M.vybrat_po_bumage(k, M.Statistiki(), "S5", "AAA", a, a + dlina, v, maska)  # noqa: E731
    if vybor(M.MIN_BAROV_OKNA - 1) != [] or vybor(1) != []:
        return "окно короче 30 баров должно давать пустой выбор"
    if not vybor(30) or not vybor(100):
        return "окно из 30 и более баров должно давать выбор"
    return None


def test_m_krug2_korotkoe_okno_granica_30_barov():
    assert narushenie_okna() is None and M.MIN_BAROV_OKNA == 30


def test_m_krug2_mutaciya_okno_300_barov_lovitsya(monkeypatch):
    monkeypatch.setattr(M, "MIN_BAROV_OKNA", 300)
    assert narushenie_okna() is not None, "тест не поймал порог окна 300 баров"


# --- граница планки «≤» ----------------------------------------------------------------------------------------------------------
def narushenie_planki():
    celi = [1.0, 1.0, 1.0, 1.0, -2.0, 1.0]
    z = [1.5, 1.0, 1.0, 1.0, -2.0, 1.0]  # отклонение Шарпа ровно 0,5 (точно в двоичной арифметике)
    otkl, m, pl = M.mera_strategii(z, celi)
    if m != 0.5 or pl != "П50":
        return f"мера ровно 0,5 → П50 (граница включена): получено {m} {pl}"
    if [M.planka_po_mere(lim, False) for _, lim in M.PLANKI] != [p for p, _ in M.PLANKI]:
        return "мера ровно на пределе планки должна брать эту планку"
    if T.planka_pary(0.5, -1.0, -1.0) != "П50" or M.mera_strategii([1.5000001] + z[1:], celi)[2] != "П0":
        return "планка пары на границе / мера чуть выше предела (Шарп выше нуля — П0)"
    return None


def test_m_krug2_planka_granica_vklyuchena():
    assert narushenie_planki() is None


def test_m_krug2_mutaciya_planka_strogo_menshe_lovitsya(monkeypatch):
    monkeypatch.setattr(M, "planka_po_mere", lambda m, sh: next((p for p, lim in M.PLANKI if m < lim), "П0" if sh else "нет"))
    assert narushenie_planki() is not None, "тест не поймал границу планки «<» вместо «≤»"


# --- пустой вариант, Шарп строго выше нуля, таблица круга -----------------------------------------------------------------------
def _stroka(nomer, mera, sharpe, vhodov):
    return {"strategiya": "S5", "nomer": nomer, "mera_strategii": mera, "sharpe_ew": sharpe, "vhodov_vsego": vhodov,
            "pustoj": "да" if vhodov == 0 else "нет"}


def test_m_krug2_pustoj_ne_idyot_v_luchshij_i_paru():
    df = pd.DataFrame([_stroka(1, 1.0, 0.0, 0), _stroka(2, 1.07, -0.1, 12), _stroka(3, 1.2, -0.5, 30)] +
                      [{**_stroka(i, m, sh, v), "strategiya": "S6"} for i, m, sh, v in ((1, 1.0, 0.0, 0), (2, 1.3, -0.2, 9))])
    lu = T.luchshij_po_strategii(df)
    assert lu["S5"]["nomer"] == 2 and lu["S6"]["nomer"] == 2  # пустой № 1 (мера ровно 1,000) лучшим не считается
    p = T.stroka_pary("1", df)
    assert p["nomer_S5"] == 2 and p["nomer_S6"] == 2 and p["mera"] == 1.3 and p["planka"] == "нет"
    assert T.luchshij_po_strategii(df.assign(pustoj="нет"))["S5"]["nomer"] == 1  # без пометки пустой был бы лучшим


def _reestr_i_dop(tmp_path, varianty):
    """Реестр и малые файлы: varianty — [(поля, Шарп, мера, входов, круг)]; возвращает (реестр, папка кэша, список вариантов)."""
    reestr, papka = tmp_path / "reestr.csv", tmp_path / "kesh"
    spisok = []
    for i, (pole, sharpe, mera, vhodov, krug) in enumerate(varianty):
        v = M.normirovat(dict(pole, strategiya="S5"))
        z = [sharpe, 0.1, 0.5, 0.5, -3.0, 40.0]
        M.zapisat_reestr(v, {"S5": z}, [0.0] * 6, mera, "нет", krug, reestr)
        pk = K.papka_kruga(papka, krug)
        K._put_dop(pk, M.hash_opisaniya(v)).write_text(json.dumps({"bumag_bez_pozicij": 0 if vhodov else 17, "vhodov_vsego": vhodov}))
        spisok.append((f"{i + 1:02d}" if krug == 1 else str(200 + i), "S5", v, M.hash_opisaniya(v)))
    return reestr, papka, spisok


def test_m_krug2_tablica_variantov_pustoj_sharpe_strogo_i_uluchshenie(tmp_path, monkeypatch):
    reestr, papka, spisok = _reestr_i_dop(tmp_path, [
        ({}, -0.3, 2.0, 40, 1),                                   # база B0 круга 1
        ({"ansambl": 5}, 0.0, 1.0, 0, 2),                         # пустой: Шарп ровно 0, мера ровно 1,000
        ({"ansambl": 20}, 0.2, 1.5, 12, 2), ({"ansambl": 10, "kriterij": "dohodnost"}, -0.1, 1.99, 9, 2),
        ({"ansambl": 1}, -0.1, 1.9901, 9, 2)])
    tabl = tmp_path / "tabl"
    tabl.mkdir()
    pd.DataFrame([{"krug": 1, "nomer": 1, "strategiya": "S5", "mera_strategii": 2.0, "vhodov_vsego": 40, "pustoj": "нет"}]
                 ).to_csv(tabl / "m_krug1_varianty.csv", index=False)
    kart = {"varianty": {n: {"gruppa": "г", "otlichie": "о", "pole": {}} for n, *_ in spisok[1:]}}
    df = T2.tablica_variantov(kart, 2, spisok[1:], reestr, papka / "krug2", tabl)
    assert list(df["sharpe_vyshe_nulya"]) == ["нет", "да", "нет", "нет"]  # ровно 0 — не выше нуля
    assert list(df["pustoj"]) == ["да", "нет", "нет", "нет"]
    assert list(df["uluchshil_bazu"]) == ["да"] * 4  # прежнее определение (мера < базы) — пустой тоже «да»
    assert list(df["uluchshil_bazu_d010"]) == ["нет", "да", "да", "да"]  # Д-010: пустой не улучшает базу
    assert list(df["luchshaya_proshlyh"]) == [2.0] * 4
    assert list(df["uluchshil_luchshuyu"]) == ["нет", "да", "да", "нет"]  # шаг 0,01: 1,99 — да, 1,9901 — нет; пустой — нет
    assert list(df["poschitan_v_kruge"]) == [2] * 4 and df.columns[-1] == "poschitan_v_kruge"
    monkeypatch.setattr(T2, "sharpe_vyshe_nulya", lambda x: "да" if x >= 0 else "нет")
    ploho = T2.tablica_variantov(kart, 2, spisok[1:], reestr, papka / "krug2", tabl)
    assert list(ploho["sharpe_vyshe_nulya"])[0] == "да", "подложенная ошибка «Шарп ≥ 0» меняет таблицу: проверка выше её ловит"


def test_m_krug2_m_pary_perestroyka_po_pravilu_d010_staraya_stroka_ostayotsya(tmp_path):
    put = tmp_path / "m_pary.csv"
    put.write_text("krug,nomer_S5,nomer_S6,mera_S5,mera_S6,mera,planka\n1,5,8,0.982122,1.0,1.0,нет\nвсе,5,8,0.982122,1.0,1.0,нет\n",
                   encoding="utf-8")
    df = pd.DataFrame([_stroka(5, 0.982122, 0.02, 41)] + [{**_stroka(i, m, sh, v), "strategiya": "S6"}
                                                          for i, m, sh, v in ((8, 1.0, 0.0, 0), (9, 1.074, -0.15, 29))])
    itog = T.tablica_pary(1, df, put, vse=df)
    f = pd.read_csv(put, dtype={"krug": str})
    assert list(f.columns)[-1] == "pravilo"
    assert list(f["pravilo"]) == ["до Д-010", "до Д-010", "Д-010", "Д-010"] and len(itog) == 4
    assert list(f.loc[:1, "nomer_S6"]) == [8, 8] and list(f.loc[2:, "nomer_S6"]) == [9, 9]  # прежние строки не потеряны
    assert list(f["krug"]) == ["1", "все", "1", "все"] and f.loc[2, "mera"] == pytest.approx(1.074)
    T.tablica_pary(1, df, put, vse=df)  # повтор не дублирует
    assert len(pd.read_csv(put)) == 4


# --- карточка K2 ----------------------------------------------------------------------------------------------------------------
def test_m_krug2_opisaniya_K2_18_i_17_hashi_razlichny_i_ne_ravny_krugu_1():
    kart = K.zagruzit_kartochku("K2")
    assert sorted(kart["varianty"]) == [str(i) for i in range(201, 219)]
    spisok = K.spisok_variantov(kart)
    assert [sum(s == st for _, s, _, _ in spisok) for st in ("S5", "S6")] == [18, 17] and len(spisok) == 35
    assert not any(s == "S6" and n == "209" for n, s, _, _ in spisok)  # № 209 — только S5
    h1 = {h for _, _, _, h in K.spisok_variantov(K.zagruzit_kartochku("K1"))}
    assert len({h for _, _, _, h in spisok}) == 35 and not ({h for _, _, _, h in spisok} & h1)  # новых попыток ровно 35


def test_m_krug2_opisaniya_K2_sovpadayut_s_tablicej_kartochki():
    kart = K.zagruzit_kartochku("K2")
    tekst = (ROOT / "docs/plany/diap/kartochki/K2.md").read_text(encoding="utf-8")
    stroki = re.findall(r"^\| (2\d\d) \| ([^|]+) \| ([^|]+) \| ([^|]+) \|$", tekst, flags=re.M)
    assert len(stroki) == 18
    for n, strategii, variant, otkuda in stroki:
        z = kart["varianty"][n]
        assert z["otlichie"] == variant.strip() and z["gruppa"] == otkuda.strip(), n
        assert tuple(z.get("strategii", ("S5", "S6"))) == tuple(x.strip() for x in strategii.split(",")), n


def test_m_krug2_polya_K2_po_tablice():
    p = {n: M.normirovat(dict(z["pole"], strategiya="S5")) for n, z in K.zagruzit_kartochku("K2")["varianty"].items()}
    dpk, fiks = "dohodnost_k_prosadke", "fiks_do_2021"
    assert (p["201"]["kriterij"], p["201"]["ansambl"], p["201"]["ansambl_po_raznym_ryadam"]) == (dpk, 10, True)
    assert (p["202"]["ansambl"], p["203"]["ansambl"]) == (5, 20)
    assert (p["204"]["okno"], p["204"]["kriterij"], p["204"]["ansambl_po_raznym_ryadam"]) == (fiks, dpk, True)
    assert (p["207"]["okno"], p["207"]["ansambl"], p["208"]["ansambl"]) == (fiks, 1, 20)
    assert (p["209"]["pereotbor"], p["209"]["kriterij"]) == ("kvartal", dpk)
    assert (p["210"]["ob_ekt"], p["210"]["kriterij"]) == ("obshchie", dpk)
    assert (p["212"]["kriterij"], p["212"]["okno"]) == ("dolya_pribylnyh_bumag", fiks)
    assert p["213"]["ob_ekt"] == "obshchie" and p["213"]["ansambl_po_raznym_ryadam"] and p["213"]["ansambl"] == 10
    assert (p["214"]["vybor_ex"], p["215"]["vybor_sig"], p["216"]["kriterij"]) == ("blok", "blok", dpk)
    assert p["217"]["sostav"] == p["218"]["sostav"] == "po_srednemu_setki_okna" and "vybor_ex" not in p["217"]
    assert all(v["okno"] == "rasshir" for n, v in p.items() if n in ("201", "202", "203", "209", "210", "213", "214", "215", "216", "217", "218"))


# --- выбор по 2018–2021 ----------------------------------------------------------------------------------------------------------
def _d_vybor(strok):
    rows = []
    for s, n, sharpe_v, vh_v, sharpe_t in strok:
        r = {"strategiya": s, "krug": 1, "nomer": n, "otlichie": "", "hash": f"{s}{n}", "sharpe_ew": sharpe_t,
             "mera_strategii": 1.0 + n / 100, "sharpe_vyshe_nulya": "нет", **{k: 0.1 for k in M.POKAZ if k != "sharpe_ew"}}
        r.update({f"{k}_2018_2021": 0.1 for k in M.POKAZ})
        r.update({"sharpe_ew_2018_2021": sharpe_v, "vhodov_vsego_2018_2021": vh_v})
        rows.append(r)
    return pd.DataFrame(rows)


def test_m_krug2_vybor_po_validacii_sharpe_sredi_ne_menshe_17_vhodov_ravenstvo_nomer():
    d = _d_vybor([("S5", 1, 0.9, 16, -0.2), ("S5", 2, 0.4, 17, 0.1), ("S5", 3, 0.4, 40, -0.3), ("S5", 4, 0.1, 99, 0.2),
                  ("S6", 1, -0.5, 30, -0.4), ("S6", 2, 0.2, 5, 0.3)])
    lu = VY.vybrat(d)
    assert lu["S5"]["nomer"] == 2  # № 1 — лучший Шарп, но 16 входов (< 17); № 2 и № 3 равны — меньший номер
    assert lu["S6"]["nomer"] == 1  # № 2 имеет 5 входов — не допущен
    f = VY.stroki(d)
    assert list(f["stroka"]) == ["выбран по 2018–2021", "выбран по 2018–2021", "пара выбранных"] and f.iloc[2]["planka"] == "нет"
    assert f.iloc[2]["mera_strategii"] == pytest.approx(max(1.02, 1.01))
    assert len(VY.stroki(d[d["strategiya"] == "S5"])) == 1  # одна стратегия без допущенных вариантов — пары нет
