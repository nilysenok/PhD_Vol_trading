"""M3, раздел А (замечания аналитика кода круга 1): ключ входов (Д5) и готовность варианта; ключ статистик окон с двумя
комиссиями; оболочка круга (zapustit_krug, sostavit_zadachi, tablicy_kruga): общие параметры одни на все бумаги, повтор не
дублирует строки таблиц, пропуск готовых, тот же вариант в другом круге. Мутации: «готовность только по хэшу описания»,
«ключ статистик без комиссии», «общие параметры считаются по бумаге»."""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_krug as K  # noqa: E402
import m_krug_tablicy as T  # noqa: E402
import m_otbor as M  # noqa: E402
import m_vhody as V  # noqa: E402
import m_yadro as YD  # noqa: E402
import test_m_sintez as S  # noqa: E402

TIKERY = ("AAA", "BBB", "CCC")
KART = {"varianty": {"01": {"gruppa": "база", "otlichie": "—", "pole": {"ansambl": 5}},
                     "02": {"gruppa": "что выбирается", "otlichie": "общие", "pole": {"ob_ekt": "obshchie", "ansambl": 5}},
                     "03": {"gruppa": "состав", "otlichie": "по среднему сетки", "pole": {"sostav": "po_srednemu_setki_okna"}},
                     "04": {"gruppa": "окно", "otlichie": "последние 2 года", "pole": {"okno": "poslednie_2_let", "ansambl": 5}}}}
FAJL_STAVKI = M.F_STAVKA_VETKI


def kesh_dve():
    """Синтетический кэш с двумя «стратегиями» (одна сетка 3×2×2, одни ряды): S5 и S6."""
    k = S.kesh_iz_cen({t: S.ceny(700 + i) for i, t in enumerate(TIKERY)})
    for t in TIKERY:
        k._poz[("S6", t)] = k._poz[("S5", t)]
    k.razmery["S6"], k.strategii, k._opis = (3, 2, 2), ["S5", "S6"], lambda s: S.ANAL["S5"]
    return k


@pytest.fixture(autouse=True)
def karta_podmena(monkeypatch):
    monkeypatch.setattr(K, "zagruzit_kartochku", lambda kartochka: KART)


def progon(tmp_path, krug=1, **kw):
    kw.setdefault("kesh", kesh_dve())
    K.zapustit_krug("KX", krug, 0, tmp_path / "kesh", put_reestr=tmp_path / "reestr.csv", tabl=tmp_path / "tabl", **kw)


def stroki_reestra(tmp_path):
    return K.chitat_reestr(tmp_path / "reestr.csv")


# --- ключ входов (Д5) ----------------------------------------------------------------------------------------------------------
def test_m_krug2_klyuch_vhodov_smena_kazhdogo_vhoda_nazyvaetsya(tmp_path, monkeypatch):
    kod = tmp_path / "kod"
    kod.mkdir()
    (kod / "m_x.py").write_text("a = 1")
    papka = tmp_path / "kesh"
    papka.mkdir()
    (papka / "manifest.json").write_text('{"a": 1}')
    stavka, celi = tmp_path / "stavka.csv", tmp_path / "celi.csv"
    stavka.write_text("1"), celi.write_text("1")
    monkeypatch.setattr(V, "PAPKA_KODA", kod)
    snimok = lambda: V.vhody(papka, stavka, celi, ("m_x.py",))  # noqa: E731
    do = snimok()
    assert V.izmenilos(do, snimok()) == [] and V.klyuch(do) == V.klyuch(snimok())
    for imya, izmenit in (("stavka", lambda: stavka.write_text("2")), ("celi", lambda: celi.write_text("2")),
                          ("manifest", lambda: (papka / "manifest.json").write_text('{"a": 2}')),
                          ("kod/m_x.py", lambda: (kod / "m_x.py").write_text("a = 2"))):
        izmenit()
        posle = snimok()
        assert V.izmenilos(do, posle) == [imya] and V.klyuch(do) != V.klyuch(posle), imya
        with pytest.raises(V.OtkazVhodov, match=imya.replace("/", "/")):
            V.proverit(do, posle, "вариант 01")
        stavka.write_text("1"), celi.write_text("1"), (papka / "manifest.json").write_text('{"a": 1}'), (kod / "m_x.py").write_text("a = 1")


def test_m_krug2_klyuch_vhodov_real_kod_i_fajly_stavki():
    vh = V.vhody(M.KESH_PO_UMOLCHANIYU, None)
    assert set(vh) >= {"stavka", "celi", "manifest"} | {f"kod/{f}" for f in V.KOD_DVIZHKA}
    assert "нет файла" not in vh.values() and len(vh["stavka"]) == 64


def kopiya_stavki(tmp_path):
    """Копия ряда ставки ветки, где последний шаг (22.12.2025) изменён: 16,00 % → 17,00 %."""
    tekst = FAJL_STAVKI.read_text(encoding="utf-8")
    assert "2025-12-22,16.00," in tekst
    kopiya = tmp_path / "stavka_kopiya.csv"
    kopiya.write_text(tekst.replace("2025-12-22,16.00,", "2025-12-22,17.00,"), encoding="utf-8")
    return kopiya


def narushenie_gotovnosti(tmp_path):
    """None, если после смены ставки при посчитанных вариантах повтор отказывается (OtkazVhodov: «stavka»), реестр не менялся."""
    progon(tmp_path)
    reestr = (tmp_path / "reestr.csv").read_bytes()
    try:
        progon(tmp_path, stavka=str(kopiya_stavki(tmp_path)))
    except V.OtkazVhodov as e:
        return None if "stavka" in str(e) and (tmp_path / "reestr.csv").read_bytes() == reestr else f"отказ без имени входа: {e}"
    return "повтор при другой ставке не отказал (молчаливая смесь)"


def test_m_krug2_smena_stavki_pri_poschitannom_variante_otkaz(tmp_path):
    assert narushenie_gotovnosti(tmp_path) is None


def test_m_krug2_mutaciya_gotovnost_tolko_po_hashu_lovitsya(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "vybrat_k_schetu", lambda spisok, reestr, pk, vh, pereschitat=False: [
        x for x in spisok if x[3] not in {r["hash"] for r in reestr}])  # прежнее поведение: хэш описания и есть итог
    assert narushenie_gotovnosti(tmp_path) is not None, "тест не поймал готовность варианта только по хэшу описания"


def test_m_krug2_pereschet_yavnym_klyuchom_dobavlyaet_stroki_staraya_ostayotsya(tmp_path):
    progon(tmp_path)
    do = (tmp_path / "reestr.csv").read_bytes()
    n = len(stroki_reestra(tmp_path))
    progon(tmp_path, stavka=str(kopiya_stavki(tmp_path)), pereschitat=True)
    posle = (tmp_path / "reestr.csv").read_bytes()
    assert posle.startswith(do) and len(stroki_reestra(tmp_path)) == 2 * n  # старые строки на месте, новые — с новым ключом
    kl = [r["klyuch_vhodov"] for r in stroki_reestra(tmp_path)]
    assert len(set(kl)) == 2 and kl[:n] == [kl[0]] * n and kl[n:] == [kl[n]] * n


def test_m_krug2_stroka_bez_klyucha_ne_gotova_otkaz_bez_podtverzhdeniya(tmp_path):
    """M8a: одно определение «ключ действует» (m_klyuchi) — строка без ключа не готова и не молчит; повтор отказывает, реестр цел."""
    progon(tmp_path)
    r0 = (tmp_path / "reestr.csv").read_bytes().split(b"\r\n")
    r0 = [r if i == 0 else r.rsplit(b",", 1)[0] + b"," for i, r in enumerate(r0) if r or i == 0]  # ключ стёрт: строки до правила Д5
    (tmp_path / "reestr.csv").write_bytes(b"\r\n".join(r0) + b"\r\n")
    do = (tmp_path / "reestr.csv").read_bytes()
    with pytest.raises(V.OtkazVhodov, match="не действует"):
        progon(tmp_path)
    assert (tmp_path / "reestr.csv").read_bytes() == do and len(stroki_reestra(tmp_path)) == 8


# --- оболочка круга -----------------------------------------------------------------------------------------------------------
def test_m_krug2_obolochka_povtor_ne_dubliruet_tablicy_i_propuskaet_gotovye(tmp_path, monkeypatch):
    k = kesh_dve()
    progon(tmp_path, kesh=k)
    fajly = sorted((tmp_path / "tabl").glob("*.csv"))
    do = {f.name: f.read_bytes() for f in fajly}
    assert {"m_krug1_varianty.csv", "m_pary.csv", "m_luchshij_po_tikeram.csv", "m_luchshij_parametry.csv"} <= set(do)
    assert len(stroki_reestra(tmp_path)) == 8 and len(pd.read_csv(tmp_path / "tabl" / "m_luchshij_po_tikeram.csv")) == 6
    monkeypatch.setattr(M, "pozicii_strategii", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("пересчёт готового")))
    progon(tmp_path, kesh=k)
    progon(tmp_path, kesh=k)
    assert {f.name: f.read_bytes() for f in sorted((tmp_path / "tabl").glob("*.csv"))}.keys() == do.keys()
    for f in fajly:
        if f.name != "m_pary.csv":
            assert f.read_bytes() == do[f.name], f.name
    pary = pd.read_csv(tmp_path / "tabl" / "m_pary.csv", dtype={"krug": str})
    assert list(pary["krug"]) == ["1", "все"] and len(stroki_reestra(tmp_path)) == 8
    assert len(pd.read_csv(tmp_path / "tabl" / "m_luchshij_po_tikeram.csv")) == 6  # строки лучшей пары не задвоены


def obshchie_odni(tmp_path):
    """None, если у варианта «общие параметры» набор конфигураций один и тот же на всех бумагах в каждом периоде переотбора."""
    progon(tmp_path, nomera=None)
    pk = tmp_path / "kesh" / "krug1"
    reg = {(r["strategiya"], r["opisanie"]): r["hash"] for r in stroki_reestra(tmp_path)}
    h = next(h for (s, o), h in reg.items() if s == "S5" and '"ob_ekt": "obshchie"' in o)
    _, karta = K.prochitat_chasti(pk, h, TIKERY)
    po_datam = {}
    for _, t, d, cfgs in karta:
        po_datam.setdefault(d, set()).add(tuple(cfgs))
    return None if all(len(v) == 1 for v in po_datam.values()) else f"наборы различаются: {po_datam}"


def test_m_krug2_obshchie_parametry_odni_na_vseh_bumagah(tmp_path):
    assert obshchie_odni(tmp_path) is None


def test_m_krug2_mutaciya_obshchie_po_bumage_lovitsya(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "vse_bumagi", lambda v: False)  # общие параметры уходят в задачи по одной бумаге
    assert obshchie_odni(tmp_path) is not None, "тест не поймал «общие параметры» из отбора по каждой бумаге"


def test_m_krug2_sostavit_zadachi_obshchie_i_sostav_odnoj_zadachej_S6_pervoj():
    kesh = kesh_dve()
    spisok = K.spisok_variantov(KART)
    zad = K.sostavit_zadachi(Path("p"), Path("pk"), [(n, s, v, h) for n, s, v, h in spisok], kesh.tikery)
    assert [z[2] for z in zad[:3]] == ["S6", "S6", "S6"] and zad[0][3] is None  # S6: общие/состав, затем по бумагам
    for s in ("S5", "S6"):
        vse = [z for z in zad if z[2] == s and z[3] is None]
        assert len(vse) == 1 and {v["ob_ekt"] == "obshchie" or v["sostav"] != "vse" for _, v in vse[0][4]} == {True}
        assert len(vse[0][4]) == 2  # варианты 02 и 03
        po_bumage = [z for z in zad if z[2] == s and z[3] is not None]
        assert sorted(z[3] for z in po_bumage) == sorted(TIKERY) and all(len(z[4]) == 2 for z in po_bumage)  # варианты 01 и 04


def test_m_krug2_tot_zhe_variant_v_drugom_kruge_ne_padaet_i_ne_dayot_vtoroj_popytki(tmp_path):
    k = kesh_dve()
    progon(tmp_path, 1, kesh=k)
    do = (tmp_path / "reestr.csv").read_bytes()
    progon(tmp_path, 2, kesh=k)  # те же описания в круге 2: KeyError раньше
    assert (tmp_path / "reestr.csv").read_bytes() == do  # второй попытки нет
    d2 = pd.read_csv(tmp_path / "tabl" / "m_krug2_varianty.csv")
    d1 = pd.read_csv(tmp_path / "tabl" / "m_krug1_varianty.csv")
    assert len(d2) == 8 and (d2["poschitan_v_kruge"] == 1).all() and (d2["krug"] == 2).all()
    assert list(d2["mera_strategii"]) == list(d1["mera_strategii"])  # в таблице круга 2 — ссылка на прежний (его числа)


# --- ключ статистик окон: две комиссии -------------------------------------------------------------------------------------------
def _ravnye_li(k, tmp_path):
    v1, v2 = (M.normirovat({"strategiya": "S5", "ansambl": 1, "komissiya_otbora": c}) for c in (0.0005, 0.0040))
    pk = K.papka_kruga(tmp_path, 1)
    K.vypolnit_zadachu(k, pk, "S5", k.tikery, [(M.hash_opisaniya(v), v) for v in (v1, v2)], 8)  # статистики одной группы общие
    chasti = {}
    for v in (v1, v2):
        itog, _ = K.prochitat_chasti(pk, M.hash_opisaniya(v), k.tikery)
        otdelno = M.pozicii_strategii(k, "S5", v, M.Statistiki(), tikery=k.tikery)
        chasti[v["komissiya_otbora"]] = [np.array_equal(itog[t][1], otdelno[t][1]) for t in k.tikery]
    return chasti, [M.pozicii_strategii(k, "S5", v, M.Statistiki(), tikery=k.tikery) for v in (v1, v2)]


def test_m_krug2_kluch_statistik_dve_komissii_te_zhe_pozicii_chto_otdelno(tmp_path):
    k = S.kesh_iz_cen({t: S.ceny(710 + i) for i, t in enumerate(TIKERY)})
    chasti, (a, b) = _ravnye_li(k, tmp_path)
    assert all(all(x) for x in chasti.values())
    assert any(not np.array_equal(a[t][1], b[t][1]) for t in k.tikery), "предпосылка: комиссии отбора дают разные позиции"


def test_m_krug2_mutaciya_kluch_statistik_bez_komissii_lovitsya(tmp_path, monkeypatch):
    k = S.kesh_iz_cen({t: S.ceny(710 + i) for i, t in enumerate(TIKERY)})

    def poluchit(self, kesh, s, t, a, b, comm):  # ключ (стратегия, бумага, a, b) — без комиссии
        kl = (s, t, a, b)
        if kl not in self.d:
            pos, _ = kesh.poz(s, t)
            self.d[kl] = YD.statistiki_okna(np.asarray(pos), kesh.lr(t), kesh.god_id(t), a, b, comm)
        return self.d[kl]

    monkeypatch.setattr(M.Statistiki, "poluchit", poluchit)
    chasti, _ = _ravnye_li(k, tmp_path)
    assert not all(all(x) for x in chasti.values()), "тест не поймал ключ статистик без комиссии"


def test_m_krug2_zapolnit_klyuch_e1_tolko_posle_sverki_i_tolko_varianty_01(tmp_path, monkeypatch):
    """Строкам варианта 01 круга 1 без ключа — текущий ключ после сверки с E1; остальные строки и прежние байты не тронуты."""
    import test_m_krug_oborot as OB
    monkeypatch.setattr(K, "zagruzit_kartochku", lambda kartochka: OB.KART)
    put, papka = tmp_path / "reestr.csv", tmp_path / "kesh"
    OB._reestr_e1(put)
    chuzhoj = ["x", "hhhh", "{}"] + [0.1] * 24 + [0, "нет", "да", 1, "S5"]
    with open(put, encoding="utf-8", newline="") as f:
        stroki0 = [r + [""] * (len(M.KOLONKI_REESTRA) - len(r)) for r in csv.reader(f)]  # у строк реестра есть пустое поле ключа
    with open(put, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(stroki0 + [chuzhoj + [""]])
    papka.mkdir()
    (papka / "manifest.json").write_text("{}")
    for s in ("S5", "S6"):
        K._put_dop(K.papka_kruga(papka, 1), M.hash_opisaniya(K.opisanie(OB.KART, "01", s))).write_text(
            '{"bumag_bez_pozicij": 0, "vhodov_vsego": 3}')
    do = put.read_bytes()
    n, kl = K.zapolnit_klyuch_e1("K1", 1, put, papka)
    stroki = K.chitat_reestr(put)
    assert n == 2 and [r["klyuch_vhodov"] for r in stroki] == [kl, kl, ""]  # ключ — у двух строк варианта 01, у чужой — пусто
    assert K.zapolnit_klyuch_e1("K1", 1, put, papka)[0] == 0  # повтор ничего не меняет
    for staraya, novaya in zip(do.split(b"\r\n"), put.read_bytes().split(b"\r\n")):
        assert novaya.startswith(staraya)  # прежние байты строк — префикс
    OB._reestr_e1(put, 1e-6)  # сверка не прошла — ключ не записывается
    with pytest.raises(SystemExit):
        K.zapolnit_klyuch_e1("K1", 1, put, papka)


def test_m_krug2_obolochka_reestr_format_klyuch_vhodov_sprava(tmp_path):
    progon(tmp_path)
    with open(tmp_path / "reestr.csv", encoding="utf-8", newline="") as f:
        zag = next(csv.reader(f))
    assert zag[-2:] == ["strategiya", "klyuch_vhodov"] and all(r["klyuch_vhodov"] for r in stroki_reestra(tmp_path))
    assert T.PRAVILO_NOVOE == "Д-010"
