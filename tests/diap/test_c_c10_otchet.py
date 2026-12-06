"""Ц11е (круг 10, ДОП3 раздел 6 и 5): отчёт — колонки «кр.8 / отбор», отказ без пересчёта, таблица В, новые строки (без 1 % сделок, срез января–
февраля 2026, сдвиг выхода), ширина ≤ 60 знаков в записанном файле; фразы текста правил для новых полей; соседи устойчивости для новых полей.
Известные ответы считает тест (ручной ряд из `test_c_stress`), а не код проекта. Только синтетика и временные каталоги."""
import copy
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c as C  # noqa: E402
import c_otchet as OT  # noqa: E402
import c_otchet_dop as DOP  # noqa: E402
import c_progon as PR  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_variant as VA  # noqa: E402
import c_vorota as VO  # noqa: E402
import luchshij_c_tekst as TX  # noqa: E402
import luchshij_c_ustoj as LU  # noqa: E402
import test_c_c10_stress as CS  # noqa: E402
import test_c_otchet as TO  # noqa: E402
import test_c_progon as P  # noqa: E402
import test_c_stress as S  # noqa: E402

pok = TO.pok
OKNO_V = P.OKNA["V"]
STARYJ = "kod-do-dividendov"


def rst(nomer, s, h, p, sha="sha-1"):
    r = TO.reestr_stroka(nomer, s, h, p)
    r["sha_koda"] = sha
    return r


def vor(nomer, nom_otk, s, h, pv, sha="sha-1", **kw):
    v = TO.vorota_stroka(nomer, nom_otk, s, h, pv, **kw)
    v["sha_koda"], v["nomer_otkrytiya"] = sha, str(nom_otk)
    return v


def dve_pary():
    """Круг 8: S5 № 2 (открытие 1), S6 № 3 (открытие 2), код прежний; отбор: S5 № 4 (открытие 17), S6 № 5 (открытие 18), код текущий
    (дивиденды введены в круге 10: открытия 1–16 — без них, с 17-го — с ними; sha_koda открытий 17, 18 не входит в множество кр.8)."""
    reestr = [rst(1, "S5", "a" * 16, pok(0.2, 1.0, -3.0, 50.0), STARYJ), rst(2, "S5", "b" * 16, TO.S5R, STARYJ), rst(3, "S6", "c" * 16, TO.S6R, STARYJ),
              rst(4, "S5", "d" * 16, pok(0.5, 1.5, -2.0, 55.0)), rst(5, "S6", "e" * 16, pok(1.5, 3.0, -4.0, 60.0))]
    vorota = [vor(2, 1, "S5", "b" * 16, TO.S5V, STARYJ), vor(3, 2, "S6", "c" * 16, TO.S6V, STARYJ),
              vor(4, 17, "S5", "d" * 16, pok(0.4, 1.6, -2.0, 55.0, n=1000)), vor(5, 18, "S6", "e" * 16, pok(1.2, 3.0, -4.0, 60.0, n=1000))]
    return reestr, vorota


def tab(reestr, vorota, **kw):
    return TO.tablica(reestr, vorota, **kw).split("\n")


def yach(metka, *znach):
    return TO.stroka_tablicy(metka, *znach)


# ---------- колонки кр.8 / отбор ----------

def test_kolonki_kr8_i_otbor_izvestnyj_otvet():
    t = tab(*dve_pary())
    assert yach("показатель", "S5 кр.8", "S6 кр.8", "S5 отб.", "S6 отб.") in t
    assert yach("№ варианта", "№2", "№3", "№4", "№5") in t
    assert yach("Шарп", "0,32", "1,03", "0,40", "1,20") in t                  # пров.: V открытий; кр.8 — 1 и 2, отбор — 9 и 10
    assert yach("Шарп", "0,64", "2,06", "0,50", "1,50") in t                  # таблица «Разработка»: R строк реестра
    assert "Мера пары, %: кр.8 75,0; отб. 75,0" not in t and any(s.startswith("Мера пары, %: кр.8 ") and "; отб. " in s for s in t)
    assert any(s.startswith("Планка: кр.8 ") for s in t) and "Разработка 2015–2021" in t and "Круг 8: как открыто / с дивидендами" in t
    assert "Открыто прежним кодом (без див.):" in t and "  S5 кр.8, S6 кр.8" in t        # открытия 9, 10 — текущим кодом: не помечены


def test_otbor_beret_posledniuyu_stroku_pary_a_ne_stroku_otkrytiya():
    """Пара отбора — по `R_mera` последней строки реестра пары: у d пересчёт лучше e (при строке открытия — хуже)."""
    reestr = [rst(4, "S5", "d" * 16, pok(0.1, 1.0, -3.0, 50.0)), rst(5, "S5", "e" * 16, TO.S5R), rst(6, "S5", "d" * 16, pok(0.9, 1.8, -1.9, 57.8))]
    vorota = [vor(4, 17, "S5", "d" * 16, TO.S5V), vor(5, 18, "S5", "e" * 16, TO.S5V)]
    t = tab(reestr, vorota)
    razr = t[t.index("Разработка 2015–2021"):]
    yacheyka = lambda stroki, metka: next(x for x in stroki if x.startswith(metka))[16 + 22:16 + 33].strip()   # noqa: E731 — 3-я колонка (S5 отб.)
    assert yacheyka(razr, "№ варианта") == "№4" and yacheyka(razr, "Шарп") == "0,90"   # числа — последней строки пары (6); номер — строка, под которой открыто (4)
    assert yacheyka(t, "№ варианта") == "№4"                                              # было «№6»: в таблицах проверки — строка открытия (Ц12в, п. 2)


def test_mutaciya_otbor_po_stroke_otkrytiya_lovitsya(monkeypatch):
    def po_starym(reestr, vorota, s):
        po_nomeru = {r["nomer"]: r for r in reestr}
        otkr = {v["nomer"]: v for v in vorota if v["strategiya"] == s and int(v["nomer_otkrytiya"]) > OT.POSLE_PROSMOTRA}
        lo = PR.luchshij([po_nomeru[n] for n in otkr])
        return (lo, otkr[lo["nomer"]]) if lo else (None, None)
    monkeypatch.setattr(OT, "vybor_otbora", po_starym)
    with pytest.raises(AssertionError):
        test_otbor_beret_posledniuyu_stroku_pary_a_ne_stroku_otkrytiya()


def test_net_otkrytij_otbora_kolonki_otb_procherk():
    reestr, vorota = dve_pary()
    t = tab(reestr, vorota[:2])
    assert yach("Шарп", "0,32", "1,03", "—", "—") in t and yach("№ варианта", "№2", "№3", "—", "—") in t
    assert "  S5 отб.: не запускалось" in t


def test_otkaz_bez_perescheta_perechen_nepereschitannyh():
    reestr, vorota = dve_pary()
    reestr[3]["sha_koda"] = STARYJ                                                      # открытие 17 — последняя строка пары прежним кодом
    with pytest.raises(OT.OtkazOtcheta, match="S5 №17") as e:
        TO.tablica(reestr, vorota)
    assert "S6 №18" not in str(e.value)
    reestr[4]["sha_koda"] = STARYJ
    with pytest.raises(OT.OtkazOtcheta, match="S5 №17, S6 №18"):
        TO.tablica(reestr, vorota)
    reestr[3]["sha_koda"] = reestr[4]["sha_koda"] = "sha-1"
    TO.tablica(reestr, vorota)                                                          # все пересчитаны — отчёт строится
    assert OT.nepereschitannye(reestr, [dict(vorota[2], hash="z" * 16)], "sha-1") == ["S5 №17"]   # пары нет в реестре — тоже не пересчитана


def test_komanda_otchet_otkaz_kod_2_i_fajl_ne_pishetsya(tmp_path, capsys):
    P.zapolnit(tmp_path)
    r = RE.chitat(tmp_path)[0]
    VO._dopisat_csv(VO.put_vorot(tmp_path), VO.KOLONKI, {"strategiya": r["strategiya"], "hash": r["hash"], "nomer": r["nomer"], "nomer_otkrytiya": "9"})
    assert C.main(["--otchet"], papka=tmp_path, dannye=P.Dannye("sha-novyj"), pokaz=P.Pokaz()) == 2
    assert "S5 №9" in capsys.readouterr().err                                           # перечень непересчитанных — в stderr
    assert not (tmp_path / "otchet.md").exists()
    assert C.main(["--otchet"], papka=tmp_path, dannye=P.Dannye("sha-1"), pokaz=P.Pokaz()) == 0
    assert (tmp_path / "otchet.md").exists()


# ---------- без див. и таблица В ----------

def test_pometka_bez_div_dlya_kolonok_proshlogo_koda():
    reestr, vorota = dve_pary()
    vorota[2]["sha_koda"] = STARYJ
    t = tab(reestr, vorota)
    assert "  S5 кр.8, S6 кр.8, S5 отб." in t and "S6 отб." not in "  ".join(t[t.index("Открыто прежним кодом (без див.):") + 1:][:1])


def test_tablica_v_s_div_iz_peresch_i_prochet_bez_nego():
    reestr, vorota = dve_pary()
    i = "Круг 8: как открыто / с дивидендами"
    bez = tab(reestr, vorota)
    assert yach("показатель", "S5 откр.", "S5 с див.", "S6 откр.", "S6 с див.") in bez[bez.index(i):]
    assert yach("Шарп", "0,32", "—", "1,03", "—") in bez[bez.index(i):]
    per = [dict(vor(2, 1, "S5", "b" * 16, pok(0.25, 1.0, -2.0, 50.0, n=1000)), nomer_otkrytiya_bazy="1")]
    s = tab(reestr, vorota, peresch=per)
    assert yach("Шарп", "0,32", "0,25", "1,03", "—") in s[s.index(i):]
    assert yach("Доходность, %", "1,80", "1,00", "3,70", "—") in s[s.index(i):]
    per.append(dict(per[0], V_sharpe_ew="0.1"))                                         # повторный пересчёт: берётся последняя строка
    assert yach("Шарп", "0,32", "0,10", "1,03", "—") in tab(reestr, vorota, peresch=per)


# ---------- новые строки: без 1 % сделок, срез 2026, сдвиг выхода ----------

def test_bez_1pct_sdelok_izvestnyj_otvet_i_chislo_snyatyh():
    d, s = CS.dni_sdelki(130)                                                           # k = round(1,3) = 1; ceil дал бы 2
    kr = CS.stavka_dnej("2021-11-01", "2026-03-01", 0.08)
    luch = s.sort_values("rezultat").iloc[-1]
    ozh = d.copy()
    m = (ozh["ticker"] == luch["ticker"]) & (ozh["den"] == luch["vyhod"].normalize())
    ozh.loc[m, "net"] -= luch["rezultat"]
    sh1 = S.sharpe_ruchnoj(ozh, kr, OKNO_V, 3)
    reestr, vorota = dve_pary()
    t = tab(reestr, vorota, chitat_dni=lambda n: (d, kr), chitat_sdelki=lambda n: s)
    assert yach("Шарп без 1% сд.", *[OT._s(sh1)] * 4) in t and yach("Снято сделок", "1", "1", "1", "1") in t
    assert abs(sh1 - S.sharpe_ruchnoj(d, kr, OKNO_V, 3)) > 1e-3
    t = tab(reestr, vorota, chitat_dni=lambda n: (d, kr))                                # сделок нет — тире, не ноль
    assert yach("Снято сделок", "—", "—", "—", "—") in t and yach("Шарп без 1% сд.", "—", "—", "—", "—") in t


def test_srez_yanvar_fevral_2026_izvestnyj_otvet_cal_pervoj_daty():
    d = CS.dni_2026()
    kr = CS.stavka_dnej(kr=0.16)
    sh, doh, n = CS.srez_ruchnoj(d, kr, OKNO_V, *P.OKNA["V26"])
    reestr, vorota = dve_pary()
    t = tab(reestr, vorota, chitat_dni=lambda nom: (d, kr))
    assert "Январь–февраль 2026 (срез ряда, 05.01–03.02)" in t
    assert yach("Шарп", *[OT._s(sh)] * 4) in t[t.index("Январь–февраль 2026 (срез ряда, 05.01–03.02)"):]
    assert yach("Дох. за срез, %", *[OT._s(doh)] * 4) in t and yach("Дней", *[str(n)] * 4) in t
    assert any(x.startswith("  мало дней (< 30): S5 кр.8") for x in t) == (n < 30)
    pervaya = d[d["den"] >= P.OKNA["V26"][0]]["den"].min()
    assert (pervaya - pd.Timestamp("2025-12-30")).days == 6                              # данные таковы, что cal первой даты среза — 6, не 1


def test_sdvig_vyhoda_min_max_po_strokam_ustojchivosti_bazy():
    reestr, vorota = dve_pary()
    h = "b" * 16
    ust = [{"strategiya": "S5", "hash_bazy": h, "parametr": "vremya_vyhoda", "V_sharpe_ew": "0.3"},
           {"strategiya": "S5", "hash_bazy": h, "parametr": "vyhod_okno", "V_sharpe_ew": "0.5"},
           {"strategiya": "S5", "hash_bazy": h, "parametr": "vtoroe.vremya_vyhoda", "V_sharpe_ew": "-0.1"},
           {"strategiya": "S5", "hash_bazy": h, "parametr": "top_n", "V_sharpe_ew": "9"},          # не про выход
           {"strategiya": "S5", "hash_bazy": h, "parametr": "vremya_vyhoda", "V_sharpe_ew": ""},   # нет числа
           {"strategiya": "S5", "hash_bazy": "z" * 16, "parametr": "vremya_vyhoda", "V_sharpe_ew": "7"}]   # чужая база
    t = tab(reestr, vorota, ustoj_stroki=ust)
    i = t.index("Сдвиг выхода ± бар: мин … макс (Шарп V)")                              # было «  S5 кр.8: -0,10 … 0,50» одним склеенным диапазоном
    assert t[i + 1:i + 4] == ["  S5 кр.8 (база 0,32):", "    выход ночного правила: 0,30 … 0,50", "    выход второго правила: -0,10 … -0,10"]
    assert t[i + 4:i + 6] == ["  S6 кр.8 (база 1,03): не считалось —", "    соседи считались только для пар отбора; прежний код"]
    assert "  S5 отб. (база 0,40): не запускалось" in t                                      # у отбора база есть (открытие 9), строк соседей нет
    assert DOP.sdvig_vyhoda(ust, "S5", h, "nochnoe") == (0.3, 0.5) and DOP.sdvig_vyhoda(ust, "S5", h, "vtoroe") == (-0.1, -0.1)
    assert DOP.sdvig_vyhoda(None, "S5", h) is None and DOP.sdvig_vyhoda(ust, "S6", h) is None


def test_upproshenie_dividenda_stroka_est_i_rovno_60():
    t = tab(*dve_pary())
    s = "Упрощение: дивиденд зачтён в день отсечки, после налога 13 %"
    assert s in t and len(s) == 60


# ---------- ширина записанного файла ----------

def shirina_fajla(papka):
    return max(len(x) for x in (Path(papka) / "otchet.md").read_text(encoding="utf-8").split("\n"))


def test_fajl_otcheta_kazhdaya_stroka_ne_bolshe_60_i_est_novye_razdely(tmp_path):
    P.zapolnit(tmp_path)
    assert C.main(["--otchet"], papka=tmp_path, dannye=P.Dannye(), pokaz=P.Pokaz()) == 0
    assert shirina_fajla(tmp_path) <= 60
    tekst = (tmp_path / "otchet.md").read_text(encoding="utf-8")
    assert "S5 кр.8" in tekst and "Сдвиг выхода" in tekst and "Упрощение: дивиденд" in tekst


def test_shirina_61_znak_otkaz_i_mutaciya_lovitsya(monkeypatch):
    with pytest.raises(ValueError, match="61"):
        OT._strok("x" * 61)
    krajnie = pok(-12.3456, -123.456, -99.99, 100.0, ekspoz=100.0, sdel=1234.5678)
    reestr = [rst(1, "S5", "a" * 16, krajnie), rst(2, "S6", "b" * 16, krajnie)]
    vorota = [vor(1, 1, "S5", "a" * 16, krajnie), vor(2, 2, "S6", "b" * 16, krajnie)]
    assert max(len(x) for x in tab(reestr, vorota)) <= 60

    def shirina_vsego():
        monkeypatch.setattr(OT, "SHIRINA", 400)                                         # мутант: проверка ширины выключена, число раздувает столбец
        bol = pok(1.0e15, 1.0, -1.0, 50.0)
        assert max(len(x) for x in tab([rst(1, "S5", "a" * 16, bol)], [vor(1, 1, "S5", "a" * 16, bol)])) <= 60
    with pytest.raises(AssertionError):
        shirina_vsego()


# ---------- фразы текста правил для новых полей ----------

B6 = {"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "storony": "long", "perenos": True, "derzhat_dnej": 2, "vremya_vyhoda": "10:00",
      "okno_vhoda": ["10:30", "17:00"], "vwap": "den", "otkl_atr": 1.0, "top_n": 3, "ves": "1/N"}
V2 = {"rezhim": "otskok", "storony": "long", "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:00", "okno_vhoda": ["10:30", "16:00"],
      "vwap": "den", "otkl_atr": 1.0}
V2_S5 = {"rezhim": "otskok", "storony": "long", "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:00", "okno_vhoda": ["10:30", "16:00"],
         "urovni": ["R1"], "podtverzhdenie": True}
B5 = {"strategiya": "S5", "tf": "H1", "rezhim": "otskok", "storony": "obe", "urovni": ["S1", "R1"]}
NOVYE_B6 = {"vyhod_okno": ["10:00", "10:30"], "stop_pct": 2.5, "predel_nochi": 2, "sila_po": "obem", "filtr_obem_vremya": {"k": 1.5, "dnej": 20}}
NOVYE_B5 = {"urovni_vid": "fibo", "urovni_period": "ned", "urovni": ["S3", "R3"]}
NOVYE_V2 = {"top_n": 2, "vyhod_okno": ["10:00", "10:30"], "filtr_obem_vremya": {"k": 2, "dnej": 10}}


def tekst(op):
    return " ".join(" ".join(TX.pravila_slovami(VA.normalizovat(copy.deepcopy(op)))).split())   # без переносов строк: подстроки ищутся целиком


def varianty_fraz():
    """[(метка, описание без поля, описание с полем)] — по одному изменению: каждое новое поле базы, S5 и второго правила."""
    for k, v in NOVYE_B6.items():
        yield k, B6, dict(B6, **{k: v})
    for k, v in NOVYE_B5.items():
        yield k, B5, dict(B5, **{k: v})
    b = dict(B6, vtoroe={"opisanie": V2, "ves_pervogo": 0.5})
    for k, v in NOVYE_V2.items():
        yield "vtoroe." + k, b, dict(b, vtoroe={"opisanie": dict(V2, **{k: v}), "ves_pervogo": 0.5})
    b5 = dict(B5, storony="long", vtoroe={"opisanie": V2_S5, "ves_pervogo": 0.5})
    for k, v in (("urovni_vid", "kamarilya"), ("urovni_period", "mes")):
        yield "vtoroe." + k, b5, dict(b5, vtoroe={"opisanie": dict(V2_S5, **{k: v}), "ves_pervogo": 0.5})


def proverit_novye_polya():
    pokryto = set()
    for imya, bez, s in varianty_fraz():
        assert tekst(bez) != tekst(s), f"поле {imya} не названо в тексте правил"
        pokryto.add(imya)
    assert {i for i in pokryto if "." not in i} >= TX.NOVYE, sorted(TX.NOVYE - pokryto)
    assert {i[7:] for i in pokryto if i.startswith("vtoroe.")} >= TX.POLYA_VTOROGO_VSE - TX.POLYA_VTOROGO


def test_kazhdoe_novoe_pole_daet_frazu():
    proverit_novye_polya()


def test_frazy_nazyvayut_znacheniya():
    t = tekst(dict(B6, **NOVYE_B6))
    assert "окна [10:00; 10:30)" in t and "из 3 баров" in t and "на 2,5 %" in t and "не больше 2 бумаг" in t
    assert "объём бара, делённый на средний объём" in t and "1,5 × средний объём баров бумаги с тем же временем" in t and "за 20 её предыдущих" in t
    assert "17/3" in t or "17/2" in t
    assert "17/2" in tekst(dict(B6, top_n=None, predel_nochi=2))                          # размер 1/N без top_n: 17/predel_nochi
    f = tekst(dict(B5, urovni_vid="fibo", urovni_period="ned"))
    assert "0,382" in f and "недели" in f and "R3" in tekst(dict(B5, urovni=["R3"])) and "R3 = H+2(P−L)" in tekst(dict(B5, urovni=["R3"]))
    assert "S3→S2→S1→P→R1→R2→R3" in tekst(dict(B5, urovni=["R3"])) and "S2→S1→P→R1→R2" in tekst(B5)
    assert "(H+L+2C)/4" in tekst(dict(B5, urovni_vid="vudi")) and "C + 1,1" in tekst(dict(B5, urovni_vid="kamarilya"))
    assert "месяца" in tekst(dict(B5, urovni_period="mes")) and "Уровни дня считаются" in tekst(B5)   # прежний текст прежнего варианта


def test_vtoroe_top_n_i_okno_v_tekste():
    t = tekst(dict(B6, vtoroe={"opisanie": dict(V2, **NOVYE_V2), "ves_pervogo": 0.5}))
    assert "не больше 2 бумаг (события одного момента" in t and "выход по средней цене окна [10:00; 10:30)" in t and "с тем же временем" in t


def test_mutaciya_pole_bez_frazy_lovitsya(monkeypatch):
    monkeypatch.setattr(TX, "_vyhod_okno", lambda *a, **k: "")
    with pytest.raises(AssertionError, match="vyhod_okno"):
        proverit_novye_polya()


def test_neizvestnoe_pole_vse_eshche_otkaz():
    with pytest.raises(TX.OtkazTeksta):
        TX.proverit_polya(dict(VA.normalizovat(copy.deepcopy(B6)), vydumannoe=1))
    assert "vtoroe.top_n" not in str(TX.POLYA_VTOROGO_VSE) and "top_n" in TX.POLYA_VTOROGO_VSE


# ---------- соседи устойчивости для новых полей ----------

def sosedi_baza(**izm):
    op = VA.normalizovat(dict(B6, **izm))
    return {(s["parametr"], s["kuda"]): s for s in LU.sosedi(op)}, op


def proverit_sosedej_okna():
    ss, op = sosedi_baza(vyhod_okno=["10:00", "10:30"], okno_vhoda=["10:30", "17:00"])
    # окно целиком + vremya_vyhoda (= начало окна) на бар вверх (10:10) и вниз (09:50): остальное в описании прежнее
    for kuda, a, b in (("10:00–10:30→10:10–10:40", "10:10", "10:40"), ("10:00–10:30→09:50–10:20", "09:50", "10:20")):
        s = ss.get(("vyhod_okno", kuda))
        assert s is not None, kuda
        assert s["opisanie"]["vyhod_okno"] == [a, b] and s["opisanie"]["vremya_vyhoda"] == a
        assert s["hash"] == VA.hash_opisaniya(dict(op, vyhod_okno=[a, b], vremya_vyhoda=a))


def test_sosedi_vyhod_okno_celikom_vmeste_s_vremenem_vyhoda():
    proverit_sosedej_okna()
    ss, _ = sosedi_baza(vyhod_okno=["10:00", "10:30"], okno_vhoda=["10:30", "17:00"])
    assert not any(p == "vremya_vyhoda" for p, _ in ss)                                  # время выхода отдельно от окна — недопустимо, сосед не строится


def test_mutaciya_okno_sosedi_ne_stroyatsya_lovitsya(monkeypatch):
    monkeypatch.setattr(LU, "_vremya_sdvig", lambda t, m: None)
    with pytest.raises(AssertionError):
        proverit_sosedej_okna()


def test_sosedi_stop_pct_predel_nochi_i_urovni_r3():
    ss, op = sosedi_baza(stop_pct=2.0, predel_nochi=2, top_n=None)
    assert {k for p, k in ss if p == "stop_pct"} == {"2→1,5", "2→2,5"} and {k for p, k in ss if p == "predel_nochi"} == {"2→1", "2→3"}
    assert ss[("stop_pct", "2→1,5")]["opisanie"]["stop_pct"] == 1.5
    ss, _ = sosedi_baza(stop_pct=0.5, predel_nochi=1, top_n=None)                        # граница: 0 % и 0 бумаг недопустимы
    assert {k for p, k in ss if p == "stop_pct"} == {"0,5→1"} and {k for p, k in ss if p == "predel_nochi"} == {"1→2"}
    s5 = LU.sosedi(VA.normalizovat(dict(B5, urovni=["R2"])))
    assert any(s["opisanie"]["urovni"] == ["R3"] for s in s5)                            # у R2 теперь есть сосед R3
    s5 = LU.sosedi(VA.normalizovat(dict(B5, urovni=["R3"])))
    assert [s["opisanie"]["urovni"] for s in s5 if s["parametr"] == "urovni"] == [["R2"]]   # у R3 — только R2, вверх соседа нет, без падения


# ---------- Ц12в: правка таблицы владельца по разбору Ц12а ----------

import c_otchet_tab as TB  # noqa: E402


def peresch_stroka(nomer, nom_otk, s, h, sha8, pv):
    """Строка `cel/peresch.csv` настоящего формата: хэш — `<хэш>@<sha8>` (разбор Ц12а, дефект 1)."""
    return dict(vor(nomer, nom_otk, s, h + "@" + sha8, pv), nomer_otkrytiya_bazy=str(nom_otk))


def test_tablica_v_nahodit_peresch_s_hashem_do_sobaki_i_mutaciya_lovitsya(monkeypatch):
    reestr, vorota = dve_pary()
    per = [peresch_stroka(9, 1, "S5", "b" * 16, "4f8d628f", pok(0.25, 1.0, -2.0, 50.0, n=1000))]
    i = "Круг 8: как открыто / с дивидендами"

    def prover():
        t = tab(reestr, vorota, peresch=per)
        assert yach("Шарп", "0,32", "0,25", "1,03", "—") in t[t.index(i):]                  # хэш в файле с «@», в vorota — чистый
        assert "пересчёт кодом 4f8d628f" in t                                              # код пересчёта не текущий (sha-1): число печатается с пометкой
    prover()
    per.append(peresch_stroka(10, 1, "S5", "b" * 16, "4f8d628f", pok(0.10, 1.0, -2.0, 50.0, n=1000)))   # последняя строка варианта
    assert yach("Шарп", "0,32", "0,10", "1,03", "—") in tab(reestr, vorota, peresch=per)
    per.pop()
    assert "пересчёт кодом sha-1" in tab(reestr, vorota, peresch=[peresch_stroka(9, 1, "S5", "b" * 16, "sha-1", pok(0.25, 1.0, -2.0, 50.0))])
    monkeypatch.setattr(TB, "peresch_posl", lambda p: {(x["strategiya"], x["hash"]): x for x in (p or [])})   # мутант: поиск по хэшу целиком
    with pytest.raises(AssertionError):
        prover()


def otbor_prezhnim_kodom():
    """Пара отбора: S5 открыт прежним кодом (открытие 9) и пересчитан с дивидендами (строка реестра 6 — повтор новым кодом), S6 — текущим."""
    reestr, vorota = dve_pary()
    reestr.append(rst(6, "S5", "d" * 16, pok(0.45, 1.5, -2.0, 55.0)))
    vorota[2]["sha_koda"] = STARYJ
    return reestr, vorota, [peresch_stroka(11, 17, "S5", "d" * 16, "abcd1234", pok(0.35, 1.6, -2.0, 55.0, n=1000))]


def test_tablica_otbora_i_mera_pary_otbora_s_dividendami_izvestnyj_otvet(monkeypatch):
    reestr, vorota, per = otbor_prezhnim_kodom()
    i = "Отбор: как открыто / с дивидендами"
    t = tab(reestr, vorota, peresch=per)
    assert yach("Шарп", "0,40", "0,35", "1,20", "1,20") in t[t.index(i):]                  # S6 открыт текущим кодом: «с див.» — его открытие
    assert "пересчёт кодом abcd1234" in t[t.index(i):]
    a, b = OT._pok(per[0], "V"), OT._pok(vorota[3], "V")
    assert f"Мера пары отбора с дивидендами, %: {OT._m(P.Pokaz.mera_pary(a, b))}" in t
    assert f"Планка с дивидендами: кр.8 —; отб. {P.Pokaz.planka(a, b)}" in t               # кр.8 без пересчёта — тире
    assert OT._m(P.Pokaz.mera_pary(a, b)) != OT._m(P.Pokaz.mera_pary(OT._pok(vorota[2], "V"), b))   # число с дивидендами отличается от открытого
    bez = tab(reestr, vorota)
    assert i not in bez and "Мера пары отбора с дивидендами, %: —" in bez                   # нет пересчёта — таблицы нет, мера пары неизвестна, не открытая
    monkeypatch.setattr(TB, "s_div", lambda para, sha, po: (OT._pok(para[1], "V"), None))     # мутант: числа открытия вместо пересчёта
    with pytest.raises(AssertionError):
        assert f"Мера пары отбора с дивидендами, %: {OT._m(P.Pokaz.mera_pary(a, b))}" in tab(reestr, vorota, peresch=per)


def test_nomera_otkrytij_stroka_reestra_i_povtor_novym_kodom():
    reestr, vorota = dve_pary()
    assert "Открытие №: 1, 2, 17, 18" in tab(reestr, vorota)                               # отдельной строкой; «№» только у строки реестра
    assert not any("№9" in x or "№10" in x for x in tab(reestr, vorota)[:50] if x.startswith("После"))
    reestr.append(rst(6, "S5", "b" * 16, pok(0.80, 1.8, -1.9, 57.8)))                       # повтор варианта кр.8 (строка 2) новым кодом
    t = tab(reestr, vorota)
    r = t[t.index("Разработка 2015–2021"):]
    assert yach("№ варианта", "№2", "№3", "№4", "№5") in r and yach("Шарп", "0,80", "2,06", "0,50", "1,50") in r   # числа нового кода, номер — открытия
    assert "Повтор новым кодом: стр. реестра" in r and "  S5 кр.8 6" in r
    assert "S5 кр.8 прежним кодом: Шарп 0,64; мера 50,0" in r                               # прежние числа круга 8 — строкой ниже
    assert not any(x.startswith("S5 отб. прежним") for x in r)                               # отбор открыт текущим кодом: повтора нет


def test_legenda_5_8_strok_i_podpisi_dsr_i_zadnim_chislom_po_vsem_otkrytiyam():
    t = tab(*dve_pary())
    assert 5 <= len(TB.legenda()) <= 8 and t[:len(TB.legenda())] == TB.legenda()
    shapka = "\n".join(t[:8])
    for chast in ("кр.8 — итог вне выборки (открытия 1–8)", "отб. — отбор после просмотра проверки (открытия с 9)", "Отст. — отставание от цели, %",
                  "Мера — наибольшее отставание", "6 — все не хуже цели", "DSR — вероятность", "PSR — то же", "срез дневного ряда проверки, 05.01–03.02"):
        assert chast in shapka, chast
    assert "DSR при N попыток (разр. — разработка, пров. — проверка)" in t and not any(x.startswith("Круг 8 (до просмотра") for x in t)
    reestr = [rst(i, "S5", chr(96 + i) * 16, pok(0.2 + 0.01 * i, 1.0, -3.0, 50.0)) for i in range(1, 13)]
    vorota = [vor(i, i, "S5", chr(96 + i) * 16, pok(0.1 * i, 1.8, -1.9, 57.8, n=1000)) for i in range(1, 13)]
    t = tab(reestr, vorota)
    assert "  S5 №12 мера V" in "\n".join(t) and "  среди всех 12 открытий (S5 12, S6 0)" in t       # лучший — открытие 12, не только открытия 1–8


# ---------- Ц12г: «без дивидендов» — по множеству sha_koda открытий 1–16, не по текущему sha_koda ----------

def otkrytie_17_chuzhim_kodom():
    """Пара отбора: S5 — открытие 17 кодом `4f8d628f…` (не текущий sha-1 и не из открытий 1–16); S6 — открытие 13 прежним кодом + пересчёт."""
    reestr, vorota = dve_pary()
    vorota[2]["sha_koda"] = "4f8d628f" + "0" * 56
    vorota[3].update(nomer_otkrytiya="13", sha_koda=STARYJ)
    per = [peresch_stroka(11, 13, "S6", "e" * 16, "abcd1234", pok(2.0, 3.0, -4.0, 60.0, n=1000))]
    return reestr, vorota, per


def test_otkrytie_17_chuzhogo_sha_s_dividendami_i_mutaciya_tekushchij_sha_lovitsya(monkeypatch):
    reestr, vorota, per = otkrytie_17_chuzhim_kodom()
    bd = OT.sha_bez_div(vorota)
    assert OT.bez_dividendov(vorota[2], bd) is False and OT.bez_dividendov(vorota[0], bd) is True

    def prover():
        t = tab(reestr, vorota, peresch=per)
        i = t.index("Отбор: как открыто / с дивидендами")
        assert yach("Шарп", "0,40", "0,40", "1,20", "2,00") in t[i:]                        # S5 с див. = число открытия; S6 — пересчёт
        assert "пересчёт кодом abcd1234" in t[i:]
        assert not any("S5 отб. прежним кодом" in x for x in t)
        assert "  S5 кр.8, S6 кр.8, S6 отб." in t                                           # S5 отб. в «без див.» не назван
        a, b = OT._pok(vorota[2], "V"), OT._pok(per[0], "V")
        assert f"Мера пары отбора с дивидендами, %: {OT._m(P.Pokaz.mera_pary(a, b))}" in t
    prover()
    monkeypatch.setattr(OT, "bez_dividendov", lambda v, bd: v.get("sha_koda") != "sha-1")   # мутант: сравнение с текущим sha_koda
    with pytest.raises(AssertionError):
        prover()
