"""Ц6: `--ustoj` — сдвиг параметров на шаг через ворота (на подменах `dannye`, `dvizhok`, `pokaz`; настоящих данных тест не касается).
Известный ответ — набор соседей по словарю шагов; инварианты — разрешение дирижёра, замок до чтения, один раз, `vorota.csv` и реестр не пишутся."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_reestr as RE  # noqa: E402
import c_variant as VA  # noqa: E402
import c_vorota as VO  # noqa: E402
import luchshij_c as LC  # noqa: E402
import luchshij_c_tekst as TX  # noqa: E402
import luchshij_c_ustoj as US  # noqa: E402
import test_c_progon as P  # noqa: E402

OP = VA.normalizovat({"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "storony": "long", "otkl_atr": 0.4, "filtr_obem": 2.0, "top_n": 3,
                      "okno_vhoda": ["11:00", "17:00"], "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:10", "razmer": 0.5})
HASH = VA.hash_opisaniya(OP)
OZHIDAEMYE = {("otkl_atr", "0,4→0,3"), ("otkl_atr", "0,4→0,5"), ("filtr_obem", "2→1,5"), ("filtr_obem", "2→2,5"), ("top_n", "3→2"), ("top_n", "3→4"),
              ("derzhat_dnej", "1→2"), ("vremya_vyhoda", "10:10→10:00"), ("vremya_vyhoda", "10:10→10:20"),
              ("okno_vhoda[0]", "11:00→10:50"), ("okno_vhoda[0]", "11:00→11:10"), ("okno_vhoda[1]", "17:00→16:50"), ("okno_vhoda[1]", "17:00→17:10")}


def razreshenie(papka, nomer=1, **izm):
    z = {"v": 1, "data": "2026-12-07", "nomer": nomer, "razreshil": "dirizhyor", **izm}
    VO._dopisat_csv(US.put_razresheniya(papka), US.KOLONKI_RAZRESHENIYA, z)


def gotov(papka, razresh=True, otkryta=True, sha="sha-1"):
    RE.dopisat({"strategiya": "S6", "hash": HASH, "opisanie": RE.kanon_json(OP), "sha_koda": "sha-1", "dopushchen": 1}, papka)
    if otkryta:
        VO._dopisat_csv(VO.put_vorot(papka), VO.KOLONKI, {"v": 1, "nomer_otkrytiya": 1, "nomer": 1, "strategiya": "S6", "hash": HASH, "sha_koda": sha, "sverka_R": 1})
    if razresh:
        razreshenie(papka)
    m = P.mody()
    m.pop("variant")
    return m


def pochti_bez_izmenenij(papka):
    return {n: (Path(papka) / n).read_bytes() for n in ("reestr.csv", "reestr_pechat.csv", "vorota.csv") if (Path(papka) / n).exists()}


def otkaz_ili_oshibka(fn, tekst=""):
    """Ожидает `SystemExit(2)` с «отказ:»; иначе AssertionError (чтобы мутации ловились обычным assert)."""
    try:
        fn()
    except SystemExit as e:
        assert e.code == 2 and str(e).startswith("отказ:") and tekst in str(e)
        return
    raise AssertionError("отказа нет")


def proverit_bez_razresheniya(papka):
    m = gotov(papka, razresh=False)
    otkaz_ili_oshibka(lambda: US.ustoj(1, papka=papka, **m), "propuska_ustoj.csv")
    assert m["dannye"].zagruzki == [] and not US.put_prosmotrov(papka).exists() and not VO.put_zamka(papka).exists()


def proverit_vorota_ne_pisany(papka):
    m = gotov(papka)
    do = pochti_bez_izmenenij(papka)
    stroki = US.ustoj(1, papka=papka, **m)
    assert pochti_bez_izmenenij(papka) == do and len(stroki) == len(US.sosedi(OP))


# ---------- соседи ----------

def test_sosedi_izvestnyj_otvet_i_razmer_ne_sdvigaetsya():
    ss = US.sosedi(OP)
    assert {(s["parametr"], s["kuda"]) for s in ss} == OZHIDAEMYE
    assert all(s["opisanie"]["razmer"] == 0.5 and s["hash"] != HASH for s in ss) and len({s["hash"] for s in ss}) == len(ss)


def test_sosedi_nedopustimye_otbrasyvayutsya():
    op = VA.normalizovat({"strategiya": "S5", "urovni": ["R2"], "rezhim": "proboj", "top_n": 17, "filtr_obem": 0.5, "perenos": False, "vremya_vyhoda": "00:00"})
    ss = {(s["parametr"], s["kuda"]) for s in US.sosedi(op)}
    assert ("top_n", "17→18") not in ss and ("top_n", "17→16") in ss          # верхняя граница
    assert ("filtr_obem", "0,5→0") not in ss and ("filtr_obem", "0,5→1") in ss  # число > 0
    assert ("urovni", "R2→R1") in ss and ("urovni", "R2→P") not in ss          # соседний уровень, не любой
    assert not [k for k in ss if k[0] == "vremya_vyhoda" and k[1].endswith("23:59")] and ("vremya_vyhoda", "00:00→01:00") in ss


def test_sosedi_filtr_sma_tolko_pri_vklyuchennom_filtre():
    bez = {s["parametr"] for s in US.sosedi(VA.normalizovat({"strategiya": "S5"}))}
    s_filtrom = {(s["parametr"], s["kuda"]) for s in US.sosedi(VA.normalizovat({"strategiya": "S5", "filtr_trend": "po_trendu", "trend_sma": 100}))}
    assert "trend_sma" not in bez and {("trend_sma", "100→50"), ("trend_sma", "100→200")} <= s_filtrom


def test_sosedi_vtoroe_pravilo_i_ves_pervogo():
    op = VA.normalizovat({"strategiya": "S6", "storony": "long", "vtoroe": {"opisanie": {"storony": "long", "otkl_atr": 1.0, "filtr_obem": 2.0}, "ves_pervogo": 0.5}})
    ss = {(s["parametr"], s["kuda"]) for s in US.sosedi(op)}
    assert {("vtoroe.otkl_atr", "1→0,9"), ("vtoroe.otkl_atr", "1→1,1"), ("vtoroe.filtr_obem", "2→2,5"), ("vtoroe.ves_pervogo", "0,5→0,4"),
            ("vtoroe.ves_pervogo", "0,5→0,6")} <= ss


# ---------- отказы до замка ----------

def test_bez_razresheniya_otkaz_zagruzchik_ne_vyzvan_zamka_net(tmp_path):
    proverit_bez_razresheniya(tmp_path)


@pytest.mark.parametrize("izm", [{"razreshil": ""}, {"razreshil": "  "}, {"data": ""}, {"nomer": 2}])
def test_razreshenie_nepolnoe_ili_chuzhoe_otkaz(tmp_path, izm):
    m = gotov(tmp_path, razresh=False)
    razreshenie(tmp_path, **izm)
    otkaz_ili_oshibka(lambda: US.ustoj(1, papka=tmp_path, **m), "propuska_ustoj.csv")
    assert m["dannye"].zagruzki == [] and not VO.put_zamka(tmp_path).exists()


def test_baza_ne_otkryta_otkaz(tmp_path):
    m = gotov(tmp_path, otkryta=False)
    otkaz_ili_oshibka(lambda: US.ustoj(1, papka=tmp_path, **m), "не открывалась")
    assert m["dannye"].zagruzki == []


def test_sha_koda_otkrytiya_ne_ravno_tekushchemu_otkaz(tmp_path):
    m = gotov(tmp_path, sha="staryj")
    otkaz_ili_oshibka(lambda: US.ustoj(1, papka=tmp_path, **m), "sha_koda")
    assert m["dannye"].zagruzki == [] and not VO.put_zamka(tmp_path).exists()


def test_chuzhoj_katalog_pri_nastoyashchih_putyah_otkaz(tmp_path):
    otkaz_ili_oshibka(lambda: US.ustoj(1, papka=tmp_path), "чужой каталог")
    assert not VO.put_zamka(tmp_path).exists()


# ---------- успех, замок до чтения, повтор ----------

def test_ustoj_zapisyvaet_prosmotry_zamki_do_chteniya_i_ne_pishet_v_vorota(tmp_path):
    m = gotov(tmp_path)
    do = pochti_bez_izmenenij(tmp_path)
    stroki = US.ustoj(1, papka=tmp_path, **m)
    ss = US.sosedi(OP)
    assert len(stroki) == len(ss) == 13
    assert m["dannye"].zagruzki == [("proverka", "M10", False)]                  # одно чтение на всех соседей
    zamok = {z["hash"] for z in m["dannye"].zamok_pri_zagruzke[0]}
    assert {s["hash"] for s in ss} <= zamok                                      # замки всех соседей записаны ДО чтения
    zapisano = RE.chitat_csv(US.put_prosmotrov(tmp_path))
    assert len(zapisano) == 13 and {r["hash"] for r in zapisano} == {s["hash"] for s in ss} and {r["hash_bazy"] for r in zapisano} == {HASH}
    assert all(math.isfinite(RE.chislo(r["R_sharpe_ew"])) and math.isfinite(RE.chislo(r["V_sharpe_ew"])) and r["nomer"] == "1" for r in zapisano)
    assert pochti_bez_izmenenij(tmp_path) == do                                  # реестр, печать, vorota.csv — байт в байт


def test_ustoj_povtor_otkaz_zagruzchik_ne_vyzvan(tmp_path):
    m = gotov(tmp_path)
    US.ustoj(1, papka=tmp_path, **m)
    n = len(m["dannye"].zagruzki)
    otkaz_ili_oshibka(lambda: US.ustoj(1, papka=tmp_path, **m), "уже записаны")
    assert len(m["dannye"].zagruzki) == n == 1


def test_ustoj_zamok_soseda_uzhe_est_otkaz_posle_padeniya(tmp_path):
    """Прежний запуск упал после замка (просмотры не записаны): повтор запрещён, данные не читаются."""
    m = gotov(tmp_path)
    VO._dopisat_csv(VO.put_zamka(tmp_path), VO.KOLONKI_ZAMKA, {"v": 1, "vremya": "x", "nomer": 1, "strategiya": "S6", "hash": US.sosedi(OP)[0]["hash"]})
    otkaz_ili_oshibka(lambda: US.ustoj(1, papka=tmp_path, **m), "замок соседа")
    assert m["dannye"].zagruzki == [] and not US.put_prosmotrov(tmp_path).exists()


def test_ustoj_sboj_odnogo_soseda_zapisan_v_stroku(tmp_path):
    m = gotov(tmp_path)
    orig = m["dvizhok"].poschitat
    m["dvizhok"].poschitat = lambda r, op, s_poziciyami=False: (_ for _ in ()).throw(RuntimeError("плечо")) if op["top_n"] == 4 else orig(r, op, s_poziciyami)
    zapisano = US.ustoj(1, papka=tmp_path, **m)
    plohie = [z for z in zapisano if z["oshibka"]]
    assert len(plohie) == 1 and "плечо" in plohie[0]["oshibka"] and len(RE.chitat_csv(US.put_prosmotrov(tmp_path))) == 13


def test_komanda_ustoj_kod_0_i_otkaz_kod_2(tmp_path, capsys):
    m = gotov(tmp_path)
    assert LC.main(["--ustoj", "1"], papka=tmp_path, **m) == 0 and "Шарп V" in capsys.readouterr().out
    assert LC.main(["--ustoj", "1"], papka=tmp_path, **m) == 2 and "отказ:" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        LC.main(["--ustoj", "1", "--check"], papka=tmp_path, **m)


# ---------- свод и таблица ----------

def test_svodka_sosedej_doli():
    n, d0, dz = US.svodka_sosedej([{"V_sharpe_ew": "0.5"}, {"V_sharpe_ew": "-0.1"}, {"V_sharpe_ew": "0.2"}, {"V_sharpe_ew": ""}], 0.3)
    assert n == 3 and d0 == pytest.approx(2 / 3) and dz == pytest.approx(2 / 3)
    n, d0, dz = US.svodka_sosedej([{"V_sharpe_ew": "0.5"}, {"V_sharpe_ew": "-0.1"}], -0.2)       # знак базы отрицательный
    assert d0 == 0.5 and dz == 0.5
    assert US.svodka_sosedej([], 0.1)[0] == 0


def test_tablica_sosedej_shirina_i_md_pri_zapisannyh_prosmotrah(tmp_path):
    m = gotov(tmp_path)
    US.ustoj(1, papka=tmp_path, **m)
    st = TX.tablica_sosedej(RE.chitat_csv(US.put_prosmotrov(tmp_path)), None)
    assert len(st) == 2 + 2 * 13 and max(len(x) for x in st) <= 60       # Ц15б: две строки заголовка и две строки на соседа (было 14 — одна)


# ---------- мутации ----------

def test_mutaciya_ustoj_pishet_v_vorota_csv_lovitsya(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    proverit_vorota_ne_pisany(tmp_path / "a")                                    # исправный код проходит
    orig = US._dopisat

    def s_zapisyu_v_vorota(papka, stroka):
        orig(papka, stroka)
        VO._dopisat_csv(VO.put_vorot(papka), VO.KOLONKI, {"v": 1, "nomer_otkrytiya": 99, "nomer": stroka["nomer"], "strategiya": stroka["strategiya"],
                                                        "hash": stroka["hash"]})
    monkeypatch.setattr(US, "_dopisat", s_zapisyu_v_vorota)
    (tmp_path / "b").mkdir()
    with pytest.raises(AssertionError):
        proverit_vorota_ne_pisany(tmp_path / "b")


def test_mutaciya_ustoj_bez_proverki_razresheniya_lovitsya(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    proverit_bez_razresheniya(tmp_path / "a")                                    # исправный код отказывает
    monkeypatch.setattr(US, "_razreshenie", lambda papka, nomer: [{"data": "x", "razreshil": "x"}])
    (tmp_path / "b").mkdir()
    with pytest.raises(AssertionError):
        proverit_bez_razresheniya(tmp_path / "b")
