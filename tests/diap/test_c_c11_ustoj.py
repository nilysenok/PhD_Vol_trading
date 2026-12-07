"""Ц13е (круг 11, ДОП4 разделы 8, 9, 6 и 12): соседи по выходу для пары круга 8 (пара открыта другим кодом), шаги полей круга 11, блок кр.8 и
«Шарп без лучших 5 %» пакета, фразы текста правил. Синтетика с известным ответом; настоящих данных и сети тест не касается.
Мутации — monkeypatch внутри теста: мутант обязан ронять проверку (`pytest.raises(AssertionError)`); «замок после чтения» — подложена в код вручную
(список «мутация → тест» — в `GATES_C13e.md`)."""
import os
import sys
from math import ceil
from pathlib import Path

import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_pokazateli as PK  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_stress as ST  # noqa: E402
import c_variant as VA  # noqa: E402
import c_vorota as VO  # noqa: E402
import c_vorota_sverka as SV  # noqa: E402
import luchshij_c as LC  # noqa: E402
import luchshij_c_tablicy as TB  # noqa: E402
import luchshij_c_tekst as TX  # noqa: E402
import luchshij_c_ustoj as US  # noqa: E402
import test_c_c7a as C7  # noqa: E402
import test_c_c10_stress as S10  # noqa: E402
import test_c_luchshij as T  # noqa: E402
import test_c_luchshij_ustoj as TU  # noqa: E402
import test_c_progon as P  # noqa: E402

KOD_OTKRYTIYA, KOD_PERESCHETA, KOD_TEKUSHCHIJ = "sha-open", "sha-old", "sha-1"   # открытие без дивидендов / пересчёт-просмотр / текущий (как 26af2cbe, 4f8d628f)
NOMER_TEK = 3                                                                  # строка пары с текущим кодом (как 542 для № 274)
OP_S5 = VA.normalizovat({"strategiya": "S5", "tf": "H1", "rezhim": "proboj", "storony": "long", "urovni": ["R3"], "filtr_obem": 1.0, "top_n": 3,
                         "perenos": False, "vremya_vyhoda": "13:00", "okno_vhoda": ["11:00", "17:00"]})
OP_S6 = VA.normalizovat({"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "storony": "long", "otkl_atr": 0.4, "filtr_obem": 2.0, "top_n": 3,
                         "okno_vhoda": ["11:00", "17:00"], "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:10", "razmer": 0.5,
                         "vtoroe": {"opisanie": {"storony": "long", "otkl_atr": 1.0, "perenos": False, "vremya_vyhoda": "18:00"}, "ves_pervogo": 0.5}})
VYHOD_S5 = {("vremya_vyhoda", "13:00→12:00"), ("vremya_vyhoda", "13:00→14:00")}
VYHOD_S6 = {("vremya_vyhoda", "10:10→10:00"), ("vremya_vyhoda", "10:10→10:20"), ("vtoroe.vremya_vyhoda", "18:00→17:50"),
            ("vtoroe.vremya_vyhoda", "18:00→18:10")}


def _znach(k, i, sdvig):
    return 100 if k.endswith(("n_dnej", "vhodov")) else 0.5 + 0.01 * i + (sdvig if k == "R2_prosadka_pct" else 0.0)


def _R(sdvig=0.0, baza=0.0):
    """Столбцы R, R1, R2 и `R_mera` строки реестра; `sdvig` — расхождение одного столбца, `baza` — общий сдвиг (чужая строка)."""
    return {k: _znach(k, i, sdvig) + (0.0 if k.endswith(("n_dnej", "vhodov")) else baza) for i, k in enumerate(US.KOLONKI_SVERKI_R)}


def _stroka_peresch(s, h, kod, nomer=1):
    z = {"v": 1, "nomer_otkrytiya": 1, "nomer": nomer, "strategiya": s, "hash": f"{h}@{kod[:8]}", "sha_koda": kod, "nomer_otkrytiya_bazy": 1}
    z.update({f"V_{k}": 1.0 for k in RE.POKAZ9})
    return {**z, "V_sharpe_ew": 0.8, "V_n_dnej": 1000, "V_vhodov": 300}


def gotov_kr8(papka, op=OP_S5, peresch=True, sdvig=0.0, razresh=NOMER_TEK, kod_otkr=KOD_OTKRYTIYA, kod_peresch=KOD_PERESCHETA):
    """Реестр: 1 — открытие (R свои), 2 — код пересчёта (R общие), 3 — текущий код (R общие, `sdvig` — у строки 2); vorota, peresch, разрешение."""
    h, s = VA.hash_opisaniya(op), op["strategiya"]
    kor = {"strategiya": s, "hash": h, "opisanie": RE.kanon_json(op), "dopushchen": 1}
    RE.dopisat({**kor, "sha_koda": kod_otkr, **_R(baza=0.1)}, papka)
    RE.dopisat({**kor, "sha_koda": kod_peresch, **_R(sdvig)}, papka)
    RE.dopisat({**kor, "sha_koda": KOD_TEKUSHCHIJ, **_R()}, papka)
    VO._dopisat_csv(VO.put_vorot(papka), VO.KOLONKI, {"v": 1, "nomer_otkrytiya": 1, "nomer": 1, "strategiya": s, "hash": h, "sha_koda": kod_otkr, "sverka_R": 1})
    if peresch:
        VO._dopisat_csv(SV.put_peresch(papka), VO.KOLONKI_PERESCH, _stroka_peresch(s, h, kod_peresch))
    if razresh:
        TU.razreshenie(papka, nomer=razresh)
    m = P.mody()
    m.pop("variant")
    return m


def _parametry(stroki):
    return {(z["parametr"], z["kuda"]) for z in stroki}


# ---------- новый режим: отказы до замка ----------

def proverit_net_peresch(papka):
    m = gotov_kr8(papka, peresch=False)
    TU.otkaz_ili_oshibka(lambda: US.ustoj(NOMER_TEK, papka=papka, **m), "peresch.csv")
    assert m["dannye"].zagruzki == [] and not VO.put_zamka(papka).exists() and not US.put_prosmotrov(papka).exists()


def test_novyj_rezhim_net_peresch_otkaz_zagruzchik_ne_vyzvan(tmp_path):
    proverit_net_peresch(tmp_path)


def proverit_raznyj_kod(papka, sdvig):
    m = gotov_kr8(papka, sdvig=sdvig)
    TU.otkaz_ili_oshibka(lambda: US.ustoj(NOMER_TEK, papka=papka, **m), "сначала пересчёт-просмотр базы текущим кодом")
    assert m["dannye"].zagruzki == [] and not VO.put_zamka(papka).exists()


def test_novyj_rezhim_raznyj_kod_otkaz(tmp_path):
    proverit_raznyj_kod(tmp_path, 1e-3)                                           # столбец расходится на 1e-3 — отказ


def test_novyj_rezhim_granica_sverki_R_1e6(tmp_path):
    m = gotov_kr8(tmp_path, sdvig=9e-7)                                           # ≤ 1e-6 — код равен
    assert len(US.ustoj(NOMER_TEK, papka=tmp_path, **m)) == 2


def test_novyj_rezhim_peresch_drugogo_koda_bez_stroki_reestra_otkaz(tmp_path):
    m = gotov_kr8(tmp_path, peresch=False)
    VO._dopisat_csv(SV.put_peresch(tmp_path), VO.KOLONKI_PERESCH, _stroka_peresch("S5", VA.hash_opisaniya(OP_S5), "sha-net-v-reestre"))  # кода в реестре нет
    TU.otkaz_ili_oshibka(lambda: US.ustoj(NOMER_TEK, papka=tmp_path, **m), "сначала пересчёт-просмотр")
    assert m["dannye"].zagruzki == []


def test_novyj_rezhim_razreshenie_po_nomeru_vyzova(tmp_path):
    m = gotov_kr8(tmp_path, razresh=1)                                            # разрешение на строку 1, а запуск — для строки 3
    TU.otkaz_ili_oshibka(lambda: US.ustoj(NOMER_TEK, papka=tmp_path, **m), "propuska_ustoj.csv")
    assert m["dannye"].zagruzki == [] and not VO.put_zamka(tmp_path).exists()


def test_stroka_otkrytiya_i_stroka_starogo_koda_prezhnij_otkaz(tmp_path):
    m = gotov_kr8(tmp_path, razresh=0)
    TU.razreshenie(tmp_path, nomer=1)
    TU.razreshenie(tmp_path, nomer=2)
    TU.otkaz_ili_oshibka(lambda: US.ustoj(1, papka=tmp_path, **m), "sha_koda")   # как № 274: строка открытия, код не текущий
    TU.otkaz_ili_oshibka(lambda: US.ustoj(2, papka=tmp_path, **m), "не открывалась")
    assert m["dannye"].zagruzki == [] and not VO.put_zamka(tmp_path).exists()


# ---------- новый режим: только соседи выхода, замки, повтор ----------

def proverit_tolko_vyhod(papka, op, ozhid):
    m = gotov_kr8(papka, op=op)
    stroki = US.ustoj(NOMER_TEK, papka=papka, **m)
    assert _parametry(stroki) == ozhid and len(stroki) == len(ozhid)
    assert len(US.sosedi(op)) > len(ozhid)                                        # остальные соседи у базы есть, но не считаются
    assert all(str(z["nomer"]) == str(NOMER_TEK) and z["hash_bazy"] == VA.hash_opisaniya(op) for z in stroki)
    assert m["dannye"].zagruzki == [("proverka", op["tf"], False)]                # одно чтение на всех соседей


def test_novyj_rezhim_tolko_sosedi_vyhoda_s5_dva(tmp_path):
    proverit_tolko_vyhod(tmp_path, OP_S5, VYHOD_S5)


def test_novyj_rezhim_tolko_sosedi_vyhoda_s6_chetyre(tmp_path):
    proverit_tolko_vyhod(tmp_path, OP_S6, VYHOD_S6)


def test_mutaciya_novyj_rezhim_vse_sosedi_lovitsya(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    proverit_tolko_vyhod(tmp_path / "a", OP_S6, VYHOD_S6)                         # исправный код проходит
    monkeypatch.setattr(US, "VYHOD_SOSEDI", ("",))                                # мутант: каждый `parametr` «кончается» на пустую строку
    (tmp_path / "b").mkdir()
    with pytest.raises(AssertionError):
        proverit_tolko_vyhod(tmp_path / "b", OP_S6, VYHOD_S6)


def test_mutaciya_novyj_rezhim_sverka_R_ubrana_lovitsya(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    proverit_raznyj_kod(tmp_path / "a", 1e-3)                                     # исправный код отказывает
    monkeypatch.setattr(US, "_sverka_R", lambda a, b: True)
    (tmp_path / "b").mkdir()
    with pytest.raises(AssertionError):
        proverit_raznyj_kod(tmp_path / "b", 1e-3)


def test_mutaciya_novyj_rezhim_net_peresch_proverka_ubrana_lovitsya(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    proverit_net_peresch(tmp_path / "a")
    monkeypatch.setattr(US, "_baza_peresch", lambda r, papka, stroki: "x")
    (tmp_path / "b").mkdir()
    with pytest.raises(AssertionError):
        proverit_net_peresch(tmp_path / "b")


def test_novyj_rezhim_zamki_do_chteniya(tmp_path):
    m = gotov_kr8(tmp_path, op=OP_S6)
    zapis = C7.Zapis(tmp_path, m["dannye"])
    stroki = US.ustoj(NOMER_TEK, papka=tmp_path, kommit=zapis, **m)
    pervyj, vtoroj = zapis.sobytiya
    assert pervyj["tekst"].startswith(f"lock: ustoj {NOMER_TEK} S6") and pervyj["fajly"] == ["vorota_zamok.csv"]
    assert pervyj["zamok"] == 4 and pervyj["zagruzki"] == []                      # замки всех четырёх соседей записаны и закоммичены ДО чтения
    zamok = {z["hash"] for z in m["dannye"].zamok_pri_zagruzke[0]}                # замок, каким его видит загрузчик в момент чтения
    assert {z["hash"] for z in stroki} <= zamok and len(m["dannye"].zagruzki) == 1
    assert vtoroj["fajly"] == ["ustoj_prosmotry.csv"] and vtoroj["zagruzki"] == [("proverka", "M10", False)]


def test_novyj_rezhim_kommit_zamka_ne_udalsya_dannye_ne_chitany(tmp_path):
    m = gotov_kr8(tmp_path)
    with pytest.raises(SystemExit) as e:
        US.ustoj(NOMER_TEK, papka=tmp_path, kommit=C7.Zapis(tmp_path, m["dannye"], uspeh=(False,)), **m)
    assert e.value.code == 2 and "не закоммичены" in str(e.value) and m["dannye"].zagruzki == []


def test_novyj_rezhim_povtor_otkaz_zagruzchik_ne_vyzvan(tmp_path):
    m = gotov_kr8(tmp_path)
    US.ustoj(NOMER_TEK, papka=tmp_path, **m)
    TU.otkaz_ili_oshibka(lambda: US.ustoj(NOMER_TEK, papka=tmp_path, **m), "уже записаны")
    assert len(m["dannye"].zagruzki) == 1 and len(RE.chitat_csv(US.put_prosmotrov(tmp_path))) == 2


def test_novyj_rezhim_zamok_soseda_uzhe_est_otkaz(tmp_path):
    m = gotov_kr8(tmp_path)
    s0 = next(s["hash"] for s in US.sosedi(OP_S5) if s["parametr"] == "vremya_vyhoda")        # замок одного из считаемых соседей
    VO._dopisat_csv(VO.put_zamka(tmp_path), VO.KOLONKI_ZAMKA, {"v": 1, "vremya": "x", "nomer": 3, "strategiya": "S5", "hash": s0})
    TU.otkaz_ili_oshibka(lambda: US.ustoj(NOMER_TEK, papka=tmp_path, **m), "замок соседа")
    assert m["dannye"].zagruzki == []


def test_novyj_rezhim_vorota_reestr_peresch_ne_pisany(tmp_path):
    m = gotov_kr8(tmp_path)
    do = {n: (tmp_path / n).read_bytes() for n in ("reestr.csv", "reestr_pechat.csv", "vorota.csv", "peresch.csv")}
    US.ustoj(NOMER_TEK, papka=tmp_path, **m)
    assert {n: (tmp_path / n).read_bytes() for n in do} == do


def test_prezhnij_rezhim_otkrytie_tekushchim_kodom_vse_sosedi(tmp_path):
    m = gotov_kr8(tmp_path, kod_otkr=KOD_TEKUSHCHIJ, razresh=1, peresch=False)     # пара открыта ТЕКУЩИМ кодом: прежний режим, строка 1
    stroki = US.ustoj(1, papka=tmp_path, **m)
    assert len(stroki) == len(US.sosedi(OP_S5)) > 2 and {str(z["nomer"]) for z in stroki} == {"1"}


# ---------- шаги полей круга 11 ----------

OP_POLYA = {"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "storony": "long", "okno_vhoda": ["11:00", "17:00"], "perenos": False,
            "vremya_vyhoda": "17:50"}


def _sosedi_polej(**polya):
    return _parametry(US.sosedi(VA.normalizovat({**OP_POLYA, **polya})))


def test_shagi_novyh_polej():
    ss = _sosedi_polej(propusk_indeks={"porog_pct": -1.5, "rost_pct": 1.0}, propusk_pered_pereryvom=3, predel_ubytka_dnya_pct=2.0)
    assert {("propusk_indeks.porog_pct", "-1,5→-2"), ("propusk_indeks.porog_pct", "-1,5→-1"), ("propusk_indeks.rost_pct", "1→0,75"),
            ("propusk_indeks.rost_pct", "1→1,25"), ("predel_ubytka_dnya_pct", "2→1,75"), ("predel_ubytka_dnya_pct", "2→2,25"),
            ("propusk_pered_pereryvom", "3→2"), ("propusk_pered_pereryvom", "3→4")} <= ss
    s = next(x for x in US.sosedi(VA.normalizovat({**OP_POLYA, "propusk_indeks": {"porog_pct": -1.5, "rost_pct": 1.0}})) if x["kuda"] == "1→1,25")
    assert s["opisanie"]["propusk_indeks"] == {"porog_pct": -1.5, "rost_pct": 1.25}   # соседний ключ не сдвигается


def test_shagi_g_v_predelah_2_4():
    assert {k for k in _sosedi_polej(propusk_pered_pereryvom=2) if k[0] == "propusk_pered_pereryvom"} == {("propusk_pered_pereryvom", "2→3")}
    assert {k for k in _sosedi_polej(propusk_pered_pereryvom=4) if k[0] == "propusk_pered_pereryvom"} == {("propusk_pered_pereryvom", "4→3")}


def test_shagi_porog_ne_vyshe_rosta_i_predel_v_granicah():
    ss = _sosedi_polej(propusk_indeks={"porog_pct": 0.9, "rost_pct": 1.0})        # porog + 0,5 ≥ rost и rost − 0,25 ≤ porog — недопустимы
    assert ("propusk_indeks.porog_pct", "0,9→1,4") not in ss and ("propusk_indeks.rost_pct", "1→0,75") not in ss
    assert {("propusk_indeks.porog_pct", "0,9→0,4"), ("propusk_indeks.rost_pct", "1→1,25")} <= ss
    ss = _sosedi_polej(predel_ubytka_dnya_pct=0.25)
    assert ("predel_ubytka_dnya_pct", "0,25→0") not in ss and ("predel_ubytka_dnya_pct", "0,25→0,5") in ss      # предел > 0
    assert ("predel_ubytka_dnya_pct", "19,9→20,15") not in _sosedi_polej(predel_ubytka_dnya_pct=19.9)           # предел ≤ 20
    ss = _sosedi_polej(propusk_indeks={"porog_pct": -19.8})
    assert ("propusk_indeks.porog_pct", "-19,8→-20,3") not in ss and ("propusk_indeks.porog_pct", "-19,8→-19,3") in ss   # диапазон [−20, 20]


def test_shagi_odin_klyuch_ne_dayut_sosedej_drugogo_i_vtoroe_pravilo():
    ss = _sosedi_polej(propusk_indeks={"porog_pct": -1.0})
    assert not [k for k in ss if k[0] == "propusk_indeks.rost_pct"] and len([k for k in ss if k[0] == "propusk_indeks.porog_pct"]) == 2
    vt = {"opisanie": {"storony": "long", "propusk_indeks": {"rost_pct": 2.0}, "propusk_pered_pereryvom": 3}, "ves_pervogo": 0.5}
    ss = _sosedi_polej(vtoroe=vt, propusk_pered_pereryvom=2)
    assert {("vtoroe.propusk_indeks.rost_pct", "2→1,75"), ("vtoroe.propusk_indeks.rost_pct", "2→2,25"), ("vtoroe.propusk_pered_pereryvom", "3→2"),
            ("vtoroe.propusk_pered_pereryvom", "3→4"), ("propusk_pered_pereryvom", "2→3")} <= ss
    assert not [k for k in ss if k[0].startswith("vtoroe.predel")]                # предела дня во втором правиле нет


def test_shagi_bez_novyh_poley_sosedej_novyh_net():
    assert not [k for k in _sosedi_polej() if "propusk" in k[0] or "predel_ubytka" in k[0]]
    assert {"predel_ubytka_dnya_pct", "propusk_indeks.porog_pct", "propusk_indeks.rost_pct", "propusk_pered_pereryvom"} <= set(US.SHAGI)


# ---------- блок кр.8 пакета ----------

HASH_B = "H-kr8"


def _ust(s="S5", hash_bazy=HASH_B, kuda="13:00→12:00", v=0.5, nomer="3"):
    return {"strategiya": s, "hash_bazy": hash_bazy, "nomer": nomer, "parametr": "vremya_vyhoda", "kuda": kuda, "hash": kuda + hash_bazy,
            "R_sharpe_ew": "1.0", "V_sharpe_ew": str(v), "V_mera": "0.1"}


def _blok(ust, peresch=True, para=True, s="S5"):
    lo = {"hash": HASH_B, "nomer": "2"} if para else None
    vo = {"nomer_otkrytiya": "1", "nomer": "1", "sha_koda": "sha-open", "hash": HASH_B} if para else None
    pe = [dict(_stroka_peresch("S5", HASH_B, "sha-old"), V_dohodnost_pct=10.0, V_prosadka_pct=-5.0, V_dolya_pribylnyh_dnej_pct=50.0,
               V_ekspoziciya_pct=30.0, V_sdelok_vhodov_v_god=20.0)] if peresch else []
    return LC._blok_kr8(s, (lo, vo), ust, pe)


def test_blok_kr8_po_hash_bazy_i_baza_peresch():
    ust = [_ust(kuda="13:00→12:00", v=0.5), _ust(kuda="13:00→14:00", v=-0.1), _ust(hash_bazy="H-otbor", kuda="13:00→11:00", v=9.0),
           _ust(s="S6", kuda="10:10→10:00", v=7.0)]                               # чужая пара той же стратегии и чужая стратегия
    t = _blok(ust)
    tx = "\n".join(t)
    assert "Соседей 2;" in tx and "13:00 → 12:00" in tx and "13:00 → 14:00" in tx and "13:00 → 11:00" not in tx and "10:10 → 10:00" not in tx
    assert "код sha-old" in tx and "Шарп V 0,80" in tx and "с Шарпом V > 0 — 50,0 %" in tx and "с тем же знаком, что у базы — 50,0 %" in tx
    plokhie = []
    v_bloke = False
    for ln in t:                                                                  # строки таблиц ≤ 60 знаков
        v_bloke = not v_bloke if ln.startswith("```") else v_bloke
        if v_bloke and not ln.startswith("```") and len(ln) > 60:
            plokhie.append(ln)
    assert not plokhie


def test_blok_kr8_net_baz_net_zapuska_net_pary():
    assert "Базы" in "\n".join(_blok([_ust()], peresch=False)) and "Соседей" not in "\n".join(_blok([_ust()], peresch=False))
    assert "Не запускалось" in "\n".join(_blok([_ust(hash_bazy="H-otbor")]))
    assert "Открытия круга 8 нет" in "\n".join(_blok([], para=False))


def test_sobrat_blok_kr8_v_pakete_po_hash_bazy_pary(tmp_path):
    dv = T.postroit(tmp_path)                                                     # открытия № 1 (S5) и № 2 (S6) — пара круга 8
    r5 = next(r for r in RE.chitat(tmp_path) if r["strategiya"] == "S5")
    vo5 = next(v for v in RE.chitat_csv(VO.put_vorot(tmp_path)) if v["strategiya"] == "S5")
    VO._dopisat_csv(SV.put_peresch(tmp_path), VO.KOLONKI_PERESCH, {**vo5, "hash": f"{r5['hash']}@sha", "nomer_otkrytiya_bazy": 1, "V_sharpe_ew": 1.03})
    for kuda, h, bazy in (("13:00→12:00", "x1", r5["hash"]), ("13:00→14:00", "x2", r5["hash"]), ("13:00→11:00", "x3", "chuzhaya-para")):
        US._dopisat(tmp_path, {"v": 1, "vremya": "x", "nomer": 99, "strategiya": "S5", "hash": h, "hash_bazy": bazy, "parametr": "vremya_vyhoda", "kuda": kuda,
                               "V_sharpe_ew": 0.4, "V_mera": 0.1, "R_sharpe_ew": 1.0})
    md = T.sobrat(tmp_path, dv)[0]["luchshij.md"]
    kr8 = " ".join(md.split("## Круг 8: соседи по выходу")[1].split())
    assert "### S5: пара круга 8, соседи по выходу" in kr8 and "13:00 → 12:00" in kr8 and "13:00 → 14:00" in kr8 and "13:00 → 11:00" not in kr8
    assert "Соседей 2;" in kr8 and "Шарп V 1,03" in kr8 and "код sha" in kr8
    assert "### S6: пара круга 8, соседи по выходу" in kr8 and "Базы (пересчёта-просмотра пары в `cel/peresch.csv`) нет" in kr8   # у S6 пересчёта нет


# ---------- «без лучших 5 %» ----------

def proverit_k5(n, ozhid):
    d, s = S10.dni_sdelki(n)
    kr, okno = S10.stavka_dnej("2021-11-01", "2023-01-31"), S10.OKNO_2022["R"]
    v = TB.vklad_sdelok(s, d, kr, okno, S10.BUM)
    d5, k = ST.bez_luchshih_sdelok(d, s, okno, dolya=0.05)
    assert v["k5"] == k == ozhid                                                  # одно определение: round, не ceil
    assert v["sharpe_bez_5"] == pytest.approx(PK.pokazateli(d5, kr, okno, S10.BUM)["sharpe_ew"], rel=1e-12)
    assert v["sharpe_bez_5"] != pytest.approx(PK.pokazateli(d, kr, okno, S10.BUM)["sharpe_ew"])   # лучшие сделки действительно сняты
    return v


def test_k5_po_odnomu_opredeleniyu():
    proverit_k5(140, 7)
    v = proverit_k5(50, 2)                                                        # round(2,5) = 2; ceil дал бы 3
    assert v["k1"] == 1


def test_k5_mutaciya_ceil_lovitsya(monkeypatch):
    proverit_k5(50, 2)
    real = ST.bez_luchshih_sdelok

    def s_ceil(dni, sdelki, okno, dolya=ST.DOLYA_SDELOK):                           # мутант: k = ceil(dolya·N)
        n = len(ST.sdelki_v_okne(sdelki, okno))
        k = max(1, ceil(dolya * n))
        return real(dni, sdelki, okno, dolya=k / n)[0], k
    monkeypatch.setattr(ST, "bez_luchshih_sdelok", s_ceil)
    with pytest.raises(AssertionError):
        proverit_k5(50, 2)


def test_tekst_vklada_pechataet_sharpe_bez_5():
    v = {"sdelok": 50, "k1": 1, "k5": 2, "dolya_1": 0.1, "dolya_5": 0.2, "sharpe_bez_luchshej": 1.0, "sharpe_bez_1": 0.9, "sharpe_bez_5": 0.75,
         "summa_rezultatov": 1.0, "summa_net": 1.0}
    t = " ".join(LC._tekst_vklada(v, {"sharpe_osnovnoj": 1.0, "sharpe_diss": 1.0, "sharpe_bez_stavki": 1.0}))
    assert "без лучших 1 % 0,90; без лучших 5 % 0,75" in t


# ---------- фразы трёх полей ----------

def _tekst(**polya):
    return " ".join(" ".join(TX.pravila_slovami(VA.normalizovat({**OP_POLYA, **polya}))).split())


def test_frazy_propusk_indeks_porog_rost_i_oba():
    t = _tekst(propusk_indeks={"porog_pct": -1.5})
    assert "строго больше −1,5 %" in t and "строго меньше" not in t and "IMOEX" in t
    t = _tekst(propusk_indeks={"rost_pct": 1.0})
    assert "строго меньше 1 %" in t and "строго больше" not in t
    t = _tekst(propusk_indeks={"porog_pct": -1.5, "rost_pct": 1.0})
    assert "строго больше −1,5 % и строго меньше 1 %" in t and "равенство границе или нет данных об индексе" in t


def test_frazy_propusk_pered_pereryvom_g_2_3_4_raznye():
    t = {g: _tekst(propusk_pered_pereryvom=g) for g in (2, 3, 4)}
    for g in (2, 3, 4):
        assert f"не раньше чем через {g} календарных дня" in t[g] and TX.PERERYV[g] in t[g] and "последний день окна" in t[g]
        assert all(TX.PERERYV[x] not in t[g] for x in (2, 3, 4) if x != g)


def test_frazy_predel_dnya_tolko_v_osnovnom_pravile():
    t = _tekst(predel_ubytka_dnya_pct=1.5)
    assert "Предел убытка на день" in t and "−1,5 %" in t and "в % капитала при размере 1" in t and "новых входов до конца дня нет" in t
    vt = {"opisanie": {"storony": "long", "propusk_indeks": {"porog_pct": -2.0}, "propusk_pered_pereryvom": 4}, "ves_pervogo": 0.5}
    t = _tekst(vtoroe=vt)
    assert "Второе правило" in t and "строго больше −2 %" in t and "через 4 календарных дня" in t     # поля второго правила — фраза во втором правиле
    with pytest.raises(TX.OtkazTeksta):                                           # предела дня во втором правиле быть не может
        TX.proverit_polya({**VA.normalizovat(OP_POLYA), "vtoroe": {"opisanie": {"predel_ubytka_dnya_pct": 1.0}, "ves_pervogo": 0.5}})


def test_frazy_kazhdoe_pole_kruga_11_daet_frazu_i_pole_bez_frazy_otkaz():
    obrazec = {"propusk_indeks": {"porog_pct": -1.5}, "propusk_pered_pereryvom": 3, "predel_ubytka_dnya_pct": 2.0}
    assert set(obrazec) == set(VA.POLYA_C11) == set(TX.POLYA_C11)
    bez = _tekst()
    for pole, x in obrazec.items():
        assert _tekst(**{pole: x}) != bez                                         # поле меняет текст: фраза есть
    with pytest.raises(TX.OtkazTeksta):
        TX.proverit_polya({**VA.normalizovat(OP_POLYA), "novoe_pole_bez_frazy": 1})
