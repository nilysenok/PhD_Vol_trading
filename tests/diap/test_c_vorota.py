"""Ц3, Т3.2–Т3.5: ворота — отказы по порядку до замка, замок до чтения данных, один раз на пару, строка `vorota.csv` и папка открытия (на подменах)."""
import csv
import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c as C  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_vorota as VO  # noqa: E402
import test_c_progon as P  # noqa: E402

KOLONKI_PROPUSKA = ["v", "data", "nomer", "strategiya", "hash", "sha_koda", "proveril"]


def propusk(papka, nomer=1, **izm):
    """Строка `propuska.csv` (её пишет дирижёр после независимой проверки); `izm` меняет поля."""
    r = RE.chitat(papka)[nomer - 1]
    p = {"v": 1, "data": "2026-12-07", "nomer": nomer, "strategiya": r["strategiya"], "hash": r["hash"], "sha_koda": r["sha_koda"],
         "proveril": "proveryayushchiy", **izm}
    put = VO.put_propuskov(papka)
    novyj = not put.exists()
    with open(put, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, KOLONKI_PROPUSKA, lineterminator="\n")
        if novyj:
            w.writeheader()
        w.writerow(p)


def gotov(tmp_path, propusk_est=True):
    P.zapolnit(tmp_path)
    if propusk_est:
        propusk(tmp_path)
    return P.mody()


def otkaz(tmp_path, m, nomer=1, tekst="отказ:"):
    with pytest.raises(SystemExit) as e:
        VO.otkryt(nomer, papka=tmp_path, **m)
    assert e.value.code == 2 and str(e.value).startswith("отказ:") and tekst in str(e.value)
    return str(e.value)


def zamok_ne_pisan_i_dannye_ne_chitany(tmp_path, m):
    assert not VO.put_zamka(tmp_path).exists() and not VO.put_vorot(tmp_path).exists()
    assert m["dannye"].zagruzki == [] and m["dvizhok"].vyzovy == []


# ---------- Т3.2: отказы до замка ----------

def test_bez_propuska_otkaz_zamka_net_dannye_ne_chitany(tmp_path):
    m = gotov(tmp_path, propusk_est=False)
    otkaz(tmp_path, m, tekst="propuska.csv")
    zamok_ne_pisan_i_dannye_ne_chitany(tmp_path, m)


@pytest.mark.parametrize("izm", [{"proveril": ""}, {"proveril": "  "}, {"data": ""}, {"nomer": 2}, {"strategiya": "S6"}, {"hash": "0" * 16}])
def test_propusk_nepolnyj_ili_chuzhoj_otkaz(tmp_path, izm):
    P.zapolnit(tmp_path)
    propusk(tmp_path, **izm)
    m = P.mody()
    otkaz(tmp_path, m, tekst="пропуска")
    zamok_ne_pisan_i_dannye_ne_chitany(tmp_path, m)


def test_net_stroki_reestra(tmp_path):
    m = gotov(tmp_path)
    otkaz(tmp_path, m, nomer=99, tekst="нет строки 99")
    zamok_ne_pisan_i_dannye_ne_chitany(tmp_path, m)


def test_chuzhoj_katalog_cel_pri_nastoyashchih_putyah_otkaz(tmp_path):
    """Ц5а, путь обхода 6: `otkryt` с чужим каталогом cel и настоящими модулями и путями данных — отказ до замка и до чтения."""
    with pytest.raises(SystemExit) as e:
        VO.otkryt(1, papka=tmp_path)
    assert e.value.code == 2 and "чужой каталог cel" in str(e.value)
    assert not VO.put_zamka(tmp_path).exists() and not VO.put_vorot(tmp_path).exists()


# ---------- Т3.4: хэш и sha_koda ----------

def test_hash_opisaniya_ne_ravnen_zapisannomu(tmp_path):
    P.zapolnit(tmp_path)
    r = dict(RE.chitat(tmp_path)[0])
    r["hash"] = "f" * 16                                            # в реестре описание S5/top_n=1, хэш чужой
    RE.dopisat(r, tmp_path)
    propusk(tmp_path, nomer=4)
    m = P.mody()
    otkaz(tmp_path, m, nomer=4, tekst="хэш описания")
    zamok_ne_pisan_i_dannye_ne_chitany(tmp_path, m)


def test_hash_propuska_ne_ravnen_reestru(tmp_path):
    P.zapolnit(tmp_path)
    propusk(tmp_path, hash="1" * 16)
    m = P.mody()
    otkaz(tmp_path, m, tekst="пропуска")
    zamok_ne_pisan_i_dannye_ne_chitany(tmp_path, m)


@pytest.mark.parametrize("sha_propuska, sha_seychas", [("sha-0", "sha-1"), ("sha-1", "sha-2"), ("sha-2", "sha-2")])
def test_sha_koda_ne_shoditsya_otkaz(tmp_path, sha_propuska, sha_seychas):
    """Пропуск ≠ текущему; реестр ≠ текущему (код сменился после прогона); пропуск = текущему, но реестр ≠ ему."""
    P.zapolnit(tmp_path)                                            # в реестре sha-1
    propusk(tmp_path, sha_koda=sha_propuska)
    m = P.mody(sha_seychas)
    otkaz(tmp_path, m, tekst="sha_koda")
    zamok_ne_pisan_i_dannye_ne_chitany(tmp_path, m)


# ---------- Т3.3: один раз, замок до данных ----------

def test_otkrytie_uspeh_zamok_do_chteniya_i_povtor_otkaz(tmp_path):
    m = gotov(tmp_path)
    z = VO.otkryt(1, papka=tmp_path, **m)
    assert z["nomer_otkrytiya"] == "1" and z["nomer"] == "1" and z["strategiya"] == "S5"
    assert m["dannye"].zagruzki == [("proverka", "H1", False)] and m["dvizhok"].vyzovy == [("proverka", "S5", True)]
    lock = m["dannye"].zamok_pri_zagruzke
    assert len(lock) == 1 and [(x["nomer"], x["strategiya"], x["hash"]) for x in lock[0]] == [("1", "S5", z["hash"])]  # замок — до чтения данных
    assert [x["nomer_otkrytiya"] for x in RE.chitat_csv(VO.put_vorot(tmp_path))] == ["1"]
    m2 = P.mody()
    assert "повторное открытие запрещено" in otkaz(tmp_path, m2)
    assert m2["dannye"].zagruzki == [] and len(RE.chitat_csv(VO.put_vorot(tmp_path))) == 1


def test_povtornoe_otkrytie_otkaz_po_vorota_csv_bez_zamka(tmp_path):
    m = gotov(tmp_path)
    VO.otkryt(1, papka=tmp_path, **m)
    VO.put_zamka(tmp_path).unlink()                                 # даже без замка вторая попытка отказана результатом
    m2 = P.mody()
    assert "уже открывалась" in otkaz(tmp_path, m2)
    assert m2["dannye"].zagruzki == []


def test_padenie_posle_zamka_vtoroj_zapusk_otkazan(tmp_path):
    m = gotov(tmp_path)
    m["dvizhok"].padat = True
    with pytest.raises(RuntimeError, match="счёт упал"):
        VO.otkryt(1, papka=tmp_path, **m)
    assert len(RE.chitat_csv(VO.put_zamka(tmp_path))) == 1 and not VO.put_vorot(tmp_path).exists()
    m2 = P.mody()
    assert "замок есть" in otkaz(tmp_path, m2)
    assert m2["dannye"].zagruzki == []
    assert any("замок без результата" in p for p in VO.sverit_vorota(tmp_path))


def test_vorota_podmeny_ne_otkroyut_bez_zamka(tmp_path):
    m = P.mody()
    with pytest.raises(PermissionError):                            # подмена повторяет контракт стыка 1
        m["dannye"].zagruzit("proverka", "H1")
    with pytest.raises(PermissionError):
        with m["dannye"].vorota("S5", "x" * 16, put_zamka=VO.put_zamka(tmp_path), put_vorot=VO.put_vorot(tmp_path)):
            pass


# ---------- Т3.5: результат открытия ----------

def test_stroka_vorota_csv_okna_sverka_ryad_dissertacii(tmp_path):
    m = gotov(tmp_path)
    z = VO.otkryt(1, papka=tmp_path, **m)
    (stroka,) = RE.chitat_csv(VO.put_vorot(tmp_path))
    assert list(stroka) == VO.KOLONKI and stroka == z
    for w in ("V", "V25", "V26"):
        assert int(stroka[f"{w}_n_dnej"]) == P.dnej_v_okne(w)       # известный ответ: будни окна
    assert stroka["sverka_R"] == "1" and stroka["sha_koda"] == "sha-1" and stroka["v"] == "1"
    assert stroka["klyuch_vhodov"] == RE.klyuch_vhodov("kl-proverka-H1", "sha-1")
    rez = P.Dvizhok().poschitat({"rezhim": "proverka", "dni": P.DNI, "klyuch": "k"}, {"strategiya": "S5", "top_n": 1})
    ryad = P.Pokaz.pokazateli(rez["dni"], P.Dannye().stavka("proverka", "dissertacii"), P.OKNA["V"], ["A", "B"])["sharpe_ew"]
    assert float(stroka["V_sharpe_ew_ryad_dissertacii"]) == pytest.approx(ryad, abs=1e-6)
    assert float(stroka["V_sharpe_ew_ryad_dissertacii"]) != pytest.approx(float(stroka["V_sharpe_ew"]), abs=1e-3)   # ряд другой — число другое
    otst = [float(stroka[f"V_otst_{k}"]) for k in VO.OTST]
    assert float(stroka["V_mera"]) == pytest.approx(max(otst), abs=1e-6) and 0 <= float(stroka["V25_mera"]) <= 1
    assert math.isfinite(float(stroka["V_kurtosis"])) and stroka["V_skos"] == "0.000000"


def test_sverka_R_nol_esli_schyot_inoj(tmp_path):
    m = gotov(tmp_path)
    m["dvizhok"].sdvig_R = 0.002                                     # на барах до 2022 счёт открытия другой, чем на разработке
    z = VO.otkryt(1, papka=tmp_path, **m)
    assert z["sverka_R"] == "0"
    assert any("sverka_R" in p for p in VO.sverit_vorota(tmp_path))


def test_papka_otkrytiya_chetyre_fajla_dni_ot_2022(tmp_path):
    m = gotov(tmp_path)
    VO.otkryt(1, papka=tmp_path, **m)
    d = tmp_path / "vorota" / "1"
    assert sorted(x.name for x in d.iterdir()) == ["dni.parquet", "opisanie.json", "pozicii.parquet", "sdelki.csv"]
    dni = pd.read_parquet(d / "dni.parquet")
    assert dni["den"].min() >= pd.Timestamp("2022-01-01") and dni["den"].max() <= pd.Timestamp("2026-02-03")
    assert len(dni) == 2 * int((P.DNI >= pd.Timestamp("2022-01-01")).sum())
    poz = pd.read_parquet(d / "pozicii.parquet")
    assert poz["vremya"].min() >= pd.Timestamp("2022-01-01") and len(poz) == len(dni)
    sd = pd.read_csv(d / "sdelki.csv", parse_dates=["vhod"])
    assert len(sd) > 0 and sd["vhod"].min() >= pd.Timestamp("2022-01-01")
    assert json.loads((d / "opisanie.json").read_text(encoding="utf-8")) == {"strategiya": "S5", "tf": "H1", "top_n": 1, "v": 1}


def test_vtoroe_otkrytie_drugoj_pary_nomer_2_i_tf(tmp_path):
    m = gotov(tmp_path)
    VO.otkryt(1, papka=tmp_path, **m)
    propusk(tmp_path, nomer=3)
    z = VO.otkryt(3, papka=tmp_path, **m)
    assert z["nomer_otkrytiya"] == "2" and z["strategiya"] == "S6" and (tmp_path / "vorota" / "2" / "dni.parquet").exists()
    assert m["dannye"].zagruzki[-1] == ("proverka", "M10", False)   # таймфрейм — из описания, кэш выключен
    assert VO.sverit_vorota(tmp_path) == []


# ---------- согласованность ворот (--check) ----------

def test_sverit_vorota_cela_i_krasnaya(tmp_path):
    m = gotov(tmp_path)
    VO.otkryt(1, papka=tmp_path, **m)
    assert VO.sverit_vorota(tmp_path) == []
    kod, vyv = C.check(tmp_path, papka_kart=tmp_path / "net", **P.mody())
    assert kod == 0 and "ворота: согласованы" in vyv[-1]
    VO.put_propuskov(tmp_path).unlink()
    assert any("нет пропуска" in p for p in VO.sverit_vorota(tmp_path))
    propusk(tmp_path, proveril="")                                   # пропуск без проверившего — тоже не пропуск
    assert any("нет пропуска" in p for p in VO.sverit_vorota(tmp_path))
    kod, vyv = C.check(tmp_path, papka_kart=tmp_path / "net", **P.mody())
    assert kod == 1 and "НЕ СОГЛАСОВАНЫ" in vyv[-1]


def test_sverit_vorota_net_zamka_i_net_papki(tmp_path):
    m = gotov(tmp_path)
    VO.otkryt(1, papka=tmp_path, **m)
    VO.put_zamka(tmp_path).write_text(",".join(VO.KOLONKI_ZAMKA) + "\n", encoding="utf-8")
    assert any("в замке нет строки" in p for p in VO.sverit_vorota(tmp_path))
    (tmp_path / "vorota" / "1" / "dni.parquet").unlink()
    assert any("нет папки" in p for p in VO.sverit_vorota(tmp_path))


def test_komanda_vorota_kod_vozvrata(tmp_path, capsys):
    m = gotov(tmp_path, propusk_est=False)
    assert C.main(["--vorota", "1"], papka=tmp_path, **m) == 2
    assert "отказ:" in capsys.readouterr().err and not VO.put_zamka(tmp_path).exists()
    propusk(tmp_path)
    assert C.main(["--vorota", "1"], papka=tmp_path, **m) == 0
    assert "проверка открыта: открытие 1" in capsys.readouterr().out
