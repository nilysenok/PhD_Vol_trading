"""Ц15б: пакет лучшего варианта по оценке круга 11 — соседи словами без обрезки, таблицы пакета ≤ 60 знаков, одно определение DSR с отчётом.
Синтетика с известным ответом; настоящих файлов и сети тест не касается. Каталог кода — `C_DIAP_SKRIPTY` (мутации подкладываются в копию каталога).
Мутации внутри тестов (monkeypatch): обрезка названия соседа до 28 знаков; проверка ширины строки выключена; разброс DSR проверки по открытиям и
соседям (прежнее определение пакета)."""
import math
import os
import statistics
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_dannye as DA  # noqa: E402
import c_otchet as OT  # noqa: E402
import c_pokazateli as PK  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_variant as VA  # noqa: E402
import luchshij_c as LC  # noqa: E402
import luchshij_c_tekst as TX  # noqa: E402
import luchshij_c_ustoj as US  # noqa: E402
import test_c_luchshij as T  # noqa: E402

OP_S5 = {"strategiya": "S5", "tf": "H1", "rezhim": "proboj", "storony": "obe", "urovni": ["R2", "S1"], "filtr_obem": 1.0, "top_n": 3,
         "filtr_trend": "po_trendu", "trend_sma": 100, "filtr_rynok": "vyshe", "rynok_sma": 100, "filtr_shirina": 2, "perenos": True, "derzhat_dnej": 2,
         "vremya_vyhoda": "10:00", "vhod_s": "11:00", "stop_atr": 1.0, "cel_atr": 2.0, "maks_barov": 4, "stop_pct": 2.0, "predel_nochi": 2,
         "okno_vhoda": ["11:00", "17:00"], "propusk_indeks": {"porog_pct": -1.5, "rost_pct": 1.0}, "propusk_pered_pereryvom": 3,
         "predel_ubytka_dnya_pct": 2.0}
OP_S6 = {"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "storony": "long", "otkl_atr": 0.4, "filtr_obem": 2.0, "top_n": 3, "razmer": 0.5,
         "okno_vhoda": ["11:00", "17:00"], "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:10", "vyhod_okno": ["10:10", "10:40"],
         "vtoroe": {"opisanie": {"storony": "long", "otkl_atr": 1.0, "perenos": False, "vremya_vyhoda": "18:00", "okno_vhoda": ["10:30", "17:00"],
                                 "filtr_obem": 1.5, "top_n": 2, "propusk_indeks": {"rost_pct": 1.0}, "propusk_pered_pereryvom": 3, "stop_atr": 1.0,
                                 "vyhod_uroven": True}, "ves_pervogo": 0.5}}


def _ust(parametr, kuda, v=0.5, nomer="1", s="S5", hash_bazy="H", h=None):
    return {"strategiya": s, "hash_bazy": hash_bazy, "nomer": nomer, "parametr": parametr, "kuda": kuda, "hash": h or parametr + kuda,
            "R_sharpe_ew": "1.0", "V_sharpe_ew": str(v), "V_mera": "0.1"}


# ---------- п. 2: соседи словами, без обрезки ----------

def test_sosed_slovami_polnoe_otkuda_kuda_i_vtoroe_pravilo():
    assert TX.opisat_soseda("propusk_indeks.rost_pct", "1,5→1,25") == "Порог роста индекса, %: 1,5 → 1,25"
    assert TX.opisat_soseda("vtoroe.vremya_vyhoda", "18:00→17:50") == "Время выхода (второе правило): 18:00 → 17:50"
    assert TX.opisat_soseda("okno_vhoda[0]", "11:00→10:50") == "Окно сигнала, начало: 11:00 → 10:50"
    assert TX.opisat_soseda("vyhod_okno", "10:10–10:40→10:20–10:50") == "Окно выхода: 10:10–10:40 → 10:20–10:50"


def test_tablica_sosedej_dlinnoe_nazvanie_bez_obrezki_i_stroki_do_60():
    st = TX.tablica_sosedej([_ust("vtoroe.otkl_atr", "1→1,1"), _ust("propusk_indeks.porog_pct", "-1,5→-2")], None)
    tx = "\n".join(st)
    assert "Порог отклонения от VWAP, ATR (второе правило): 1 → 1,1" in tx and "Порог падения индекса, %: -1,5 → -2" in tx
    assert max(len(x) for x in st) <= 60 and "vtoroe" not in tx and "propusk" not in tx


def test_neizvestnyj_parametr_otkaz_a_ne_obrezka():
    for p, k in (("novyj_parametr", "1→2"), ("vtoroe.novyj_parametr", "1→2"), ("top_n", "3")):   # последняя — подпись без «→»
        with pytest.raises(TX.OtkazTeksta):
            TX.opisat_soseda(p, k)
    with pytest.raises(TX.OtkazTeksta):
        TX.tablica_sosedej([_ust("novyj_parametr", "1→2")], None)


def test_kazhdyj_sosed_bazy_imeet_nazvanie_i_vlezaet_v_60():
    nuzhnye = {"vyhod_okno", "vremya_vyhoda", "vhod_s", "okno_vhoda[0]", "okno_vhoda[1]", "trend_sma", "rynok_sma", "urovni", "ves_pervogo",
               "propusk_indeks.porog_pct", "propusk_indeks.rost_pct", "propusk_pered_pereryvom"} | set(US.CHISLOVYE)
    assert nuzhnye <= set(TX.NAZVANIYA)
    videno = set()
    for op in (OP_S5, OP_S6):
        ss = US.sosedi(VA.normalizovat(op))
        assert len(ss) > 30
        videno |= {s["parametr"] for s in ss}
        st = TX.tablica_sosedej([_ust(s["parametr"], s["kuda"]) for s in ss], None)
        assert len(st) == 2 + 2 * len(ss) and max(len(x) for x in st) <= 60
    assert "vyhod_okno" in videno and "vtoroe.vremya_vyhoda" in videno and "vtoroe.ves_pervogo" in videno and "urovni" in videno


def test_mutaciya_obrezka_nazvaniya_lovitsya(monkeypatch):
    chestnaya = TX.opisat_soseda
    monkeypatch.setattr(TX, "opisat_soseda", lambda p, k: chestnaya(p, k)[:28])
    with pytest.raises(AssertionError):
        test_tablica_sosedej_dlinnoe_nazvanie_bez_obrezki_i_stroki_do_60()


def proverit_otkaz_dlinnoj_stroki():
    try:
        TX.tablica_sosedej([_ust("vtoroe.otkl_atr", "x" * 40 + "→y")], None)
    except ValueError as e:
        assert "длиннее 60" in str(e)
        return
    raise AssertionError("строка длиннее 60 знаков принята")


def test_dlinnaya_stroka_sosedej_otkaz():
    proverit_otkaz_dlinnoj_stroki()


def test_mutaciya_shirina_ne_proveryaetsya_lovitsya(monkeypatch):
    monkeypatch.setattr(TX, "stroka", lambda t: t)                                # мутант: ширина не проверяется
    with pytest.raises(AssertionError, match="принята"):
        proverit_otkaz_dlinnoj_stroki()


# ---------- п. 1: таблицы пакета ≤ 60 знаков, проза ≤ 100 ----------

def _md_s_sosedyami(tmp_path):
    dv = T.postroit(tmp_path)
    r5 = next(r for r in RE.chitat(tmp_path) if r["strategiya"] == "S5")
    for p, k, h in (("vremya_vyhoda", "13:00→12:00", "a"), ("vtoroe.vremya_vyhoda", "18:00→17:50", "b"), ("propusk_indeks.rost_pct", "1,5→1,25", "c"),
                    ("propusk_indeks.rost_pct", "1,5→1,75", "d"), ("vtoroe.okno_vhoda[0]", "10:30→10:20", "e")):
        US._dopisat(tmp_path, {"v": 1, "vremya": "x", "nomer": 1, "strategiya": "S5", "hash": h, "hash_bazy": r5["hash"], "parametr": p, "kuda": k,
                               "V_sharpe_ew": 0.4, "V_mera": 0.1, "R_sharpe_ew": 1.0})
    return T.sobrat(tmp_path, dv)[0]["luchshij.md"]


def _bloki_i_proza(md):
    v_bloke, bloki, proza = False, [], []
    for ln in md.split("\n"):
        if ln.startswith("```"):
            v_bloke = not v_bloke
        elif v_bloke or ln.startswith("|"):
            bloki.append(ln)
        else:
            proza.append(ln)
    return bloki, proza


def proverit_md_sosedi_slovami(md):
    bloki, proza = _bloki_i_proza(md)
    assert len(bloki) > 20 and max(len(x) for x in bloki) <= 60                  # все таблицы пакета, в том числе блок соседей
    assert max(len(x) for x in proza) <= 100                                      # проза — перенос по 100, как прежде
    assert "Порог роста индекса, %: 1,5 → 1,25" in md and "Порог роста индекса, %: 1,5 → 1,75" in md
    assert "Время выхода (второе правило): 18:00 → 17:50" in md and "Окно сигнала, начало (второе правило): 10:30 → 10:20" in md
    blok = "\n".join(bloki)                                                       # имена латиницей и обрезка — в таблицах не бывает
    assert "vtoroe" not in blok and "propusk" not in blok and "vremya" not in blok and not any(x.rstrip().endswith("→") for x in bloki)


def test_paket_tablicy_do_60_i_sosedi_slovami(tmp_path):
    proverit_md_sosedi_slovami(_md_s_sosedyami(tmp_path))


def test_mutaciya_paket_s_obrezannymi_sosedyami_lovitsya(tmp_path, monkeypatch):
    chestnaya = TX.opisat_soseda
    monkeypatch.setattr(TX, "opisat_soseda", lambda p, k: (p + " " + k)[:28])    # прежняя подпись: имя латиницей, обрезка до 28 знаков
    with pytest.raises(AssertionError):
        proverit_md_sosedi_slovami(_md_s_sosedyami(tmp_path))
    monkeypatch.setattr(TX, "opisat_soseda", chestnaya)
    proverit_md_sosedi_slovami(_md_s_sosedyami(tmp_path / "ok"))


# ---------- п. 3: одно определение DSR с отчётом ----------

def _reestr_vorota(sharpy_otkrytij, s="S5", n=1500):
    reestr = [{"nomer": str(i), "strategiya": s, "hash": f"h{i}", "R_sharpe_ew": sh, "R_n_dnej": n, "R_skos": 0.0, "R_kurtosis": 3.0}
              for i, sh in enumerate(sharpy_otkrytij, 1)]
    vorota = [{"nomer": str(i), "strategiya": s, "hash": f"h{i}", "V_sharpe_ew": sh, "V_n_dnej": n, "V_skos": 0.0, "V_kurtosis": 3.0}
              for i, sh in enumerate(sharpy_otkrytij, 1)]
    return reestr, vorota


def _ozhidaemyj_dsr_prov(sharpy, n_ustoj):
    """DSR проверки по определению отчёта, посчитанный здесь руками: N = открытия + соседи, разброс — только открытия."""
    L = ((DA.OKNA["V"][1] - DA.OKNA["V"][0]).days + 1) / 365.25
    sd = [x / math.sqrt(1500 / L) for x in sharpy]
    return PK.dsr(sd[0], 1500, 0.0, 3.0, len(sharpy) + n_ustoj, statistics.variance(sd))


def proverit_dsr_odno_opredelenie():
    sharpy = [0.9, 0.2, 0.5]
    reestr, vorota = _reestr_vorota(sharpy)
    sosedi = [_ust("top_n", "3→2", v=v, s="S5") for v in (5.0, -4.0, 7.5, 0.1)]       # разброс соседей большой: в разброс DSR входить не должны
    for r in sosedi:
        r["V_n_dnej"] = 1500
    dr, nR, dv, nV = LC._dsr(reestr, vorota, sosedi, "S5", reestr[0], vorota[0], T.FDannye(), {"S5": 3, "S6": 0})
    assert nV == 3 + 4 and nR == 3 + 62 + 3
    assert dv == pytest.approx(_ozhidaemyj_dsr_prov(sharpy, 4), abs=1e-12)
    assert dv == OT.dsr_okna("V", reestr, vorota, "S5", vorota[0], T.FDannye(), PK, 4)[0]
    assert dr == OT.dsr_okna("R", reestr, [], "S5", reestr[0], T.FDannye(), PK, 3)[0]
    assert not math.isnan(dr) and not math.isnan(dv)


def test_dsr_paketa_eto_dsr_otcheta_razbros_tolko_po_otkrytiyam():
    proverit_dsr_odno_opredelenie()


def test_dsr_odno_otkrytie_i_sosedi_razbros_ne_opredelen_nan_kak_v_otchete():
    reestr, vorota = _reestr_vorota([0.9])
    r = _ust("top_n", "3→2", v=0.3)
    r["V_n_dnej"] = 1500
    _, _, dv, nV = LC._dsr(reestr, vorota, [r], "S5", reestr[0], vorota[0], T.FDannye(), {"S5": 0, "S6": 0})
    assert nV == 2 and math.isnan(dv)                                              # при N = 2 и одном открытии разброс не определён (прежний пакет считал 0)


def test_mutaciya_razbros_po_otkrytiyam_i_sosedyam_lovitsya(monkeypatch):
    chestnaya = OT.otkrytye_s

    def s_sosedyami(reestr, vorota, s):
        return chestnaya(reestr, vorota, s) + [{**vorota[0], "V_sharpe_ew": v} for v in (5.0, -4.0, 7.5, 0.1)]
    monkeypatch.setattr(OT, "otkrytye_s", s_sosedyami)                            # прежнее определение пакета: разброс и по соседям
    with pytest.raises(AssertionError):
        proverit_dsr_odno_opredelenie()
