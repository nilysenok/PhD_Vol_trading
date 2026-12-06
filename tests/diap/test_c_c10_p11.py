"""Ц11м (замечания проверки П11): две непойманные мутации и прежний способ V26 только для открытий № 1–16 с прежним `sha_koda`.

Мутации (подкладываются в копии каталога, C_DIAP_SKRIPTY): (а) стоп от цены сигнала вместо открытия бара входа; (б) окно сделок без последнего
дня (`vh < b`); (в) прежний способ V26 принят для строки текущего `sha_koda`. Данных проверки тест не читает."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_posle as PO  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_stress as ST  # noqa: E402
import c_vorota as VO  # noqa: E402
import c_vorota_sverka as SV  # noqa: E402
import test_c_progon as P  # noqa: E402
import test_c_vorota_sverka as TS  # noqa: E402


# ---------- (а) стоп считается от открытия бара входа ----------

def stop_na_lente(zakr_signala, zakr_bara2):
    """Отрезок: бары 1–4 (вход на баре 1 по открытию 100); сигнал — закрытие бара 0; стоп 5 %. Возвращает позицию после стопа."""
    c = np.array([zakr_signala, 100.0, zakr_bara2, 100.0, 100.0, 100.0])
    b = pd.DataFrame({"open": [100.0] * 6, "close": c})
    poz, kod = PO.stop(b, np.array([0, 1.0, 1.0, 1.0, 1.0, 0]), np.zeros(6, dtype=int), 5.0)
    return poz, kod


def test_stop_uroven_ot_otkrytiya_bara_vhoda_srabatyvaet_a_ot_ceny_signala_net():
    poz, kod = stop_na_lente(90.0, 94.0)           # цена сигнала 90 (уровень 85,5 не пробит), от открытия 100 уровень 95 пробит закрытием 94
    assert list(poz) == [0, 1, 1, 0, 0, 0] and kod[2] == PO.STOP


def test_stop_ne_srabatyvaet_ot_otkrytiya_hotya_ot_ceny_signala_srabotal_by():
    poz, kod = stop_na_lente(110.0, 100.0)         # от цены сигнала 110 уровень 104,5 пробит закрытием 100; от открытия 100 уровень 95 — нет
    assert list(poz) == [0, 1, 1, 1, 1, 0] and PO.STOP not in list(kod)


# ---------- (б) граница окна сделок нестрогая ----------

def test_sdelka_v_poslednij_den_okna_vhodit_sosednie_net():
    vh = ["2021-02-28 18:00", "2021-03-01 10:00", "2021-03-31 15:00", "2021-04-01 00:00"]
    s = ST.sdelki_v_okne(pd.DataFrame({"vhod": pd.to_datetime(vh), "rezultat": [1.0, 2.0, 3.0, 4.0]}), ("2021-03-01", "2021-03-31"))
    assert list(s["rezultat"]) == [2.0, 3.0]


# ---------- прежний способ V26: только открытия № 1–16 с прежним sha_koda ----------

def staryj_i_novyj(tmp_path):
    """Два открытия на подменах; V26 открытия 1 переписан значениями прежнего способа; возвращает (подмены, число изменённых столбцов)."""
    TS.dva_otkrytiya(tmp_path)
    dannye, pokaz = P.Dannye(), P.Pokaz()
    dni = pd.read_parquet(tmp_path / "vorota" / "1" / "dni.parquet")
    stavka = dannye.stavka("proverka", "osnovnoj")
    bumagi = sorted(dni["ticker"].unique())
    staryj = SV._staryj_v26(dni, stavka, dannye.OKNA, bumagi, pokaz)
    novyj = SV.pokazateli_v26(dni, stavka, dannye.OKNA, bumagi, pokaz)
    izm = [k for k in RE.POKAZ9 if RE.fmt(f"V26_{k}", staryj.get(k)) != RE.fmt(f"V26_{k}", novyj.get(k))]
    for k in RE.POKAZ9:
        TS.pravit_vorota(tmp_path, 1, f"V26_{k}", RE.fmt(f"V26_{k}", staryj.get(k)))
    return {"dannye": dannye, "pokaz": pokaz}, izm


def test_staryj_v26_novaya_stroka_krasnaya_staraya_zelenaya(tmp_path):
    m, izm = staryj_i_novyj(tmp_path)
    assert izm, "известный ответ: прежний и новый способы различаются, иначе тест пуст"
    assert any("V26_" in p for p in SV.sverit_peresch(tmp_path, **m))              # sha_koda строки = текущему: прежний способ не принят
    TS.pravit_vorota(tmp_path, 1, "sha_koda", "sha-0")                              # строка, открытая прежним кодом (№ 1, sha ≠ текущему)
    assert SV.sverit_peresch(tmp_path, **m) == []


def test_staryj_v26_ne_dlya_nomera_vyshe_16_dazhe_s_prezhnim_sha(tmp_path, monkeypatch):
    m, _ = staryj_i_novyj(tmp_path)
    TS.pravit_vorota(tmp_path, 1, "sha_koda", "sha-0")
    monkeypatch.setattr(SV, "PREZHNIE_OTKRYTIYA", 0)                                # № 1 теперь «после перечня»
    assert any("V26_" in p for p in SV.sverit_peresch(tmp_path, **m))


def test_mutaciya_staryj_sposob_prinyat_dlya_novoj_stroki_lovitsya(tmp_path, monkeypatch):
    m, _ = staryj_i_novyj(tmp_path)
    assert SV.sverit_peresch(tmp_path, **m) != []
    monkeypatch.setattr(SV, "_prezhnee", lambda v, sha: True)                       # мутация: прежний способ принят всем
    assert SV.sverit_peresch(tmp_path, **m) == []                                   # мутация даёт зелёное — значит, проверка выше её ловит
