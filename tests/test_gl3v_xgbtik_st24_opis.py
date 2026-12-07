"""Л15 (X-025): фразы и таблица «опора / итог / HAR-J» в описании модели (`tabl_opis`): известный ответ, версия не совпала, мутанты, боевой файл описания."""
from __future__ import annotations

from pathlib import Path

import pytest
import test_gl3v_xgbtik_helpers as HH

from models_v2.gl3v.xgbtik import st24_md as T, tabl_opis as O
from models_v2.gl3v.xgbtik.consts import DOC

PHRASE = "На h5 и h22 основную точность даёт HAR-опора, деревья вносят поправку."


def mk(kind, h, st, f, full, t19):
    return {"h": h, "kind": kind, "stupen": st, "forma": f, "full": full, "t19": t19}


ROWS = [mk("opora", 1, "Z0", "T2c30", 0.40, 0.30), mk("versiya", 1, "S1", "T2c30", 0.38, 0.27), mk("harj", 1, "", "", 0.49, 0.31),
        mk("opora", 5, "Z0", "T2c30", 0.67, 0.38), mk("versiya", 5, "S5", "T2c30", 0.66, 0.37), mk("harj", 5, "", "", 0.73, 0.41),
        mk("opora", 22, "Z0", "T2a", 0.75, 0.45), mk("versiya", 22, "S22", "T2a", 0.78, 0.44), mk("harj", 22, "", "", 0.88, 0.46), mk("sravn", 22, "SC", "T2a", 0.78, 0.45)]


def stupeni(tmp_path, spravka="да", why="") -> Path:
    p = tmp_path / "STUPENI.csv"
    p.write_text("stupen;forma;h;spravka;prichina_otkaza\n" + f"{O.SPRAVKA};T2a;22;{spravka};{why}\n" + f"{O.SPRAVKA};T2c30;5;{spravka};{why}\n", encoding="utf-8")
    return p


def test_section_known_answer(tmp_path):
    s = O.opora_section(ROWS, stupeni(tmp_path, why="условие 2019"))
    assert PHRASE in s and T.tables_block(ROWS) in s
    lines = {x.split()[2]: x for x in s.splitlines() if x.startswith("- На h")}
    assert "на full хуже итоговой версии (0,4000 против 0,3800)" in lines["h1"] and "справка" not in lines["h1"]
    assert "на full хуже итоговой версии (0,6700 против 0,6600)" in lines["h5"] and "справка" not in lines["h5"]  # опора хуже: причины не нужны
    assert "на full лучше итоговой версии (0,7500 против 0,7800)" in lines["h22"] and "на тесте 2019 хуже (0,4500 против 0,4400)" in lines["h22"]
    assert "справка, в выбор версий справки не входят" in lines["h22"] and "условие отбора не выполнено: условие 2019" in lines["h22"]
    assert "HAR-J" in s and not any(n in s for n in ("Z0", "S22", "SC"))  # названий ступеней в основном тексте нет


def test_no_reason_when_nothing_refused(tmp_path):
    h22 = O.opora_line(ROWS, 22, stupeni(tmp_path, spravka="нет"))
    assert "по условиям отбора отказа нет" in h22 and "справка" not in h22


def test_missing_reference_row_is_refused(tmp_path):
    p = tmp_path / "STUPENI.csv"
    p.write_text("stupen;forma;h;spravka;prichina_otkaza\n" + f"{O.SPRAVKA};T2c30;5;да;\n", encoding="utf-8")  # строки справки для h22 нет
    with pytest.raises(ValueError, match="нужна одна"):
        O.opora_line(ROWS, 22, p)


def write_csv(d, rows):
    p = d / T.CSV_NAME
    p.write_text(T.csv_text(rows), encoding="utf-8")
    return p


def m_of(tmp_path, st="S22"):
    return {"opis": tmp_path / "OPIS.md", "parts": {1: {"stupen": "S1", "forma": "T2c30"}, 5: {"stupen": "S5", "forma": "T2c30"}, 22: {"stupen": st, "forma": "T2a"}}}


def test_rows_none_without_file_and_checked_with_it(tmp_path, monkeypatch):
    assert O.opora_rows(m_of(tmp_path)) is None and O.opora_rows({}) is None  # тестовый путь описания: таблицы нет
    write_csv(tmp_path, ROWS)
    assert len(O.opora_rows(m_of(tmp_path))) == len(ROWS)
    with pytest.raises(ValueError, match="версия h22"):
        O.opora_rows(m_of(tmp_path, st="OTHER"))  # итог в csv не той версии, что в описании
    monkeypatch.setattr(O, "OPIS", tmp_path / "OPIS.md")
    (tmp_path / T.CSV_NAME).unlink()
    with pytest.raises(ValueError, match="нет файла"):
        O.opora_rows(m_of(tmp_path))  # боевой путь без csv — отказ, а не описание без таблицы


def test_mutant_verdict_direction_is_caught(tmp_path):
    mod = HH.mod(HH.mutant(tmp_path, "tabl_opis.py", "verdict_word(vf, of)", "verdict_word(of, vf)"), "tabl_opis")
    p = tmp_path / "STUPENI.csv"
    p.write_text("stupen;forma;h;spravka;prichina_otkaza\n" + f"{mod.SPRAVKA};T2a;22;да;\n", encoding="utf-8")
    assert "на full лучше итоговой версии" not in mod.opora_line(ROWS, 22, p)  # мутант переворачивает знак; боевой код — «лучше»
    assert "на full лучше итоговой версии" in O.opora_line(ROWS, 22, p)


def test_real_description_has_phrase_and_table():
    t = (DOC / "gl3/OPISANIE_2_2_3.md").read_text(encoding="utf-8")
    rows = T.parse_csv((DOC / "gl3" / T.CSV_NAME).read_text(encoding="utf-8"))
    assert PHRASE in t and T.tables_block(rows) in t
    assert "- опора без деревьев h22: ступень `T18gp_0`" in t.split("## Приложение Б")[1]
