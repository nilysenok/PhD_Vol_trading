"""Тесты листа ЗК-Л4: во всех трёх документах (записка гибриду, приложение, счёт попыток по кругам) есть ясная фраза про номер 12 в журнале просмотров; сам `PROSMOTRY.csv` не менялся
(sha256 из отчёта проверяющего, шесть строк с `krug = 12`), `POPYTKI.csv` и `VYBOR_K11.csv` тоже."""
from __future__ import annotations

import hashlib

import test_gl3v_xgbtik_st44_helpers as H

from models_v2.gl3v.xgbtik.consts import DOC

PHRASE = "номер 12 в журнале просмотров — запись о строках конца декабря 2025, не круг отбора; кругов отбора 11"
FILES = ("ZAPISKA_GIBRIDU.md", "PRILOZHENIE.md", "POPYTKI_PO_KRUGAM.md")
SHA = {"PROSMOTRY.csv": "0b2f06348269244e78353fef3d533ea2befe877fcdda01593052925c94d6fd89", "POPYTKI.csv": "7356b920ef31b5f253ef6f9d66115c4530ebee61fd8acd60ed1d70400cde6d46",
       "krug_11/VYBOR_K11.csv": "56288b99f351f2c857a4978914d73097a7bc7e79f430f9a57d2ed6bac0b70766"}


def test_phrase_is_in_the_three_built_texts_and_files():
    built = H.built()
    for name in ("PRILOZHENIE.md", "POPYTKI_PO_KRUGAM.md"):
        assert PHRASE in built[name], name
    for name in FILES:  # пункты списков записки перенесены на строки ≤ 60 знаков: сравниваем без учёта переносов
        assert PHRASE in " ".join((DOC / "zakrytie" / name).read_text(encoding="utf-8").split()), name


def test_phrase_is_not_a_vacuous_match():
    assert PHRASE not in "Круга 12 нет." and PHRASE.count("12") == 1 and "11" in PHRASE


def test_journal_files_are_untouched():
    for rel, sha in SHA.items():
        assert hashlib.sha256((DOC / rel).read_bytes()).hexdigest() == sha, rel
    rows = (DOC / "PROSMOTRY.csv").read_text(encoding="utf-8").splitlines()
    assert sum(1 for r in rows if r.split(";")[1:2] == ["12"] or ";12;" in r) >= 6
