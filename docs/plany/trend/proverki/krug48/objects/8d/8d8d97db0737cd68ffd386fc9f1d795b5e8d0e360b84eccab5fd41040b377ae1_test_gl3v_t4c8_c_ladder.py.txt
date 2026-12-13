"""Р6-K8C: перечень лестниц цикла 8 (`t4c8/ladder.py`) совпадает с карточками C8 (число пар по h, id, роли, Г-пары)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from models_v2.gl3v.t4c8 import ladder as LD

CARDS = Path(__file__).resolve().parents[1] / "docs/otchety/gl3v/T4/C8"


def test_counts_per_h_equal_cards():
    assert {h: len(LD.IDS[h]) for h in LD.HS} == {1: 14, 5: 11, 22: 11} == LD.COUNTS
    assert len(LD.all_registered()) == 36 == len(set(LD.all_registered()))


@pytest.mark.parametrize("h", LD.HS)
def test_card_sec8_counts_and_ids(h):
    txt = (CARDS / f"C8_CARD_h{h}.md").read_text(encoding="utf-8")
    sec = txt[txt.index("## 8. Регистрация и N"):]
    assert f"Префикс `T4C8H{h}.`" in sec
    main_n = int(re.search(r"\*\*(\d+) пар", sec).group(1))
    total = int(re.search(r"итого (\d+)", sec).group(1)) if "итого" in sec else main_n
    assert total == len(LD.IDS[h])                                   # итог карточки = число пар перечня
    line = next(s for s in sec.splitlines() if "пар:**" in s)
    listed = [x.strip() for x in re.split(r"[,;]", line.split("пар:**")[1].split(";")[0])]
    assert len(listed) == main_n and all(x.replace(".", "") in LD.IDS[h] or x in LD.IDS[h] for x in listed[:main_n - 1])


def test_exact_ids_by_h():
    assert LD.IDS[1] == ("B0", "HH", "HH½", "HHk", "HHk½", "HHp", "HH½p", "HHi", "F", "C1k", "C2k", "G", "HHg", "HH.2018")
    assert LD.IDS[5] == ("B0", "ANC-L", "ANC-Lp", "ANC-Ly", "P5½", "P5½p", "F", "C1k", "C2k", "G", "ANC-Lк")
    assert LD.IDS[22] == ("B0", "P22", "P22p", "M22", "M22p", "HK22", "HK22p", "F", "C1k", "C2k", "G")


def test_roles_known_and_one_g_per_h():
    for h in LD.HS:
        assert set(LD.ROLE[h].values()) <= set(LD.ROLES)
        assert LD.role_of(h, "G") == "diag" and sum(i == "G" for i in LD.IDS[h]) == 1
        assert LD.role_of(h, "F") == "main" and LD.role_of(h, "C1k") == LD.role_of(h, "C2k") == "ctrl"
    assert {i for i in LD.IDS[1] if LD.role_of(1, i) == "diag"} == {"G", "HHg", "HH.2018"}
    assert {i for i in LD.IDS[5] if LD.role_of(5, i) == "diag"} == {"G", "ANC-Lк"}
    assert {i for i in LD.IDS[1] if LD.role_of(1, i) == "ctrl"} >= {"HHk", "HHk½", "HHp", "HH½p"}
    assert {i for i in LD.IDS[5] if LD.role_of(5, i) == "ctrl"} >= {"ANC-Lp", "P5½p"}
    assert {i for i in LD.IDS[22] if LD.role_of(22, i) == "ctrl"} >= {"P22p", "M22p", "HK22p"}


def test_param_free_steps_and_no_k1():
    assert all(LD.n_params(h, i) == 0 for h, i in ((1, "HH½"), (5, "P5½"), (22, "M22")))
    assert not any("K1" in i for h in LD.HS for i in LD.IDS[h]) and not any(r == "abl" for h in LD.HS for r in LD.ROLE[h].values())


def test_g_notes_and_paths_exist():
    root = Path(__file__).resolve().parents[1]
    for h in LD.HS:
        n = LD.note_of(h, "G")
        assert "диагностика, посчитано до регистрации (Р6-ARH8)" in n
        assert all((root / p).exists() and p in n for p in LD.g_paths(h))


def test_registered_ids_have_prefix():
    for h in LD.HS:
        assert all(x.startswith(f"T4C8H{h}.") for x in LD.registered(h))
