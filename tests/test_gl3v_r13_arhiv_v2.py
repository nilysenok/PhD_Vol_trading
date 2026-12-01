"""Закрытые отчёты R10-R12 читают `STAT/SLOZHNOST_V2.csv` из архива своего выпуска (классы № 178 / 215): R13 переписал живой файл."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from models_v2.gl3v.otd import arhiv_write
from models_v2.gl3v.otd.otchet import check_report
from models_v2.gl3v.otd.src import P, ROOT, Src

G = ROOT / P
REL = "STAT/SLOZHNOST_V2.csv"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def _recorded(n: int) -> str:
    text = (G / f"OTCHET_R{n}.md").read_text(encoding="utf-8")
    i = text.index(f"`{P}{REL}` ") + len(f"`{P}{REL}` ")
    return text[i:i + 12]


@pytest.mark.parametrize("n", [10, 11, 12])
def test_archive_v2_has_sha_recorded_in_closed_report(n):
    assert _sha(G / f"OTD/arhiv/R{n}/{REL}") == _recorded(n)


@pytest.mark.parametrize("n", [10, 11, 12])
def test_real_path_of_closed_v2_is_archive(n):
    assert Src(ROOT, closed=n).real(P + REL) == f"{P}OTD/arhiv/R{n}/{REL}"
    assert Src(ROOT).real(P + REL) == P + REL


def test_arhiv_write_archives_v2():
    assert REL in arhiv_write.FILES


def test_closed_r10_r11_green_with_live_v2_rewritten():
    assert _sha(G / REL) != _recorded(11), "живой V2 должен отличаться от записанного (R13 переписал)"
    assert check_report(ROOT, 10, True) == 0
    assert check_report(ROOT, 11, True) == 0


def _tree_without_v2_archive(tmp: Path, n: int) -> Path:
    g = tmp / P
    g.mkdir(parents=True)
    os.symlink(ROOT / "docs/resheniya", tmp / "docs/resheniya")
    if (ROOT / "data").exists():
        os.symlink(ROOT / "data", tmp / "data")
    for c in G.iterdir():
        if c.name != "OTD":
            os.symlink(c, g / c.name)
    o = g / "OTD"
    o.mkdir()
    for c in (G / "OTD").iterdir():
        if c.name != "arhiv":
            os.symlink(c, o / c.name)
    a = o / "arhiv"
    a.mkdir()
    for c in (G / "OTD/arhiv").iterdir():
        if c.name != f"R{n}":
            os.symlink(c, a / c.name)
            continue
        for f in c.rglob("*"):
            rel = f.relative_to(c)
            if f.is_dir():
                (a / c.name / rel).mkdir(parents=True, exist_ok=True)
            elif str(rel) != REL:  # мутант: архивной копии V2 нет, закрытый отчёт читает живой
                (a / c.name / rel).parent.mkdir(parents=True, exist_ok=True)
                os.symlink(f, a / c.name / rel)
    return tmp


def test_mutant_closed_reads_live_v2_is_caught(tmp_path):
    root = _tree_without_v2_archive(tmp_path, 11)
    assert check_report(root, 11, True) == 1
