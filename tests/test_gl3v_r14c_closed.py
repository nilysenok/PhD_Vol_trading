"""Закрытые отчёты OTD R12 и R13 пересобираются побитно после выпуска R14 (класс № 178).

R12 читал архивы FIX всех выпусков подряд и заносил в входы архив более нового выпуска; R13 читал живой `STAT/SLOZHNOST_V2.csv` (в R14 там простая HAR-J h5 S1).
"""

from __future__ import annotations

import pytest

from models_v2.gl3v.otd.otchet import check_report
from models_v2.gl3v.otd.src import P, ROOT, Src

SLOZ = "STAT/SLOZHNOST_V2.csv"


@pytest.mark.parametrize("n", [12, 13])
def test_closed_report_rebuilds_bitwise(n):
    assert check_report(ROOT, n, True) == 0


def test_r13_archive_exists_and_is_used():
    assert (ROOT / P / "OTD/arhiv/R13" / SLOZ).is_file()
    assert Src(ROOT, closed=13).real(P + SLOZ) == f"{P}OTD/arhiv/R13/{SLOZ}"


def test_r12_inputs_do_not_include_newer_fix_archive():
    text = (ROOT / P / "OTCHET_R12.md").read_text(encoding="utf-8")
    assert "FIX_h1_9010324d.json" not in text


def test_mutant_closed_r13_reads_live_sloz_is_caught(monkeypatch):
    orig = Src.real

    def live(self, rel):
        return rel if rel == P + SLOZ else orig(self, rel)

    monkeypatch.setattr(Src, "real", live)
    assert check_report(ROOT, 13, True) != 0
