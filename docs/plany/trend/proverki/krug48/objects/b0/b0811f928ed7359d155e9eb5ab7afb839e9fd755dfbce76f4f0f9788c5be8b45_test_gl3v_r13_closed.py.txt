"""Закрытые проверки не читают живой вход после записи R13 (класс № 178).

1. `otd.otchet --check` для R12 читает `STAT/R11_ZNACH.csv` из `OTD/arhiv/R12/` (R13 переписал живой файл).
2. `t4cyc.report --check` читает манифесты FIX из архива выпуска R12 (`FIX/arhiv/FIX_h<h>_ac7437be.json`), а не из живых (release 13).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from models_v2.gl3v.otd.otchet import check_report
from models_v2.gl3v.otd.src import P, ROOT, Src
from models_v2.gl3v.t4cyc import facts, inputs, report
from models_v2.gl3v.t4cyc.src import Src as CycSrc
from models_v2.gl3v.t4cyc.src import fix_closed

G = ROOT / P
ZN = "STAT/R11_ZNACH.csv"


def _sha(p: Path, n: int = 12) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:n]


def _recorded() -> str:
    text = (G / "OTCHET_R12.md").read_text(encoding="utf-8")
    key = f"`{P}{ZN}` "
    return text[text.index(key) + len(key):][:12]


# ---- OTD R12 ----------------------------------------------------------------------------------

def test_otd_r12_archive_zn_has_sha_of_report_header():
    assert _sha(G / "OTD/arhiv/R12" / ZN) == _recorded()


def test_otd_r12_real_path_is_archive_and_live_differs():
    assert Src(ROOT, closed=12).real(P + ZN) == f"{P}OTD/arhiv/R12/{ZN}"
    assert _sha(G / ZN) != _recorded(), "живой R11_ZNACH переписан после R12 — иначе проверка ничего не доказывает"


def test_otd_r12_check_green():
    assert check_report(ROOT, 12, True) == 0


def test_otd_mutant_closed_r12_reads_live_zn_is_caught(monkeypatch):
    orig = Src.real

    def live_zn(self, rel):
        return rel if rel == P + ZN else orig(self, rel)

    monkeypatch.setattr(Src, "real", live_zn)
    assert check_report(ROOT, 12, True) != 0


# ---- CYC --------------------------------------------------------------------------------------

@pytest.mark.parametrize("h", [1, 5, 22])
def test_cyc_fix_closed_is_archive_with_task_sha(h):
    rel = f"FIX/FIX_h{h}.json"
    a = fix_closed(P + rel)
    assert a == f"{P}FIX/arhiv/FIX_h{h}_ac7437be.json"
    assert _sha(ROOT / a, 16) == inputs.SHA[rel]
    assert _sha(ROOT / P / rel, 16) != inputs.SHA[rel], "живой манифест уже другого выпуска"


def test_cyc_other_paths_unchanged():
    assert fix_closed(P + "REESTR.csv") == P + "REESTR.csv"


def test_cyc_check_green_on_archive():
    src = CycSrc()
    assert report.check_diffs(src) == []
    assert inputs.check(src)[0] == []


def test_cyc_mutant_facts_reads_live_fix_is_caught(monkeypatch):
    monkeypatch.setattr(facts, "fix_closed", lambda rel: rel)
    assert report.check_diffs(CycSrc()) != []


def test_cyc_mutant_inputs_check_reads_live_fix_is_caught(monkeypatch):
    monkeypatch.setattr(inputs, "fix_closed", lambda rel: rel)
    assert inputs.check(CycSrc())[0] != []
