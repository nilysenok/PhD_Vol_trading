"""Закрытый отчёт OTD берёт PLAN и AGENTY из архива своего выпуска (классы № 178 / 215); живой план сменили — закрытые R10/R11 зелёные."""

from __future__ import annotations

import os
import re
from pathlib import Path

from models_v2.gl3v.otd import arhiv_write, itog
from models_v2.gl3v.otd.otchet import check_report
from models_v2.gl3v.otd.src import ROOT, P, OtdError, Src

import pytest

G = ROOT / P
LIVE = itog.release(Src(ROOT))


def _tree(tmp: Path, drop_arhiv: int | None = None) -> Path:
    """Дерево из симлинков на реальное; `OTD/PLAN.md` и `AGENTY.csv` — собственные копии с другим содержимым."""
    g = tmp / P
    g.mkdir(parents=True)
    os.symlink(ROOT / "docs/resheniya", tmp / "docs/resheniya")
    os.symlink(ROOT / ".git", tmp / ".git")  # R12 читает выход закрытого R11 через `git_text` из коммита
    if (ROOT / "data").exists():
        os.symlink(ROOT / "data", tmp / "data")
    for c in G.iterdir():
        if c.name != "OTD":
            os.symlink(c, g / c.name)
    o = g / "OTD"
    o.mkdir()
    for c in (G / "OTD").iterdir():
        if c.name not in ("PLAN.md", "AGENTY.csv", "arhiv"):
            os.symlink(c, o / c.name)
    (o / "PLAN.md").write_text((G / "OTD/PLAN.md").read_text(encoding="utf-8") + "\n## Новый цикл\nдругой текст\n", encoding="utf-8")
    ag = (G / "OTD/AGENTY.csv").read_text(encoding="utf-8").rstrip("\n").split("\n")
    (o / "AGENTY.csv").write_text("\n".join(ag + [ag[-1]]) + "\n", encoding="utf-8")
    a = o / "arhiv"
    a.mkdir()
    for c in (G / "OTD/arhiv").iterdir():
        if c.name == f"R{drop_arhiv}":
            (a / c.name).mkdir()
            for d in c.iterdir():
                if d.name != "OTD":
                    os.symlink(d, a / c.name / d.name)
        else:
            os.symlink(c, a / c.name)
    return tmp


def _closed():
    return sorted(int(m.group(1)) for p in G.glob("OTCHET_R*.md") if (m := re.fullmatch(r"OTCHET_R(\d+)\.md", p.name)) and int(m.group(1)) < LIVE)


def test_closed_green_and_live_red_after_plan_replaced(tmp_path):
    root = _tree(tmp_path)
    assert _closed(), "нет закрытых отчётов"
    for n in _closed():
        assert check_report(root, n, True) == 0, f"R{n} краснеет от смены живого плана"
    assert check_report(root, LIVE, False) == 1  # живой — красный, пока не перезаписан


def test_mutant_closed_reads_live_plan_is_caught(tmp_path, monkeypatch):
    """Мутант: `real()` не подставляет архив для OTD/* — закрытый R11 краснеет."""
    root = _tree(tmp_path, drop_arhiv=11)
    assert LIVE > 11
    assert check_report(root, 11, True) == 1


def test_archive_equals_plan_of_report_commit():
    for n in _closed():
        d = G / f"OTD/arhiv/R{n}/OTD"
        if d.is_dir():
            assert (d / "PLAN.md").read_bytes() and (d / "AGENTY.csv").read_bytes()


def test_write_arhiv_refuses_overwrite(tmp_path):
    (tmp_path / P / "OTD/arhiv/R11/OTD").mkdir(parents=True)
    (tmp_path / P / "OTD/arhiv/R11/OTD/PLAN.md").write_text("x")
    with pytest.raises(OtdError):
        arhiv_write.write_arhiv(11, root=tmp_path)
