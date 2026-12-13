"""Р10-OTD: закрытый отчёт видит реестр вердиктов как снимок своего выпуска (класс № 178/215); K1s: «с замечаниями» отдельно от иного вердикта."""

from __future__ import annotations

import os
import re
from pathlib import Path

from models_v2.gl3v.otd import arhiv_write, itog, r11
from models_v2.gl3v.otd.otchet import check_report
from models_v2.gl3v.otd.src import ROOT, P, Src

G = ROOT / P
LIVE = itog.release(Src(ROOT))
REG = "VERIFY_STATUS_ITOG.csv"


def _tree(tmp: Path, drop_reg_arhiv: int | None = None) -> Path:
    """Дерево из симлинков; живой реестр — собственная копия с дописанной строкой K1s «не воспроизведено»."""
    g = tmp / P
    g.mkdir(parents=True)
    os.symlink(ROOT / "docs/resheniya", tmp / "docs/resheniya")
    os.symlink(ROOT / ".git", tmp / ".git")  # R12 читает выход закрытого R11 через `git_text` из коммита
    if (ROOT / "data").exists():
        os.symlink(ROOT / "data", tmp / "data")
    for c in G.iterdir():
        if c.name not in (REG, "OTD"):
            os.symlink(c, g / c.name)
    txt = (G / REG).read_text(encoding="utf-8").rstrip("\n")
    (g / REG).write_text(txt + "\nK1S_FULL.csv,не воспроизведено,—,2099-01-01T00:00,VERIFY_K1S: допись во временном дереве\n", encoding="utf-8")
    o = g / "OTD"
    o.mkdir()
    for c in (G / "OTD").iterdir():
        if c.name != "arhiv":
            os.symlink(c, o / c.name)
    a = o / "arhiv"
    a.mkdir()
    for c in (G / "OTD/arhiv").iterdir():
        if c.name == f"R{drop_reg_arhiv}":
            (a / c.name).mkdir()
            for d in c.iterdir():
                if d.name != REG:
                    os.symlink(d, a / c.name / d.name)
        else:
            os.symlink(c, a / c.name)
    return tmp


def _closed():
    return sorted(int(m.group(1)) for p in G.glob("OTCHET_R*.md") if (m := re.fullmatch(r"OTCHET_R(\d+)\.md", p.name)) and int(m.group(1)) < LIVE)


def test_closed_green_after_registry_appended(tmp_path):
    root = _tree(tmp_path)
    assert _closed()
    for n in _closed():
        assert check_report(root, n, True) == 0, f"R{n} краснеет от дописи в живой реестр"


def test_mutant_closed_reads_live_registry_is_caught(tmp_path):
    """Мутант: в архиве R11 нет реестра — закрытый читает живой, дописанная строка меняет текст."""
    assert LIVE > 11
    root = _tree(tmp_path, drop_reg_arhiv=11)
    assert check_report(root, 11, True) == 1


def test_arhiv_write_includes_registry():
    assert REG in arhiv_write.FILES


def test_archived_registry_is_prefix_of_live():
    for n in _closed():
        a = G / f"OTD/arhiv/R{n}/{REG}"
        if a.is_file():
            assert (G / REG).read_bytes().startswith(a.read_bytes())


def _r(obj, v):
    return {"объект": obj, "вердикт": v, "примечание": "VERIFY_K1S"}


def test_k1s_status_known_answer():
    rows = [_r("a", "воспроизведено"), _r("b", "воспроизведено с замечаниями"), _r("c", "воспроизведено с замечаниями"),
            _r("d", "не воспроизведено"), _r("d", "не воспроизведено"), _r("e", "воспроизведено с замечаниями")]
    assert r11.k1s_status(rows) == "K1s: объектов в реестре 5; воспроизведено: 1; с замечаниями: 3; иной вердикт: 1 (d: не воспроизведено)"
    # последняя строка главнее
    rows2 = [_r("a", "не воспроизведено"), _r("a", "воспроизведено")]
    assert r11.k1s_status(rows2) == "K1s: объектов в реестре 1; воспроизведено: 1; с замечаниями: 0; иной вердикт: 0"


def test_k1s_status_mutant_remarks_as_other_is_caught():
    rows = [_r("a", "воспроизведено с замечаниями")]
    s = r11.k1s_status(rows)
    assert "иной вердикт: 0" in s and "с замечаниями: 1" in s
