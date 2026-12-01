"""Р9-OTD12: генераторы `otd` и отчёт владельцу выпуска R12 на реальных файлах — независимое чтение источников против таблиц и отчёта, закрытые R10 и R11 по архивам своих выпусков.

Независимое чтение: свой разбор `UPR8/decisions_*.json`, `T4/ABL/ABL_TABLE.csv`, `STAT/R11_ZNACH.csv` (текущий и из git, коммит выпуска R11) без модулей `otd.r12res`.
Пока выпуск не R12 или нет `OTCHET_R12.md`, тесты пропускаются с названием причины.
"""
from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.otd import build, harj, itog, otchet, r12res  # noqa: E402
from models_v2.gl3v.otd.src import P, Src  # noqa: E402

G = ROOT / P
CELLS = {"UPR8.HJ22.N1": "HJ22", "UPR8.XG1.I120": "XG1", "UPR8.XG5.I5": "XG5", "UPR8.XG22.L6": "XG22", "UPR8.LG5.GF175": "LG5"}


@pytest.fixture(scope="module")
def report() -> str:
    if not (G / "FIX/FIX_h1.json").is_file() or itog.release(Src(ROOT)) < 12:
        pytest.skip("выпуск R12 ещё не заморожен")
    if not (G / "OTCHET_R12.md").is_file():
        pytest.skip("OTCHET_R12.md ещё не записан")
    return (G / "OTCHET_R12.md").read_text(encoding="utf-8")


def sec(t: str, start: str) -> list:
    lines = t.split("\n")
    i = next(k for k, ln in enumerate(lines) if ln.startswith("## " + start))
    j = next((k for k in range(i + 1, len(lines)) if lines[k].startswith("## ")), len(lines))
    return lines[i:j]


def rows(s: list) -> list:
    return [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in s if ln.startswith("| ") and not ln.startswith("|---")][1:]


def step(cell: str, sid: str) -> dict:
    d = json.loads((G / f"UPR8/decisions_{cell}.json").read_text(encoding="utf-8"))
    return next(s for s in d["steps"] if s["id"] == sid)


def test_all_generators_green_live_and_closed(report):
    assert build.cmd_check(ROOT) == 0
    assert otchet.cmd_check(ROOT) == 0  # R12, затем закрытые R10 и R11 по архивам своих выпусков
    assert otchet.cmd_known(ROOT) == 0
    assert otchet.check_report(ROOT, 10, True) == 0 and otchet.check_report(ROOT, 11, True) == 0


def test_closed_r11_archive_present_and_closed_text_unchanged_by_r12_inputs():
    for rel in ("COVERAGE/STATUSY.csv", "STAT/FINAL_ZH1.csv", "STAT/R11_ZNACH.csv", "STAT/SLOZHNOST.csv"):
        assert (G / "OTD/arhiv/R11" / rel).is_file(), rel
    head = (G / "OTCHET_R11.md").read_text(encoding="utf-8").split("\n")[0]
    assert head.startswith("# Отчёт владельцу — выпуск FIX R11")


def test_upr8_complexity_in_tables_equals_decisions_not_literals(report):
    hj = [r for r in rows(sec(report, "(д) ")) if r[0] == "UPR8.HJ22.N1"]
    assert hj, "строка UPR8.HJ22.N1 в таблице (д)"
    cx = step("HJ22", "UPR8.HJ22.N1")["cx"]
    assert hj[0][5] == str(int(cx["features"])) and hj[0][6] == str(int(cx["params"]))
    b = [r for r in rows(sec(report, "(б) ")) if r[2] in CELLS]
    assert {r[2] for r in b} == set(CELLS)
    for r in b:
        cx = step(CELLS[r[2]], r[2])["cx"]
        assert int(r[6]) == int(cx["features"]), r[2]
        t_fit = cx.get("fit_sec", cx.get("wall_sec"))
        assert r[10] == f"{t_fit:.4f}".replace(".", ","), r[2]  # время обучения — из решения клетки
        if cx.get("pred_sec") is not None:
            assert r[11] == f"{cx['pred_sec'] * 1000:.3f}".replace(".", ","), r[2]
        if r[2] == "UPR8.HJ22.N1":
            assert int(r[7]) == int(cx["params"])


def test_hybrid_simple_versions_equal_abl_table_and_are_in_t1_and_e2(report):
    abl = list(csv.DictReader(open(G / "T4/ABL/ABL_TABLE.csv", encoding="utf-8")))
    for h, sid in ((1, "A_L"), (5, "HH_B"), (22, "P_F0")):
        r = next(x for x in abl if x["h"] == str(h) and x["id"] == sid)
        full = f"{float(r['m17_full']):.4f}".replace(".", ",")
        assert f"T4ABLH{h}.{sid}: {full}" in report, (h, sid)
        ee = [x for x in rows(sec(report, "(е2) ")) if x[0] == "Гибрид" and x[6].startswith(f"T4ABLH{h}.{sid} ")]
        assert len(ee) == 1 and ee[0][8] == full, (h, sid)


def _git_znach() -> list:
    out = subprocess.run(["git", "-C", str(ROOT), "show", f"{r12res.R11_OUT_COMMIT}:{P}STAT/R11_ZNACH.csv"], capture_output=True, text=True)
    assert out.returncode == 0
    return list(csv.DictReader(io.StringIO(out.stdout)))


def test_h22_harj_base_change_row_equals_git_and_current_znach(report):
    old, cur = _git_znach(), list(csv.DictReader(open(G / "STAT/R11_ZNACH.csv", encoding="utf-8")))

    def pick(d, fam):
        g = [r for r in d if r["Окно"] == "full" and r["h"] == "22" and r["Семейство"].startswith(fam) and r["База"].startswith("HAR-J:")]
        assert len(g) == 1
        return g[0]
    s = sec(report, "(е3) ")
    assert "теперь сравнивается с N1, а не с J1b" in s[0]
    got = [r for r in rows(s) if r[0] == "full" and r[1] == "точная"]
    assert len(got) == 1
    a, b = pick(old, "точная"), pick(cur, "точная")
    assert "T1c10.J1b" in a["База"] and "UPR8.HJ22.N1" in b["База"]
    assert got[0][2] == a["База"] and got[0][3] == b["База"]
    assert got[0][6] == f"{a['p (односторонний)']} → {b['p (односторонний)']}"
    assert got[0][7] == f"{a['p Холма']} → {b['p Холма']}"
    assert a["p Холма"] != b["p Холма"]  # смена базы действительно меняет p: прежнее число читается из git, а не из живого файла


def test_changes_table_covers_roles_and_after_r11_section_lists_three_studies(report):
    e2 = rows(sec(report, "(е2) "))
    assert {(r[0], r[1], r[2]) for r in e2} >= {("HAR-J", "22", "точная"), ("XGBoost", "22", "простая"), ("Гибрид", "5", "простая версия гибрида (134)")}
    n1 = next(r for r in e2 if r[:3] == ["HAR-J", "22", "точная"])
    assert n1[3].startswith("T1c10.J1b") and n1[6].startswith("UPR8.HJ22.N1") and n1[10] == "сменилась"
    i5 = sec(report, "(и5) ")
    assert "вне выпуска R12" in i5[0].split(";")[0]
    kinds = {r[0].split(" ")[0] for r in rows(i5)}
    assert kinds == {"K1X", "UPR9", "CAL"}
    assert "Статус" in {r[1] for r in rows(i5)}
    assert any("ниже MDE" in r[2] for r in rows(i5) if r[0].startswith("K1X"))


def test_plan_and_agents_files_are_the_sources(report):
    # закрытый R12 сверяется с архивом своего плана (класс № 178), живой PLAN.md — уже R13
    assert (G / "OTD/arhiv/R12/OTD/PLAN.md").read_text(encoding="utf-8").strip()[:200] in report
    assert harj.UPR8_DIR.format(cell="HJ22") == P + "UPR8/decisions_HJ22.json"
