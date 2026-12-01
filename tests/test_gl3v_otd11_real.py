"""Р8c-OTD11: отчёт владельцу выпуска R11 на реальных файлах — независимое чтение источников против отчёта и мутанты на реальном тексте.

Независимое чтение: свой разбор UPR8.md, ABL_TABLE.csv, R11_ZNACH.csv, K3_CMP.csv и реестра вердиктов без модулей `otd.r11*`.
Пока нет выпуска R11 или файла OTCHET_R11.md (запись — дирижёр), тесты пропускаются с названием причины.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.otd import itog, otchet, r11chk, render  # noqa: E402
from models_v2.gl3v.otd.src import P, Src  # noqa: E402

G = ROOT / P


def rd(rel: str) -> list:
    return list(csv.DictReader(open(G / rel, encoding="utf-8")))


def dot2comma(s: str) -> str:
    return re.sub(r"(?<=\d)\.(?=\d)", ",", s)


@pytest.fixture(scope="module")
def report() -> str:
    if not (G / "FIX/FIX_h1.json").is_file() or itog.release(Src(ROOT)) < 11:
        pytest.skip("выпуск R11 ещё не заморожен")
    if not (G / "OTCHET_R11.md").is_file():
        pytest.skip("OTCHET_R11.md ещё не записан (дирижёр)")
    return otchet.text(Src(ROOT), "нет git")


@pytest.fixture(scope="module")
def report11() -> str:
    """Закрытый отчёт R11: пересборка по архиву своего выпуска (как `otchet.check_report` для закрытых), sha кода — из записи."""
    from models_v2.gl3v.otd import render as _r
    if not (G / "OTCHET_R11.md").is_file():
        pytest.skip("OTCHET_R11.md не записан")
    src = Src(ROOT, closed=11)
    assert itog.release(src) == 11  # номер выпуска — из архива манифестов
    m = _r.CODE_RE.search((G / "OTCHET_R11.md").read_text(encoding="utf-8"))
    assert m is not None
    return otchet.text(src, "нет git", m.group(1))


def section(t: str, start: str) -> list:
    lines = t.split("\n")
    i = next(k for k, ln in enumerate(lines) if ln.startswith("## " + start))
    j = next((k for k in range(i + 1, len(lines)) if lines[k].startswith("## ")), len(lines))
    return lines[i:j]


def rows_of(sec: list) -> list:
    return [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in sec if ln.startswith("| ") and not ln.startswith("|---")][1:]


def test_check_and_check_known_green_for_r11_and_closed_r10(report):
    assert otchet.cmd_check(ROOT) == 0 and otchet.cmd_known(ROOT) == 0
    assert (G / "OTCHET_R11.md").read_text(encoding="utf-8").split("\n")[0].startswith("# Отчёт владельцу — выпуск FIX R11")


def test_upr8_every_step_and_decision_equals_independent_reading(report):
    src = (G / "UPR8/UPR8.md").read_text(encoding="utf-8")
    steps = [[c.strip() for c in ln.strip("| \n").split("|")] for ln in src.split("\n") if ln.startswith("| UPR8.")]
    assert len(steps) >= 20
    got = {r[1]: r for r in rows_of(section(report, "(ж)"))}
    for s in steps:
        r = got[s[0]]
        assert r[10] == dot2comma(s[9]) and r[4] == dot2comma(s[3]) and r[3] == dot2comma(s[2]), s[0]  # решение, новая и исходная сложность
        assert r[5] == dot2comma(s[4])  # QLIKE до → после
        assert r[9] == dot2comma(s[8])  # время
    cells = re.findall(r"Решение клетки: \*\*(.+?)\*\*", src)
    assert {r[11] for r in got.values()} <= set(cells) | {"база сохраняется"}


def test_upr8_accepted_steps_carry_independent_registry_verdict(report):
    reg = rd("VERIFY_STATUS_ITOG.csv")
    last = {}
    for r in reg:
        last[(r["объект"] or "").strip()] = (r["вердикт"] or "").strip()
    for r in rows_of(section(report, "(ж)")):
        if r[1] in last:
            assert r[12].startswith(last[r[1]]), r[1]
        elif r[10].startswith("принята"):
            assert r[12] == "в реестре вердиктов строк нет"


def test_abl_every_variant_equals_independent_csv_reading(report):
    data = rd("T4/ABL/ABL_TABLE.csv")
    rows = rows_of(section(report, "(з)"))
    assert len(rows) == len(data) == 42
    by = {(r[0], r[1]): r for r in rows}
    for d in data:
        r = by[(d["h"], d["id"])]
        assert r[15] == d["final"] and r[10] == d["status"]
        assert r[8] == (f"{float(d['p_full_b']):.4f}".replace(".", ",") if float(d["p_full_b"]) >= 1e-3 else r[8])
        assert (r[13] == "да") == (d["oos_yes"] == "True")
    assert sum(1 for d in data if d["final"] == "необходима") == 23
    # «кандидат на исключение» не названо выпуском
    assert all("в выпуске" not in r[15] for r in rows)


def test_znach_new_family_bootstrap_and_window_columns_present(report):
    sec = section(report, "(г)")
    head = [c.strip() for c in next(ln for ln in sec if ln.startswith("| h |")).strip("| ").split("|")]
    for c in ("p бутстрапа с Холмом", "p бутстрапа с Холмом, 2022–2025", "Мощность окна 2022–2025", "MDE(0,5), % М17 базы, 2022–2025", "Δ, %, стресс 2020-02…04 (изученный период, справочно)", "p (база лучше), full"):
        assert c in head, c
    src = [r for r in rd("STAT/R11_ZNACH.csv") if r["Окно"] == "full"]
    rows = rows_of(sec)
    assert len(rows) == len(src)
    fam = [r for r in rows if r[1].startswith("сильнейшие модели главы вне четырёх основных")]
    assert len(fam) == 8 and {r[2] for r in fam} == {"S.GRU", "S.LSTM", "S.HARC"}
    boot = head.index("p бутстрапа с Холмом")
    for r, s in zip(sorted(rows, key=lambda x: (x[1], int(x[0]), x[2])), sorted(src, key=lambda x: (x["Семейство"], int(x["h"]), x["Гипотеза"]))):
        assert r[boot] == s["p бутстрапа с Холмом"] and r[11 + 1 + 0] is not None
        assert r[head.index("Статус")] == s["Статус"]


def test_research_sections_are_outside_release_and_k1_status_from_registry(report11):
    reg = rd("VERIFY_STATUS_ITOG.csv")
    k1 = [r for r in reg if (r["примечание"] or "").startswith("VERIFY_K1") or re.match(r"(T4)?K1[\s._]|S-K1", (r["объект"] or "").strip())]
    titles = [ln for ln in report11.split("\n") if ln.startswith("## (и")]
    assert len(titles) == 5 and all("вне выпуска R11" in t.split(";")[0] for t in titles)
    k1_titles = [t for t in titles if t.startswith(("## (и1)", "## (и1б)"))]
    assert all(("ждёт независимой проверки VERIFY_K1" in t) == (not k1) for t in k1_titles)
    assert not re.search(r"T4K1|S-K1|MON|HS22′", "\n".join(section(report11, "Итог:")))


def test_k3_hypotheses_equal_independent_csv_and_stress_is_not_deferred(report):
    sec = section(report, "(и2)")
    k3 = [r for r in rd("T4/K3/K3_CMP.csv") if r["hyp"]]
    assert len(k3) == 2
    for r in k3:
        line = next(ln for ln in sec if f"| {r['hyp']} |" in ln)
        assert f"| {float(r['p_holm_m2']):.4f}".replace(".", ",") in line and "| не подтверждена |" in line
        assert float(r["p_holm_m2"]) >= 0.10  # нет подтверждения при p Холма не меньше предрегистрированного порога
    stress = [ln for ln in sec if ln.startswith("| стресс 2020")]
    assert len(stress) == 2 and all("историческая стресс-проверка, изученный период" in ln for ln in stress)
    assert not [ln for ln in report.split("\n") if "2020" in ln and re.search(r"отложенн", ln, re.I) and "не отложенн" not in ln and "Шок 2020 —" in ln]


def test_every_report_mutant_is_caught_and_honest_text_is_clean(report):
    assert itog.check_text(report) == []
    muts = r11chk.mutants(report)
    assert len(muts) == 4
    for what, m in muts:
        assert m != report and itog.check_text(m), what


def test_substituted_number_in_new_sections_is_caught_by_rebuild(report11):
    written = render.norm((G / "OTCHET_R11.md").read_text(encoding="utf-8"))
    assert written == render.norm(report11)
    for start in ("(ж)", "(з)", "(и1)", "(и2)"):
        sec = section(report11, start)
        ln = next(x for x in sec if x.startswith("| ") and re.search(r"\d,\d{3,}", x))
        bad = report11.replace(ln, re.sub(r"\d,\d{3,}", "9,9999", ln, count=1), 1)
        assert render.norm(bad) != written, start


def test_closed_status_k1_is_not_literal(report):
    """Статус K1 — из реестра: при появлении строк VERIFY_K1 заголовок меняется на счётчик объектов реестра, а не остаётся «ждёт»."""
    from models_v2.gl3v.otd import r11
    rows = [{"объект": "K1 h1 full", "вердикт": "воспроизведено", "примечание": "VERIFY_K1: ряд побитно", "время": "t"}]
    assert "ждёт" not in r11.study_status(rows, "K1") and "воспроизведено: 1" in r11.study_status(rows, "K1")
    assert "ждёт независимой проверки VERIFY_K1" in r11.study_status([], "K1")
