"""Р7-OTD10: отчёт владельцу на реальных файлах — независимое чтение источников против отчёта и мутанты на реальном тексте.

Корень — репозиторий либо песочница репетиции (`OTD10_ROOT`). Пока нет `STAT/R<выпуск>_ZNACH.csv` (заморозка и цепочка — дирижёр), тесты пропускаются с названием причины.
Независимое чтение: свой разбор manifest / TSELI / реестра вердиктов / STATUSY без модулей генератора.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.otd import itog, otchet, render  # noqa: E402
from models_v2.gl3v.otd.src import P, Src  # noqa: E402

RT = Path(os.environ.get("OTD10_ROOT") or ROOT)
G = RT / P


def rel_or_skip() -> int:
    if not (G / "FIX/FIX_h1.json").is_file():
        pytest.skip("нет манифестов FIX")
    rel = itog.release(Src(RT))
    if rel < 10:
        pytest.skip(f"манифесты FIX R{rel}: выпуск R10 ещё не заморожен (дирижёр); репетиция — OTD10_ROOT")
    if not (G / f"STAT/R{rel}_ZNACH.csv").is_file():
        pytest.skip(f"нет STAT/R{rel}_ZNACH.csv: цепочка выпуска R{rel} ещё не записана (дирижёр)")
    return rel


@pytest.fixture(scope="module")
def report():
    rel = rel_or_skip()
    return rel, otchet.text(Src(RT), "нет git")


def indep_goals() -> list:
    """Независимо: (модель, h, текущая, цель) из манифестов и TSELI."""
    tseli = list(csv.DictReader(open(G / "SVOD/TSELI.csv", encoding="utf-8")))
    out = []
    for m in ("HAR-J", "XGBoost", "LightGBM", "Гибрид"):
        for h in (1, 5, 22):
            d = json.load(open(G / f"FIX/FIX_h{h}.json", encoding="utf-8"))
            if m == "Гибрид":
                cur = d["hybrid"]["numbers"]["m17_full"]
            else:
                rec = [v for v in d["versions"] if v["model"] == m and v["recommended"]]
                assert len(rec) == 1
                cur = rec[0]["m17_full_cal"]
            goal = [float(r["цель Ж-312"]) for r in tseli if r["модель"] == m and r["h"] == str(h)]
            assert len(goal) == 1
            out.append((m, h, cur, goal[0]))
    return out


def test_header_n_equals_independent_count_and_every_row(report):
    rel, t = report
    n = sum(1 for _, _, c, g in indep_goals() if c <= g)
    assert f"## Итог: целей достигнуто {n} из 12" in t
    rows = {(r[0], r[1]): r for r in ([c.strip() for c in ln.strip("|").split("|")] for ln in t.split("\n") if ln.startswith("| ")) if len(r) == 7 and r[1].isdigit()}
    for m, h, c, g in indep_goals():
        r = rows[(m, str(h))]
        assert r[3] == f"{c:.4f}".replace(".", ",") and r[4] == f"{g:.3f}".replace(".", ",") and r[6] == ("да" if c <= g else "нет")
        assert r[5] == f"{(c / g - 1) * 100:+.1f}".replace(".", ",")
    assert itog.check_text(t) == []
    assert f"Отчёт владельцу — выпуск FIX R{rel}" in t.split("\n")[0]  # номер выпуска — из манифеста


def test_first_section_is_summary_and_map_tags_exist(report):
    _, t = report
    heads = [ln for ln in t.split("\n") if ln.startswith("## ")]
    assert heads[0].startswith("## Итог: целей достигнуто")
    for w in ("Задачи агентов и время", "План следующего цикла", "Глоссарий", "(а)", "(б)", "(в)", "(в2)", "(в3)", "(г)", "(е)"):
        assert any(h[3:].startswith(w) for h in heads), w


def test_agents_and_plan_are_in_the_report_verbatim(report):
    _, t = report
    rows = list(csv.DictReader(open(G / "OTD/AGENTY.csv", encoding="utf-8")))
    assert rows and all(r["лист"] in t and r["задача"] in t for r in rows)
    assert f"| {int(sum(float(r['время_мин']) for r in rows))} |" in t
    assert (G / "OTD/PLAN.md").read_text(encoding="utf-8").strip("\n") in t


def test_cycle_status_equals_independent_registry_reading(report):
    _, t = report
    reg = list(csv.DictReader(open(G / "VERIFY_STATUS_ITOG.csv", encoding="utf-8")))
    for n in (10, 11):
        last = {}
        for r in reg:
            if re.search(rf"T4C{n}H|^C{n}[A-Z0-9]*_", r["объект"] or "") or (r["примечание"] or "").startswith(f"VERIFY_C{n}"):
                last[r["объект"]] = r["вердикт"].strip()
        want = "в реестре строк нет: ждёт проверки" if not last else "воспроизведено: {}; с замечаниями: {}".format(
            sum(v == "воспроизведено" for v in last.values()), sum(v.startswith("воспроизведено с замечани") for v in last.values()))
        assert any(ln.startswith(f"| C{n} |") and want in ln for ln in t.split("\n")), (n, want)


def test_lstm_gru_print_status_from_statusy_not_tab_cells(report):
    _, t = report
    cov = list(csv.DictReader(open(G / "COVERAGE/STATUSY.csv", encoding="utf-8")))
    for m in ("LSTM", "GRU"):
        for h in (1, 5, 22):
            row = [r for r in cov if r["модель"] == m and r["h"] == str(h)][0]
            ph = re.search(r"заменено на «([^»]+)»", row["основание"])
            line = [ln for ln in t.split("\n") if ln.startswith(f"| {m} | {h} | ")][0]
            assert (f"печать: {ph.group(1)})" in line) if ph else ("печать воспроизведена" not in line)


def test_mutants_on_real_text(report):
    _, t = report
    base = render.norm(t)
    m = re.search(r"\| (\d,\d{4}) \|", t)  # подмена числа М17 в отчёте ловится пересборкой
    assert m and render.norm(t.replace(m.group(0), "| 9,9999 |", 1)) != base
    n = int(re.search(r"достигнуто (\d+) из", t).group(1))
    assert itog.check_text(t.replace(f"достигнуто {n} из", f"достигнуто {n + 1} из", 1)) != []  # N не совпадает с таблицей
    assert itog.check_text(t.replace(f"достигнуто {n} из", f"достигнуто {n - 1} из", 1)) != []


def test_check_and_check_known_green_and_code_sha_from_record(monkeypatch):
    rel = rel_or_skip()
    if not (G / f"OTCHET_R{rel}.md").is_file():
        pytest.skip(f"OTCHET_R{rel}.md ещё не записан (запись после заморозки — дирижёр)")
    assert otchet.cmd_check(RT) == 0 and otchet.cmd_known(RT) == 0
    monkeypatch.setattr(render, "code_sha", lambda: "0" * 64)  # правка модулей после записи не краснит --check: sha кода — из записи (№ 230 а)
    assert otchet.cmd_check(RT) == 0


def test_md_text_uses_given_code_sha_and_body_section():
    doc = render.Doc("T", "t", [], [render.Section("S", [], [], body="как есть")])
    t = render.md_text(doc, "h", "abcdef012345")
    assert "`models_v2/gl3v/otd/` abcdef012345." in t and "## S\n\nкак есть\n" in t
    assert render.CODE_RE.search(t).group(1) == "abcdef012345"
