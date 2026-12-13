"""Р9-OTD: отчёт владельцу R11 — K1s вместо прежнего K1, номер выпуска из манифеста, план и агенты из файлов, формулировки о шоке 2020.

Независимое чтение: свой разбор `K1S_DEV.md`, `K1S_FULL.md`, `OTD/AGENTY.csv`, `OTD/PLAN.md` и рядов parquet без модулей `otd.r11*`; мутанты — на реальном тексте и на копиях рядов во временном каталоге.
"""
from __future__ import annotations

import csv
import hashlib
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.otd import itog, otchet, r11, r11chk, r11k1  # noqa: E402
from models_v2.gl3v.otd.src import P, Src  # noqa: E402

G = ROOT / P
SER = ROOT / "data/regen/gl3v/T4"


@pytest.fixture(scope="module")
def report() -> str:
    if not (G / "FIX/FIX_h1.json").is_file() or itog.release(Src(ROOT)) < 11:
        pytest.skip("выпуск R11 ещё не заморожен")
    if not (G / "T4/K1/K1S_DEV.md").is_file():
        pytest.skip("нет K1S_DEV.md")
    return otchet.text(Src(ROOT), "нет git")


def section(t: str, start: str) -> list:
    lines = t.split("\n")
    i = next(k for k, ln in enumerate(lines) if ln.startswith("## " + start))
    j = next((k for k in range(i + 1, len(lines)) if lines[k].startswith("## ")), len(lines))
    return lines[i:j]


def rows_of(sec: list) -> list:
    return [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in sec if ln.startswith("| ") and not ln.startswith("|---")][1:]


def test_k1s_is_main_and_old_k1_only_marked_before_pit_fix(report):
    sec = section(report, "(и1) ")
    rows = rows_of(sec)
    assert [r[0] for r in rows[:3]] == [r11k1.NEW_LABEL] * 3 and [r[1] for r in rows[:3]] == ["1", "5", "22"]
    old = rows[3:]
    assert len(old) == 3 and all(r[0] == r11k1.OLD_LABEL and "до исправления PIT" in r[0] and "дефект PIT" in r[13] for r in old)
    assert all("дефектному PIT" in r[12] for r in old)
    # прежний K1 не встречается как основная строка нигде в разделе
    assert not [r for r in rows if r[0].startswith("K1 ") and "основная" in r[0]]


def test_k1s_dev_numbers_equal_independent_reading_and_h5_h22_wording(report):
    src = (G / "T4/K1/K1S_DEV.md").read_text(encoding="utf-8").split("\n")
    i = next(k for k, ln in enumerate(src) if ln.startswith("## 1. R1"))
    tab = [[c.strip() for c in ln.strip("| \n").split("|")] for ln in src[i:i + 8] if ln.startswith("| ") and not ln.startswith("|---")][1:]
    got = {r[1]: r for r in rows_of(section(report, "(и1) "))[:3]}
    for t in tab:
        h, n, mb, mk, d = t[0], t[2], t[3], t[4], t[5]
        r = got[h]
        assert (r[3], r[4], r[5], r[6]) == (n, mb, mk, d)
    assert "не исполняется (99 строк < 100 по карточке)" in got["5"][13]
    assert "событий нет при строгом PIT" in got["22"][13]
    assert got["1"][11] == "да" and got["5"][11] == "нет" and got["22"][11] == "нет"


def test_full_families_roles_main_is_hybrid_k1s_vs_model_k1s_mixed_is_reference(report):
    rows = rows_of(section(report, "(и1б)"))
    by = {r[0]: r for r in rows}
    assert set(by) == {"A", "B", "C", "D", "M"}
    assert by["B"][2].startswith("основное") and re.search(r"гибрид \+ K1s.*самостоятельной \+ K1s", by["B"][1])
    assert "не цитировать" in by["M"][2] and not by["M"][2].startswith("основное")
    assert rows[0][0] == "B" and rows[-1][0] == "M"
    # числа основного семейства — как в источнике
    src = (G / "T4/K1/K1S_FULL.md").read_text(encoding="utf-8")
    blk = src.split("## Семейство B:")[1].split("## Семейство C:")[0]
    full = next(ln for ln in blk.split("\n") if "| full |" in ln)
    c = [x.strip() for x in full.strip("| ").split("|")]
    assert by["B"][4] == c[4].replace(".", ",") and by["B"][5] == c[5] and by["B"][6] == c[6]


def test_class_a_questions_present_with_defaults(report):
    t = "\n".join(section(report, "(и1б)"))
    assert "(1) вносить ли K1s в самостоятельные модели" in t and "(2) подача" in t
    q3 = next(ln for ln in t.split("\n") if ln.startswith("- (3)"))
    assert "первичное раскрытие рекомендованных сумм дивидендов" in q3 and "умолчание: не подключать" in q3
    assert "известная заранее механическая составляющая цели" in t or "известный заранее механический компонент цели" in t


def test_release_number_comes_from_manifest_not_literal(report):
    rel = itog.release(Src(ROOT))
    assert set(re.findall(r"текущий FIX R(\d+)", report)) == {str(rel)}
    mod = Path(otchet.__file__).parent
    for p in mod.glob("*.py"):
        if p.name in ("known.py", "known_root.py"):
            continue
        assert not re.findall(r"(?:текущий|выпуск) FIX R\d+", p.read_text(encoding="utf-8")), p.name
    bad = itog.release_mutant(report)
    assert bad != report and itog.check_text(bad) and not itog.release_check(report)


def test_plan_and_agents_are_read_from_files(report):
    plan = (G / "OTD/PLAN.md").read_text(encoding="utf-8").strip("\n")
    assert plan in report
    ag = list(csv.DictReader(open(G / "OTD/AGENTY.csv", encoding="utf-8")))
    assert {"8c", "8d"} <= {r["волна"] for r in ag}
    sec = "\n".join(section(report, "Задачи агентов и время"))
    for r in ag:
        assert r["лист"] in sec, r["лист"]
    assert f"листов: {len(ag)}" in sec


@pytest.mark.parametrize("tail", ["Шок 2020 — отложенная выборка.", "Шок 2020 проверен отложенной проверкой.", "2020: отложенного теста нет, но отложенная проверка есть."])
def test_deferred_wording_about_2020_is_caught(report, tail):
    assert itog.check_text(report) == []
    assert any("2020" in b for b in itog.check_text(report + "\n" + tail + "\n"))


def test_report_has_no_deferred_word_about_2020(report):
    for ln in report.split("\n"):
        if "2020" in ln and re.search(r"отложенн", ln, re.I):
            assert re.search(r"не\s+отложенн", ln, re.I), ln[:80]


def test_k1_mutants_are_caught_and_honest_text_is_clean(report):
    assert itog.check_text(report) == []
    muts = r11chk.mutants_k1(report)
    assert len(muts) == 4
    for what, m in muts:
        assert m != report and itog.check_text(m), what


def test_status_line_k1s_is_from_registry_and_bitwise_claim_is_checked_by_generator(report, tmp_path):
    assert "K1s ждёт независимой проверки" in report or "K1s: объектов в реестре" in report
    rows = [{"объект": "T4K1SH1.K1.dev_h1.parquet", "вердикт": "воспроизведено"}, {"объект": "T4K1SH1.K1.dev_h1.parquet", "вердикт": "не воспроизведено"}]
    assert "иной вердикт: 1" in r11.k1s_status(rows) and "ждёт" in r11.k1s_status([])
    old = [r for r in r11.reg_rows(Src(ROOT)) if r["объект"] == "T4K1H1.K1.dev_h1.parquet"]
    assert old and old[-1]["вердикт"] == "воспроизведено"
    # реальный путь: ряды совпадают -> утверждение напечатано; копии рядов с подменой значения -> не печатается
    reg = r11.reg_rows(Src(ROOT))
    same = r11k1.series_h1(Src(ROOT), reg)
    if same is None:
        pytest.skip("рядов K1/K1s h1 в data/regen нет")
    assert same in report
    import pandas as pd
    root = tmp_path / "root"
    (root / "data/regen/gl3v/T4").mkdir(parents=True)
    for _, o, n in r11k1.SER_PAIRS:
        for f in (o, n):
            shutil.copy(SER / f, root / "data/regen/gl3v/T4" / f)
    rows2 = [{"объект": o, "вердикт": "воспроизведено", "sha256": hashlib.sha256((root / "data/regen/gl3v/T4" / o).read_bytes()).hexdigest()} for _, o, _n in r11k1.SER_PAIRS]
    assert r11k1.series_h1(Src(root), rows2) == same
    dev_new = root / "data/regen/gl3v/T4" / r11k1.SER_PAIRS[0][2]
    df = pd.read_parquet(dev_new)
    df.loc[df.index[0], "lnf"] = df.loc[df.index[0], "lnf"] + 1e-12  # сдвиг в последнем знаке ряда K1s
    df.to_parquet(dev_new)
    assert r11k1.series_h1(Src(root), rows2) is None
    # ряд K1 не проверен (нет строки «воспроизведено» с тем же sha) -> утверждения нет
    assert r11k1.series_h1(Src(ROOT), [r for r in reg if r["объект"] != "T4K1H1.K1.dev_h1.parquet"]) is None
    bad_sha = [dict(r, sha256="0" * 64) if r["объект"] == "T4K1H1.K1.dev_h1.parquet" else r for r in reg]
    assert r11k1.series_h1(Src(ROOT), bad_sha) is None
