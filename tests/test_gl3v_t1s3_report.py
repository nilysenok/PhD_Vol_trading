"""T1S3 (G8): генератор отчётов — `--check` совпадает и ничего не пишет; подменённое число ловится; ссылки файл:строка совпадают с кодом; «нужен» = (42) не выполнено; Z ≡ S1 по сохранённым рядам."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.stat import series as SS
from models_v2.gl3v.t1s3 import s3_report as RP, s3_spec as S, s3_specdoc as SD, s3_tables as TB

NEED = ("decision.json", "timing.json", "inputs.json", "spec_refs.json", "s3_dev_variants.csv", "s3_full_rows.csv", "s3_full_years.csv", "s3_full_ticks.csv") + RP.OUTS


@pytest.fixture
def tmp_docs(tmp_path, monkeypatch):
    for n in NEED:
        shutil.copy(S.DOCS / n, tmp_path / n)
    monkeypatch.setattr(S, "DOCS", tmp_path)
    monkeypatch.setattr(SD, "REFS", tmp_path / "spec_refs.json")
    return tmp_path


def test_check_ok_and_writes_nothing():
    before = {n: (S.DOCS / n).stat().st_mtime_ns for n in NEED}
    assert RP.main(["--check"]) == 0
    assert before == {n: (S.DOCS / n).stat().st_mtime_ns for n in NEED}


def test_unknown_flag_refused(capsys):
    assert RP.main(["--chek"]) == 2 and RP.main([]) == 2


def test_substituted_number_in_report_is_caught(tmp_docs):
    p = tmp_docs / "S3_DEV.md"
    p.write_text(p.read_text(encoding="utf-8").replace("5.32", "0.32", 1), encoding="utf-8")
    assert RP.main(["--check"]) == 1


def test_substituted_number_in_decision_is_caught_by_report_mismatch(tmp_docs):
    """Подмена числа в источнике (decision.json) при нетронутых отчётах: пересчёт расходится с файлами."""
    d = json.loads((tmp_docs / "decision.json").read_text(encoding="utf-8"))
    next(s for s in d["h1"]["steps"] if s["cand"] == "Aw")["loss_pct"] = 0.1
    (tmp_docs / "decision.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    assert RP.main(["--check"]) == 1


def test_component_needed_is_not_passed_and_sign_convention():
    T = RP.load()
    rows = {r[0]: r for r in RP.components(T)}
    ok = {s["cand"]: s["passed"] for s in T["dec"]["steps"]}
    assert rows["недельный член ln RV_w"][3] is ok["Aw"] or rows["недельный член ln RV_w"][3] == ok["Aw"]
    assert rows["недельный член ln RV_w"][1] > 0 and not ok["Aw"]  # убрали нужный компонент: потеря > 0 и правило не выполнено
    md = RP.dev_md(T)
    line = next(x for x in md.splitlines() if x.startswith("| недельный член ln RV_w"))
    assert "| да |" in line  # «нужен ли» = да


def test_spec_refs_point_to_the_defining_lines():
    refs = json.loads(SD.REFS.read_text(encoding="utf-8"))["lines"]
    assert refs == SD.find_lines()
    for k, ref in refs.items():
        path, line = ref.rsplit(":", 1)
        assert SD.LINES[k][1] in (S.ROOT / path).read_text(encoding="utf-8").splitlines()[int(line) - 1], k


def test_recommended_numbers_in_spec_min_come_from_decision():
    T = RP.load()
    rec = T["dec"]["recommended"]
    text = SD.spec_md(T)
    assert f"{rec['m17_simple']:.4f}" in text and f"{rec['loss_pct']:.2f} %" in text and "сильнейшая" in text.lower()


def test_combination_of_all_passed_equals_s1_series_bitwise():
    """Z = «без скачков + общий свободный член» совпадает с S1 из FIX побитно (вложение на реальных рядах); сверка с рядом, записанным листом."""
    z = [s for s in json.loads((S.DOCS / "decision.json").read_text(encoding="utf-8"))["h1"]["steps"] if s["cand"].startswith("Z.")]
    if not z:
        pytest.skip("сочетание не собиралось")
    mine = pd.read_parquet(S.series_path(z[0]["cand"], z[0]["selected_kl"], "dev"))
    s1 = TB.frames_of(S.S1_ID)[0]
    mine["date"] = pd.to_datetime(mine["date"])
    m = mine.merge(s1[["date", "ticker", "f"]], on=["date", "ticker"], suffixes=("", "_s1"))
    assert len(m) == len(s1) == len(mine) and np.array_equal(m["f"].to_numpy(), m["f_s1"].to_numpy())
    assert SS is not None
