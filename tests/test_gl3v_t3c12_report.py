"""T3C12: отчёты из рядов и решений; `--check` только читает; подменённое число и перевёрнутый вердикт ловятся; неизвестный флаг — rc 2 без записи.
Известный ответ условий R2 и вердикта — на синтетических решениях; реальные решения читаются только на чтение, отчёты пишутся во временный каталог."""
from __future__ import annotations

import os

import pytest

from models_v2.gl3v.t3c12 import chain, report as R

M = {"gain_pct": 1.5, "years_better": 4, "worst_year_pct": -5.0, "tickers_better": 10, "dm_nw_p1": 0.0999, "seeds_all_better": True}


def test_r2_flags_known_answer_boundaries_included():
    assert all(ok for _, _, ok in R.r2_flags(M)), "граница худшего года −5,0 % включена; 10 бумаг; p 0,0999"
    for key, bad in (("gain_pct", 0.999), ("years_better", 2), ("worst_year_pct", -5.01), ("tickers_better", 9), ("dm_nw_p1", 0.10), ("seeds_all_better", False)):
        flags = R.r2_flags({**M, key: bad})
        assert sum(not ok for _, _, ok in flags) == 1, key


def test_verdict_names_failed_conditions_and_accepted():
    assert R.verdict({"accepted": True, "r2": M}) == "принята"
    v = R.verdict({"accepted": False, "r2": {**M, "gain_pct": 0.4}})
    assert v.startswith("не принята R2") and "(а)" in v and "(в)" not in v


def test_unknown_flag_and_help_write_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "PATH", {"dev": tmp_path / "C12_DEV.md", "full": tmp_path / "C12_FULL.md"})
    assert R.main(["--chek", "dev"]) == 2 and R.main(["--help"]) == 2 and R.main(["--write"]) == 2
    assert not list(tmp_path.iterdir())
    assert R.main(["--check", "dev"]) == 1, "нет файла — не совпадение"


@pytest.mark.skipif(not chain.load(), reason="решений C12 ещё нет")
def test_check_passes_on_fresh_build_does_not_write_and_catches_substitution(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "PATH", {"dev": tmp_path / "C12_DEV.md", "full": tmp_path / "C12_FULL.md"})
    for sc in ("dev", "full"):
        R.PATH[sc].write_text(R.build(sc))
        mt = os.stat(R.PATH[sc]).st_mtime_ns
        assert R.main(["--check", sc]) == 0 and os.stat(R.PATH[sc]).st_mtime_ns == mt
    txt = R.build("dev")
    k = R.decided()[0]
    assert f"| {k} |" in txt
    R.PATH["dev"].write_text(txt.replace("**не принята R2", "**принята R2", 1) if "**не принята R2" in txt else txt.replace("**принята", "**не принята R2", 1))
    assert R.main(["--check", "dev"]) == 1


@pytest.mark.skipif(not chain.load(), reason="решений C12 ещё нет")
def test_every_verdict_matches_decision_flags_and_code_sha_from_series_meta():
    for k in R.decided():
        d = chain.dec(k)
        assert d["accepted"] == all(ok for _, _, ok in R.r2_flags(d["r2"])), f"{k}: вердикт не выводится из условий R2"
    assert R.counts() == len(R.own_ids())
    sh = R.code_shas()
    assert sh == "—" or len(sh.split(", ")[0]) == 12
