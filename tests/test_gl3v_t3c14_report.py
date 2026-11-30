"""T3C14: отчёты из рядов и решений; `--check` только читает; подменённое число и перевёрнутый вердикт ловятся; неизвестный флаг — rc 2 без записи; N — по своим строкам (№ 178/215).
Известный ответ условий R2 и вердикта — на синтетических решениях; реальные решения читаются только на чтение, отчёты пишутся во временный каталог."""
from __future__ import annotations

import os

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t3c14 import chain, report as R, spec as S
from tests.gl3v_t3c14_helpers import caught, mutant

M = {"gain_pct": 1.5, "years_better": 4, "worst_year_pct": -5.0, "tickers_better": 10, "dm_nw_p1": 0.0999, "seeds_all_better": True}


@pytest.fixture()
def tmp_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "PATH", {"dev": tmp_path / "C14_DEV.md", "full": tmp_path / "C14_FULL.md"})
    monkeypatch.setattr(S, "DECISIONS", tmp_path / "DEC.json")
    return tmp_path


def test_r2_flags_known_answer_boundaries_included():
    assert all(ok for _, _, ok in R.r2_flags(M)), "граница худшего года −5,0 % включена; 10 бумаг; p 0,0999"
    for key, bad in (("gain_pct", 0.999), ("years_better", 2), ("worst_year_pct", -5.01), ("tickers_better", 9), ("dm_nw_p1", 0.10), ("seeds_all_better", False)):
        assert sum(not ok for _, _, ok in R.r2_flags({**M, key: bad})) == 1, key


def test_mutation_threshold_a_moved_is_caught():
    m = mutant("report", ('m["gain_pct"] >= 1.0)', 'm["gain_pct"] >= 0.5)'), tag="thr")

    def chk(mod):
        assert not all(ok for _, _, ok in mod.r2_flags({**M, "gain_pct": 0.7}))

    assert not caught(chk, R) and caught(chk, m)


def test_verdict_names_failed_conditions_and_accepted():
    assert R.verdict({"accepted": True, "r2": M}) == "принята"
    v = R.verdict({"accepted": False, "r2": {**M, "gain_pct": 0.4}})
    assert v.startswith("не принята R2") and "(а)" in v and "(в)" not in v


def test_unknown_flag_and_help_write_nothing_and_missing_file_is_mismatch(tmp_paths):
    assert R.main(["--chek", "dev"]) == 2 and R.main(["--help"]) == 2 and R.main(["--write"]) == 2
    assert not [p for p in tmp_paths.iterdir()]
    assert R.main(["--check", "dev"]) == 1, "нет файла — не совпадение"


def test_no_decisions_dev_and_full_texts_state_it_and_check_does_not_write(tmp_paths):
    assert "Решений ступеней ещё нет." in R.build("dev") and "Принятых ступеней нет" in R.build("full")
    for sc in ("dev", "full"):
        assert R.main(["--write", sc]) == 0
        mt = os.stat(R.PATH[sc]).st_mtime_ns
        assert R.main(["--check", sc]) == 0 and os.stat(R.PATH[sc]).st_mtime_ns == mt
        R.PATH[sc].write_text(R.PATH[sc].read_text() + "подмена\n")
        assert R.main(["--check", sc]) == 1


def test_n_counts_only_own_rows_of_decided_stages_and_refuses_missing(monkeypatch, tmp_paths):
    rows = [{"id": i, "kind": "reg", "h": "1"} for i in ["T3c14.CARD", "T3c14.F23"] + [f"T3c14.F23.{v}" for v in S.CALS]]
    monkeypatch.setattr(reestr, "read", lambda *a, **k: rows + [{"id": "T3c15.X", "kind": "reg", "h": "1"}])
    monkeypatch.setattr(chain, "dec", lambda k: {"id": k} if k == "F23" else None)
    assert R.counts() == 1 + 1 + len(S.CALS), "строки чужих циклов и последующих регистраций в N не входят"
    monkeypatch.setattr(reestr, "read", lambda *a, **k: rows[:-1])
    with pytest.raises(AssertionError):
        R.counts()


@pytest.mark.skipif(not chain.load(), reason="решений C14 ещё нет")
def test_real_every_verdict_matches_flags_and_check_passes_on_fresh_build(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "PATH", {"dev": tmp_path / "C14_DEV.md", "full": tmp_path / "C14_FULL.md"})
    for k in R.decided():
        d = chain.dec(k)
        assert d["accepted"] == all(ok for _, _, ok in R.r2_flags(d["r2"])), f"{k}: вердикт не выводится из условий R2"
    for sc in ("dev", "full"):
        R.PATH[sc].write_text(R.build(sc))
        assert R.main(["--check", sc]) == 0
    txt = R.build("dev")
    R.PATH["dev"].write_text(txt.replace("**не принята R2", "**принята R2", 1) if "**не принята R2" in txt else txt.replace("**принята", "**не принята R2", 1))
    assert R.main(["--check", "dev"]) == 1
    assert R.counts() == len(R.own_ids()) and R.code_shas() == "—" or len(R.code_shas().split(", ")[0]) == 12
