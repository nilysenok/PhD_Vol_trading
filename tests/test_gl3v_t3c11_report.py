"""T3C11: отчёты из рядов и решений; `--check` только читает; подменённое число и перевёрнутый вердикт ловятся; запрещённые формы и неизвестный флаг — rc 2 без записи.
Читаются реальные решения и ряды (только чтение); отчёты пишутся во временный каталог."""
from __future__ import annotations

import os

import pytest

from models_v2.gl3v.t3c11 import chain, report as R

pytestmark = pytest.mark.skipif(not chain.load(), reason="решений C11 ещё нет")


@pytest.fixture()
def tmp_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "PATH", {"dev": tmp_path / "C11_DEV.md", "full": tmp_path / "C11_FULL.md"})
    return R.PATH


def test_check_passes_on_fresh_build_and_does_not_write(tmp_paths):
    for sc in ("dev", "full"):
        tmp_paths[sc].write_text(R.build(sc))
        mt = os.stat(tmp_paths[sc]).st_mtime_ns
        assert R.main(["--check", sc]) == 0 and os.stat(tmp_paths[sc]).st_mtime_ns == mt


def test_check_catches_substituted_number_and_flipped_verdict(tmp_paths):
    txt = R.build("dev")
    assert "| M22 |" in txt and "**не принята R2" in txt
    tmp_paths["dev"].write_text(txt.replace("0.178", "0.078", 1))
    assert R.main(["--check", "dev"]) == 1
    tmp_paths["dev"].write_text(txt.replace("**не принята R2", "**принята R2", 1))
    assert R.main(["--check", "dev"]) == 1


def test_missing_file_is_not_a_match_and_unknown_flag_writes_nothing(tmp_paths):
    assert R.main(["--check", "dev"]) == 1
    assert R.main(["--chek", "dev"]) == 2 and R.main(["--help"]) == 2 and not tmp_paths["dev"].exists()


def test_n_counts_only_own_decided_rows_and_code_sha_comes_from_series_meta():
    n = R.counts()
    ks = R.decided()
    want = sum(1 + len(R.S.CALS[R.S.STAGES[k][0]]) for k in ks) + len({R.S.STAGES[k][0] for k in ks})
    assert n == want
    assert R.code_shas() != "—" and len(R.code_shas().split(", ")[0]) == 12


def test_every_verdict_matches_decision_flags():
    for k in R.decided():
        d = chain.dec(k)
        assert d["accepted"] == all(ok for _, _, ok in R.r2_flags(d["r2"])), f"{k}: вердикт не выводится из условий R2"
