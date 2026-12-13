"""T3C10: отчёты. `--check` только читает и сверяет с пересборкой; подменённое число ловится; N по своим строкам (№ 178/215); R2-флаги и геометрическое среднее на известных ответах."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t3c10 import report as R, spec as S
from tests.gl3v_t3c10_helpers import caught, mutant

pytestmark = pytest.mark.skipif(not S.DECISIONS.exists(), reason="решения цикла C10 ещё не записаны")


@pytest.fixture()
def tmp_paths(tmp_path, monkeypatch):
    new = {k: tmp_path / p.name for k, p in R.PATH.items()}
    for k in new:
        new[k].write_text(R.PATH[k].read_text())
    monkeypatch.setattr(R, "PATH", new)
    return new


def test_real_reports_equal_rebuild_and_check_is_read_only():
    before = {k: (p.read_bytes(), p.stat().st_mtime_ns) for k, p in R.PATH.items()}
    assert R.main(["--check", "dev"]) == 0 and R.main(["--check", "full"]) == 0
    assert before == {k: (p.read_bytes(), p.stat().st_mtime_ns) for k, p in R.PATH.items()}


def test_substituted_number_and_flipped_word_caught(tmp_paths):
    p = tmp_paths["dev"]
    txt = p.read_text()
    assert R.check("dev") == 0
    p.write_text(txt.replace("+0.789 %", "+1.089 %", 1))
    assert R.check("dev") == 1
    p.write_text(txt.replace("не принята R2", "принята R2", 1))
    assert R.check("dev") == 1


def test_mutation_check_that_writes_caught(tmp_paths):
    m = mutant("report", ("    ok = PATH[scope].exists() and", "    PATH[scope].write_text(build(scope))\n    ok = PATH[scope].exists() and"), tag="chkw")
    m.PATH = tmp_paths
    p = tmp_paths["dev"]
    p.write_text(p.read_text() + "посторонняя строка\n")
    before = p.read_text()

    def check(mod):
        mod.check("dev")
        assert p.read_text() == before, "--check изменил файл"

    assert not caught(check, R) and caught(check, m)


def test_unknown_flag_refuses_without_write(tmp_paths):
    before = {k: p.read_text() for k, p in tmp_paths.items()}
    assert R.main(["--help"]) == 2 and R.main(["--chek", "dev"]) == 2 and R.main(["--write"]) == 2 and R.main([]) == 2
    assert before == {k: p.read_text() for k, p in tmp_paths.items()}


def test_n_counts_own_decided_rows_and_ignores_later_registrations(monkeypatch):
    base = R.counts()
    real = reestr.read
    extra = [{"kind": "reg", "id": "T3c10.S2", "h": "1"}, {"kind": "reg", "id": "T3c10.TR.full", "h": "1"}, {"kind": "reg", "id": "T3c10.S2.KL1", "h": "1"}]
    monkeypatch.setattr(reestr, "read", lambda *a, **k: real(*a, **k) + extra)
    assert R.counts() == base == 1 + sum(1 + len(S.CALS) for _ in R.decided())


def test_n_refuses_when_own_row_missing(monkeypatch):
    real = reestr.read
    monkeypatch.setattr(reestr, "read", lambda *a, **k: [r for r in real(*a, **k) if r["id"] != "T3c10.TR.KL1"])
    with pytest.raises(AssertionError):
        R.counts()


def test_r2_flags_known_answer_and_boundary():
    m = {"gain_pct": 1.0, "years_better": 3, "worst_year_pct": -5.0, "tickers_better": 10, "dm_nw_p1": 0.0999, "seeds_all_better": True}
    assert all(ok for _, _, ok in R.r2_flags(m))
    for k, v in (("gain_pct", 0.999), ("years_better", 2), ("worst_year_pct", -5.01), ("tickers_better", 9), ("dm_nw_p1", 0.10), ("seeds_all_better", False)):
        assert not all(ok for _, _, ok in R.r2_flags(m | {k: v})), k


def test_geometric_mean_known_answer():
    d = pd.date_range("2020-01-01", periods=3)
    a = pd.DataFrame({"date": d, "ticker": "A", "rv": 1.0, "f": [1.0, 4.0, 9.0]})
    b = a.assign(f=[4.0, 1.0, 1.0])
    g = R.geo_frames([a, b])
    assert np.allclose(g["f"].to_numpy(), [2.0, 2.0, 3.0]) and list(g.columns) == ["date", "ticker", "rv", "f"]


def test_stopped_state_after_failed_s_step():
    rows = {r["id"]: R.state_of(r) for r in R.chain.status()}
    if any(d["id"] != "TR" and not d["accepted"] for d in R.decided()):
        assert all(v == "после остановки (50)" for k, v in rows.items() if k not in {d["id"] for d in R.decided()})
