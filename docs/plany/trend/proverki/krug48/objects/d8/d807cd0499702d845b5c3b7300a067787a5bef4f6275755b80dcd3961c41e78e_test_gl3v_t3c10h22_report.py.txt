"""T3C10H22: отчёты. `--check` только читает и сверяет с пересборкой; подменённое число ловится; N по своим строкам (№ 178/215); R2-флаги и геометрическое среднее на известных ответах."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t3c10h22 import report as R, spec as S
from tests.gl3v_t3c10h22_helpers import caught, mutant

need = pytest.mark.skipif(not S.DECISIONS.exists(), reason="решение цикла C10H22 ещё не записано")


@pytest.fixture()
def tmp_paths(tmp_path, monkeypatch):
    new = {k: tmp_path / p.name for k, p in R.PATH.items()}
    for k in new:
        new[k].write_text(R.PATH[k].read_text())
    monkeypatch.setattr(R, "PATH", new)
    return new


@need
def test_real_reports_equal_rebuild_and_check_is_read_only():
    before = {k: (p.read_bytes(), p.stat().st_mtime_ns) for k, p in R.PATH.items()}
    assert R.main(["--check", "dev"]) == 0 and R.main(["--check", "full"]) == 0
    assert before == {k: (p.read_bytes(), p.stat().st_mtime_ns) for k, p in R.PATH.items()}


@need
def test_substituted_number_and_flipped_word_caught(tmp_paths):
    p = tmp_paths["dev"]
    txt = p.read_text()
    assert R.check("dev") == 0
    num = re.search(r"\| ([+-]\d+\.\d{3}) % \|", txt)[1]
    p.write_text(txt.replace(num, "+9.999", 1))
    assert R.check("dev") == 1
    p.write_text(txt.replace("не принята R2", "принята R2", 1) if "не принята R2" in txt else txt.replace("| принята |", "| не принята R2: x |", 1))
    assert R.check("dev") == 1


@need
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


def test_unknown_flag_refuses_without_write(tmp_path, monkeypatch):
    new = {k: tmp_path / p.name for k, p in R.PATH.items()}
    for k in new:
        new[k].write_text("x")
    monkeypatch.setattr(R, "PATH", new)
    assert R.main(["--help"]) == 2 and R.main(["--chek", "dev"]) == 2 and R.main(["--write"]) == 2 and R.main([]) == 2
    assert all(p.read_text() == "x" for p in new.values())


@need
def test_counts_own_decided_rows_and_ignores_later_registrations(monkeypatch):
    base = R.counts()
    real = reestr.read
    extra = [{"kind": "reg", "id": "T3c10H22.Y1.full", "h": "22"}, {"kind": "reg", "id": "T3c10H22.Z9", "h": "22"}, {"kind": "reg", "id": "T3c10H22.Z9.KL1", "h": "22"}]
    monkeypatch.setattr(reestr, "read", lambda *a, **k: real(*a, **k) + extra)
    assert R.counts() == base == 2 + len(S.CALS)


@need
def test_counts_refuses_when_own_row_missing(monkeypatch):
    real = reestr.read
    monkeypatch.setattr(reestr, "read", lambda *a, **k: [r for r in real(*a, **k) if r["id"] != "T3c10H22.Y1.KL1"])
    with pytest.raises(AssertionError):
        R.counts()


def test_later_registrations_do_not_change_n_without_decision(monkeypatch, tmp_path):
    """Без решения свои строки — только карточка; чужие и поздние регистрации N не меняют."""
    monkeypatch.setattr(S, "DECISIONS", tmp_path / "none.json")
    real = reestr.read
    extra = [{"kind": "reg", "id": "T3c10H22.CARD", "h": "22"}, {"kind": "reg", "id": "T3c10H22.Y1.full", "h": "22"}]
    monkeypatch.setattr(reestr, "read", lambda *a, **k: extra)
    assert R.counts() == 1
    monkeypatch.setattr(reestr, "read", real)


def test_r2_flags_known_answer_and_boundary():
    m = {"gain_pct": 1.0, "years_better": 3, "worst_year_pct": -5.0, "tickers_better": 10, "dm_nw_p1": 0.0999, "seeds_all_better": True}
    assert all(ok for _, _, ok in R.r2_flags(m))
    for k, v in (("gain_pct", 0.999), ("years_better", 2), ("worst_year_pct", -5.01), ("tickers_better", 9), ("dm_nw_p1", 0.10), ("seeds_all_better", False)):
        assert not all(ok for _, _, ok in R.r2_flags(m | {k: v})), k


def test_r2_flags_agree_with_post_r2_pass():
    from models_v2.gl3v.t3 import post
    m = {"gain_pct": 1.2, "years_better": 3, "worst_year_pct": -2.0, "tickers_better": 12, "dm_nw_p1": 0.05, "seeds_all_better": True}
    for k, v in (("gain_pct", 0.5), ("years_better", 2), ("worst_year_pct", -6.0), ("tickers_better", 8), ("dm_nw_p1", 0.2), ("seeds_all_better", False)):
        assert all(ok for _, _, ok in R.r2_flags(m)) == post.r2_pass(m) and all(ok for _, _, ok in R.r2_flags(m | {k: v})) == post.r2_pass(m | {k: v})


def test_bias_rows_known_answer_sign_and_seed_average():
    """ln(RV/F): F = RV·e⁻¹ даёт +1, F = RV·e даёт −1; среднее по двум зёрнам; годы вне 2017–2021 не входят."""
    d = pd.to_datetime([f"{y}-03-01" for y in range(2017, 2023)])
    mk = lambda k: pd.DataFrame({"date": d, "ticker": "A", "rv": 1.0, "f": np.exp(k)})
    rows = R.bias_rows([mk(1.0), mk(1.0)], [mk(-1.0), mk(0.0)])
    assert rows == [[y, "-1.000", "+0.500"] for y in range(2017, 2022)]


def test_geometric_mean_known_answer():
    d = pd.date_range("2020-01-01", periods=3)
    a = pd.DataFrame({"date": d, "ticker": "A", "rv": 1.0, "f": [1.0, 4.0, 9.0]})
    b = a.assign(f=[4.0, 1.0, 1.0])
    g = R.geo_frames([a, b])
    assert np.allclose(g["f"].to_numpy(), [2.0, 2.0, 3.0]) and list(g.columns) == ["date", "ticker", "rv", "f"]
