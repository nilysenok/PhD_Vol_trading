"""T2S3: вложение — «без упрощения» (глубина 8, ES 764, переобучение каждый год, три зерна) равно `T2-FULL_h1_s{42,43,44}` побитно; мутанты отличаются; отчёт; N по своим строкам."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s3 import report, spec as S
from models_v2.gl3v.t2s4 import calc


@pytest.fixture(scope="module")
def cx():
    return calc.make_ctx(1)


def _ref(seed: int, year: int) -> pd.DataFrame:
    d = pd.read_parquet(S.BASE_FILES[S.SEEDS.index(seed)])
    return d[d["step"] == year].sort_values(["date", "ticker"], ignore_index=True)


def _got(cx, cfg, seed, year) -> pd.DataFrame:
    return calc.series(cx, cfg, seed, (year,))[0].sort_values(["date", "ticker"], ignore_index=True)


@pytest.mark.parametrize("seed", S.SEEDS)
def test_base_cfg_equals_recorded_t2_full_bitwise(cx, seed):
    ref, got = _ref(seed, 2021), _got(cx, S.BASE_CFG, seed, 2021)
    assert len(got) == len(ref) and np.array_equal(got["F"].to_numpy(), ref["F"].to_numpy()) and np.array_equal(got["trees"].to_numpy(), ref["trees"].to_numpy())


def test_s1_is_seed_42_of_base_bitwise(cx):
    assert np.array_equal(_got(cx, S.seed_cfg(S.BASE_CFG), 42, 2021)["F"].to_numpy(), _ref(42, 2021)["F"].to_numpy())


def test_mutants_depth_trees_refit_differ_from_base(cx):
    ref = _ref(42, 2022)  # 2022 — второй год окна якоря 2021
    for mut in (S.cfg_of("D6"), S.cfg_of("D4"), S.cfg_of("D3"), S.cfg_of("G120"), S.cfg_of("R2"), replace(S.BASE_CFG, cap=60)):  # потолок ниже числа деревьев ES (≈ 100–200)
        assert not np.array_equal(_got(cx, mut, 42, 2022)["F"].to_numpy(), ref["F"].to_numpy())


def test_g120_meta_has_exactly_120_trees_everywhere(cx):
    """У G120 нет ES: число деревьев каждой модели ровно 120 (мутант «ES осталась» дал бы 110–207, как у базы)."""
    df, inf = calc.series(cx, S.cfg_of("G120"), 42, (2017, 2021))
    assert set(df["trees"]) == {120} and [x["trees"] for x in inf] == [120, 120]
    base = calc.series(cx, S.BASE_CFG, 42, (2017, 2021))[0]
    assert set(base["trees"]) != {120}


def test_depth_changes_leaves_and_respects_two_pow_depth(cx):
    for k, d in (("D6", 6), ("D4", 4), ("D3", 3)):
        _, inf = calc.series(cx, S.cfg_of(k), 42, (2017,))
        assert 0 < inf[0]["leaves"] <= inf[0]["trees"] * 2 ** d


def test_check_catches_substituted_number_and_does_not_write(tmp_path, monkeypatch):
    p = tmp_path / "R.md"
    monkeypatch.setattr(report, "PATH", {"dev": p, "full": p})
    monkeypatch.setattr(report, "build", lambda scope: "М17 full 0.3751 при цели 0.390\n")
    assert report.check("dev") == 1 and not p.exists()
    p.write_text("М17 full 0.3751 при цели 0.390\n")
    assert report.check("dev") == 0
    p.write_text("М17 full 0.3851 при цели 0.390\n")
    assert report.check("dev") == 1 and p.read_text() == "М17 full 0.3851 при цели 0.390\n"
    for a in (["--help"], ["--chek", "dev"], ["--write"], ["--write", "x"]):
        assert report.main(a) == 2


def test_counts_use_only_own_cycle_rows(monkeypatch):
    rows = [{"id": "T2S3.D6", "kind": "reg"}, {"id": "T2S3.D6", "kind": "res"}, {"id": "T2S4.D3", "kind": "reg"}, {"id": "T2S2.K3", "kind": "reg"}]
    monkeypatch.setattr(reestr, "read", lambda *a, **k: rows)
    assert report.counts() == (1, 1)
