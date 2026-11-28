"""T1 цикл 7: отчёт — `--check` ничего не пишет, подмена числа ловится, неизвестный флаг отказ."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.t1c7 import c7_report as R, c7_spec as S


def test_unknown_flag_refused():
    assert R.main(["--help"]) == 2 and R.main([]) == 2


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "DOCS", tmp_path)
    v = pd.DataFrame([{"variant": "R1", "s": 1.0, "M17": 0.66, "M17_KL0": 0.54, "rel_pct": -22.0, "years_better": 0, "dm_p1": 0.9, "M17_CL": 0.535,
                       "ctrl_min": 0.69, "ctrl_median": 0.7, "ctrl_max": 0.71, "p_perm": 0.05, "accepted": False},
                      {"variant": "CL", "s": float("nan"), "M17": 0.535, "M17_KL0": 0.54, "rel_pct": 1.0}])
    v.to_csv(tmp_path / "dev_variants.csv", index=False)
    pd.DataFrame({"variant": ["R1"] * 2, "draw": [0, 1], "lag": [300, 400], "M17": [0.7, 0.7]}).to_csv(tmp_path / "dev_draws.csv", index=False)
    pd.DataFrame({"variant": ["B0", "R1"], "step": [2016, 2016], "sum": [0.2, 1.0]}).to_csv(tmp_path / "dev_coef.csv", index=False)
    (tmp_path / "decision.json").write_text('{"selected": null, "accepted": [], "seed": 1, "n_dates_grid": 5}')


def test_check_reads_only_and_catches_substituted_number(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    assert R.main(["--write"]) == 0
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert R.main(["--check"]) == 0
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    f = tmp_path / "C7_DEV.md"
    f.write_text(f.read_text(encoding="utf-8").replace("0.6600", "0.5000"), encoding="utf-8")
    assert R.main(["--check"]) == 1
