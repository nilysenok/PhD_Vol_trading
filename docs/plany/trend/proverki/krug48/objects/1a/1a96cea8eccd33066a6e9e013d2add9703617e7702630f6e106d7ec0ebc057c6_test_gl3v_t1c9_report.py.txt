"""T1 цикл 9: отчёты C9_DEV.md, C9_FULL.md — `--write` / `--check` по снимку таблиц, живой реестр не читается, неизвестный флаг без записи, подмена числа ловится."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1c9 import c9_report as R, c9_spec as S, c9_text as TX


def _setup(tmp, monkeypatch, full: bool = False, harc: bool = False) -> None:
    monkeypatch.setattr(S, "DOCS", tmp)
    monkeypatch.setattr(S, "card_sha", lambda: "c" * 64)
    monkeypatch.setattr(S, "code_sha", lambda: "k" * 64)
    I = dict(M17_KL0=0.5363, years_better=2, dm_p1=0.3, M17_CL=0.5354, M17_CM=0.5300, ctrl_min=0.47, ctrl_median=0.50, ctrl_max=0.55, p_perm=0.57, abl_ok=True, accepted=False)
    rows = [{"variant": "I1", "M17": 0.5097, "rel_pct": 4.97} | I, {"variant": "I2", "M17": 0.5200, "rel_pct": 3.0} | I | {"abl_ok": False},
            {"variant": "CL", "M17": 0.5354, "M17_KL0": 0.5363, "rel_pct": 0.16, "years_better": 1, "dm_p1": 0.46},
            {"variant": "CM-I1", "M17": 0.5300, "M17_KL0": 0.5363, "rel_pct": 1.2, "years_better": 2, "dm_p1": 0.4},
            {"variant": "CM-I2", "M17": 0.5310, "M17_KL0": 0.5363, "rel_pct": 1.0, "years_better": 2, "dm_p1": 0.4}]
    pd.DataFrame(rows).to_csv(tmp / "dev_variants.csv", index=False)
    pd.DataFrame([{"variant": v, "draw": j, "lag": 300 + j, "M17": 0.5 + 0.01 * j} for v in S.VARIANTS for j in range(20)]).to_csv(tmp / "dev_draws.csv", index=False)
    pd.DataFrame([{"step": y, "n_train": 1000 * (y - 2015), "b0": 0.4, "b1": 0.3, "b2": 0.1, "b3": 0.0, "sum_dwm": 0.8} for y in range(2017, 2022)]).to_csv(tmp / "dev_coef.csv", index=False)
    yrs = [{"variant": v, "year": y, "M17": 0.3 + 0.1 * (y - 2017), "M17_B0": 0.31 + 0.1 * (y - 2017)} for v in ("I1", "I2", "CL", "CM-I1", "CM-I2") for y in range(2017, 2022)]
    pd.DataFrame(yrs).to_csv(tmp / "dev_years.csv", index=False)
    pd.DataFrame([{"variant": v, "n": 21000, "corr_e": 0.9, "mean_e_B0": -0.2, "mean_e": -0.1, "mean_delta": 0.1} for v in S.VARIANTS]).to_csv(tmp / "dev_corr.csv", index=False)
    pd.DataFrame([{"variant": v, "year": y, "mean_delta": 0.1 * y % 1, "mean_e": 0.0, "mean_e_B0": 0.0} for v in S.VARIANTS for y in range(2017, 2022)]).to_csv(tmp / "dev_delta.csv", index=False)
    (tmp / "decision.json").write_text(json.dumps({"selected": None, "accepted": [], "n_dates_grid": 1909, "seed": S.SEED}))
    if full:
        pd.DataFrame([{"variant": "I1", "M17": 0.8000, "M17_KL0": 0.9137, "rel_pct": 12.4, "M17_no2022": 0.70, "M17_B0_no2022": 0.80},
                      {"variant": "CL", "M17": 0.9100, "M17_KL0": 0.9137, "rel_pct": 0.4, "M17_no2022": 0.8, "M17_B0_no2022": 0.80}]).to_csv(tmp / "full_variants.csv", index=False)
        pd.DataFrame([{"variant": v, "year": y, "M17": 0.5 + 0.1 * (y - 2017), "M17_B0": 0.6} for v in ("I1", "CL") for y in range(2017, 2026)]).to_csv(tmp / "full_years.csv", index=False)
        pd.DataFrame({"variant": ["I1"] * 2, "ticker": ["X", "Y"], "qlike": [0.4, 0.6], "qlike_B0": [0.5, 0.5]}).to_csv(tmp / "full_tick.csv", index=False)
    if harc:
        pd.DataFrame([{"variant": "KL1", "M17": 0.5, "M17_KL0": 0.529, "rel_pct": 5.5, "years_better": 3, "dm_p1": 0.05, "accepted": True}]).to_csv(tmp / "harc_dev.csv", index=False)
        (tmp / "harc_decision.json").write_text(json.dumps({"selected": "KL1"}))
        pd.DataFrame([{"variant": "KL1", "M17": 0.7234, "M17_KL0": 0.9100, "rel_pct": 20.5, "M17_no2022": 0.6, "M17_B0_no2022": 0.8}]).to_csv(tmp / "harc_full.csv", index=False)
        pd.DataFrame([{"variant": "KL1", "year": y, "M17": 0.5, "M17_B0": 0.6} for y in range(2017, 2026)]).to_csv(tmp / "harc_years.csv", index=False)


def test_unknown_flag_refused_without_write(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    before = {p.name for p in tmp_path.iterdir()}
    assert R.main(["--help"]) == 2 and R.main(["--chek"]) == 2 and R.main([]) == 2 and R.main(["--write", "--check"]) == 2
    assert {p.name for p in tmp_path.iterdir()} == before


def test_check_reads_only_never_touches_registry_and_catches_substituted_number(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, full=True, harc=True)
    monkeypatch.setattr(reestr, "read", lambda *a, **k: (_ for _ in ()).throw(AssertionError("проверка читает живой реестр")))
    assert R.main(["--write"]) == 0 and (tmp_path / "C9_FULL.md").exists()
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert R.main(["--check"]) == 0
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    for name, old in (("C9_DEV.md", "0.5097"), ("C9_FULL.md", "0.8000"), ("C9_FULL.md", "0.7234")):
        f = tmp_path / name
        txt = f.read_text(encoding="utf-8")
        assert old in txt
        f.write_text(txt.replace(old, "0.4000"), encoding="utf-8")
        assert R.main(["--check"]) == 1
        f.write_text(txt, encoding="utf-8")
    assert R.main(["--check"]) == 0


def test_check_without_any_table_is_not_ok(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "DOCS", tmp_path)
    assert R.main(["--check"]) == 1


def test_full_report_marks_goal_split_and_harc_is_outside_the_goal(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, full=True, harc=True)
    t = TX.full_text()
    assert "| достигнута (" in t and "просмотр" in t and "1 из 17" in t and "вклад уровня" in t and "вклад модели" in t and "без 2022" in t
    assert "не в зачёт цели HAR-J" in t and "HAR-C (отдельно" in t and "**KL1**" in t
    v = pd.read_csv(tmp_path / "full_variants.csv")
    v.loc[v["variant"] == "I1", "M17"] = 0.95
    v.to_csv(tmp_path / "full_variants.csv", index=False)
    assert "| не достигнута (" in TX.full_text()


def test_harc_with_kl0_selected_has_single_row_and_year_table_without_duplicate(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, harc=True)
    (tmp_path / "harc_decision.json").write_text(json.dumps({"selected": "KL0"}))
    h = pd.read_csv(tmp_path / "harc_full.csv").assign(variant="KL0", M17=0.9100)
    h.to_csv(tmp_path / "harc_full.csv", index=False)
    pd.read_csv(tmp_path / "harc_years.csv").assign(variant="KL0").to_csv(tmp_path / "harc_years.csv", index=False)
    t = TX.full_text()
    assert t.count("| HAR-C, ") == 1 and t.count("| HAR-C КЛ0 |") == 1  # одна строка ряда и одна строка по годам; KL0 второй строкой не повторяется
    assert "| KL0 |" not in t


def test_dev_report_lists_failed_conditions_contributions_and_error_correlation(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    t = TX.dev_text()
    assert "(1б) лет лучше ≥ 3" in t and "(5) лучше I1" in t and "корреляция e с e_B0" in t and "Вклад уровня" in t and "сумма" in t
    assert "выбран **ничего**" in t and "HAR-C" not in t


def test_no_full_file_without_full_tables(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    assert list(R.outputs()) == [tmp_path / "C9_DEV.md"]
    _setup(tmp_path, monkeypatch, harc=True)
    assert "Full для вариантов HAR-J не считался" in TX.full_text() and set(R.outputs()) == {tmp_path / "C9_DEV.md", tmp_path / "C9_FULL.md"}
