"""T1 цикл 8: отчёт — `--check` ничего не пишет, подмена числа ловится, неизвестный флаг — отказ; анализ КЛ1 сверен с закрытой таблицей KAL."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.t1c8 import c8_analiz as A, c8_report as R, c8_spec as S


def test_unknown_flag_refused():
    assert R.main(["--help"]) == 2 and R.main([]) == 2 and A.main(["--chek"]) == 2


def _setup(tmp_path, monkeypatch, full: bool):
    monkeypatch.setattr(S, "DOCS", tmp_path)
    row = lambda v, m, rel: {"variant": v, "M17": m, "M17_KL0": 0.54, "rel_pct": rel, "years_better": 2, "dm_p1": 0.3, "M17_CL": 0.535, "ctrl_min": 0.55,  # noqa: E731
                             "ctrl_median": 0.56, "ctrl_max": 0.57, "p_perm": 0.05, "abl_ok": True, "accepted": False, "M17_no2022": 0.5, "M17_B0_no2022": 0.55}
    pd.DataFrame([row("A1", 0.50, 6.0), row("CL", 0.535, 0.2)]).to_csv(tmp_path / "dev_variants.csv", index=False)
    pd.DataFrame({"variant": ["A1"] * 2, "draw": [0, 1], "lag": [300, 400], "M17": [0.7, 0.7]}).to_csv(tmp_path / "dev_draws.csv", index=False)
    pd.DataFrame({"variant": ["B0", "B0"], "step": [2017, 2018], "b0": [0.1, 0.1], "b1": [0.1, 0.1], "b2": [0.2, 0.2]}).to_csv(tmp_path / "dev_coef.csv", index=False)
    yrs = [{"variant": v, "year": y, "M17": 0.5, "M17_B0": 0.6} for v in ("A1", "CL") for y in (2017, 2018)]
    pd.DataFrame(yrs).to_csv(tmp_path / "dev_years.csv", index=False)
    (tmp_path / "decision.json").write_text('{"selected": null, "accepted": [], "seed": 1, "n_dates_grid": 5}')
    if full:
        pd.DataFrame([row("A1", 0.80, 12.0), row("CL", 0.85, 1.0)]).to_csv(tmp_path / "full_variants.csv", index=False)
        pd.DataFrame(yrs).to_csv(tmp_path / "full_years.csv", index=False)
        pd.DataFrame({"variant": ["A1"] * 2, "ticker": ["X", "Y"], "qlike": [0.4, 0.6], "qlike_B0": [0.5, 0.5]}).to_csv(tmp_path / "full_tick.csv", index=False)


def test_check_reads_only_and_catches_substituted_number(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, full=True)
    assert R.main(["--write"]) == 0 and (tmp_path / "C8_FULL.md").exists()
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert R.main(["--check"]) == 0
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    for name, old in (("C8_DEV.md", "0.5000"), ("C8_FULL.md", "0.8000")):
        f = tmp_path / name
        txt = f.read_text(encoding="utf-8")
        assert old in txt
        f.write_text(txt.replace(old, "0.4000"), encoding="utf-8")
        assert R.main(["--check"]) == 1
        f.write_text(txt, encoding="utf-8")
    assert R.main(["--check"]) == 0


def test_full_report_marks_goal_and_split_of_level_and_model(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, full=True)
    t = R.full_text()
    assert "| достигнута (" in t and "просмотр" in t and "1 из 17" in t  # 0,80 ≤ 0,900; одна бумага из двух лучше B0
    assert "вклад уровня" in t and "вклад модели" in t and "без 2022" in t
    v = pd.read_csv(tmp_path / "full_variants.csv")
    v.loc[v["variant"] == "A1", "M17"] = 0.95
    v.to_csv(tmp_path / "full_variants.csv", index=False)
    assert "| не достигнута (" in R.full_text()  # 0,95 > 0,900


def test_no_full_file_means_dev_report_only(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, full=False)
    assert list(R.outputs()) == [tmp_path / "C8_DEV.md"]


def test_analiz_dev_numbers_equal_closed_kal_table():
    """КЛ1 dev в анализе = `KAL_DEV.csv` (закрытая таблица): М17 КЛ0 и КЛ1."""
    cuts = pd.read_csv(S.DOCS / "analiz_cuts.csv").set_index("cut")
    kal = pd.read_csv(S.ROOT / "docs/otchety/gl3v/KAL/KAL_DEV.csv")
    k = kal[(kal["model"] == "HARJ") & (kal["h"] == 22) & (kal["variant"] == "KL1")].iloc[0]
    assert abs(cuts.loc["dev", "M17_KL1"] - k["M17"]) < 1e-6 and abs(cuts.loc["dev", "M17_KL0"] - k["M17_KL0"]) < 1e-6


def test_analiz_check_matches_files_and_oracle_is_a_lower_bound():
    assert A.main(["--check"]) == 0
    c = pd.read_csv(S.DOCS / "analiz_cuts.csv")
    assert (c["M17_oracle"] <= c["M17_KL0"] + 1e-12).all() and (c["M17_oracle"] <= c["M17_KL1"] + 1e-12).all()  # c года = оптимальный множитель QLIKE
