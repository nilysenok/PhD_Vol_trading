"""T1S6 (G7): отчёты — генератор совпадает с файлами и ничего не пишет в `--check`; живой реестр и FIX генератор не читает (класс № 178/215); подмена числа и снятая строка ловятся;
неизвестный флаг — отказ без записи; S6_FULL.md только у принятой. Мутант «--check пишет» ловится. Входы — синтетические файлы во временном каталоге, плюс боевые, если уже есть."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from models_v2.gl3v.kal import render
from models_v2.gl3v.t1s6 import report as R, spec as S

STEP = {"cand": "Cjg", "h": 5, "selected_kl": "KL1", "params": 7, "slopes": 5, "features": 5, "jump": True, "het": "pool", "refits": 9, "n_rows": 21000, "m17_simple": 0.3750, "m17_exact": 0.3740,
        "loss_pct": 0.27, "upper90_pct": 0.61, "cond_a": True, "cond_b": True, "passed": True, "years_ok": 2, "n_years": 5, "tickers_ok": 9, "n_tickers": 17, "mtlr_diff": 0.01, "sum_diff": 0.02,
        "mtlr_share_pct": 50.0, "cjfe_m17_exact": 0.3742, "cjfe_loss_pct": 0.2, "cjfe_upper90_pct": 0.5, "cjfe_cond_a": True, "cjfe_cond_b": True, "cjfe_passed": True}
INP = {"exact_h5": {"series_id": "T1-FULL-FINAL", "m17_dev": 0.3740, "m17_full": 0.6354, "goal": 0.74}, "cjfe": {"cand": "Cjfe", "loss_pct": 0.05, "upper90_pct": 0.19, "params": 22, "m17_simple": 0.3742, "passed": True},
       "s4_p1": {"cand": "P1", "loss_pct": 1.46, "upper90_pct": 3.26, "params": 6, "m17_simple": 0.38, "passed": False}, "s2_p1": {"cand": "P1", "loss_pct": 1.62, "upper90_pct": 3.32, "params": 6, "m17_simple": 0.38, "passed": False}}


def make(d, accepted: bool) -> None:
    step = STEP | {"passed": accepted}
    dec = {"h5": {"step": step, "accepted": accepted, "perm": {"k": 3, "n": 20, "p": 0.19, "m17_cjg": 0.375, "m17_min": 0.37, "m17_mean": 0.39}, "perm_rows": [{"rep": 0, "kl": "KL1", "m17": 0.39}],
                  "kappa": [{"step": 2017, "kappa": 0.4}], "years": [{"year": 2017, "m17": 0.3, "m17_exact": 0.29}], "ticks": [{"ticker": "MTLR", "qlike": 0.5, "qlike_exact": 0.49}],
                  "variants": [{"variant": "KL1", "M17": 0.375, "M17_KL0": 0.40, "rel_pct": 6.0, "years_better": 5, "dm_p1": 0.001, "accepted": True, "selected": True}]}}
    (d / "decision.json").write_text(json.dumps(dec, ensure_ascii=False), encoding="utf-8")
    (d / "inputs.json").write_text(json.dumps(INP, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(dec["h5"]["variants"]).pipe(lambda f: (d / "s6_dev_variants.csv").write_text(render.csv_text(f), encoding="utf-8"))
    (d / "s6_dev_perm.csv").write_text(render.csv_text(pd.DataFrame(dec["h5"]["perm_rows"])), encoding="utf-8")
    if accepted:
        row = {"cand": "Cjg", "h": 5, "kl": "KL1", "m17_full": 0.62, "m17_exact_full": 0.6354, "rel_pct": 2.4, "goal": 0.74, "goal_met": True, "dm_p1": 0.2, "n_rows": 39000, "years_ok": 5, "tickers_ok": 9, "n_years": 9, "n_tickers": 17}
        for n, x in (("rows", [row]), ("years", [{"year": 2017, "m17": 0.3, "m17_exact": 0.29}]), ("ticks", [{"ticker": "MTLR", "qlike": 0.5, "qlike_exact": 0.49}])):
            (d / f"s6_full_{n}.csv").write_text(render.csv_text(pd.DataFrame(x)), encoding="utf-8")


@pytest.fixture
def docs(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "DOCS", tmp_path)
    return tmp_path


def mtimes(d) -> dict:
    return {p.name: p.stat().st_mtime_ns for p in d.iterdir()}


def test_write_then_check_matches_and_check_writes_nothing(docs, capsys):
    make(docs, True)
    assert R.main(["--write"]) == 0 and {"S6_DEV.md", "S6_FULL.md"} <= set(mtimes(docs))
    before = mtimes(docs)
    assert R.main(["--check"]) == 0 and "OK" in capsys.readouterr().out and mtimes(docs) == before


def test_full_report_only_for_accepted(docs):
    make(docs, False)
    R.main(["--write"])
    assert (docs / "S6_DEV.md").exists() and not (docs / "S6_FULL.md").exists()
    assert "не принята" in (docs / "S6_DEV.md").read_text(encoding="utf-8")


def test_unknown_flag_refuses_without_write(docs):
    make(docs, True)
    before = mtimes(docs)
    assert R.main(["--chek"]) == 2 and R.main([]) == 2 and R.main(["--help"]) == 2 and R.main(["--check", "--write"]) == 2
    assert mtimes(docs) == before


def test_report_contains_formula_params_features_loss_bound_years_tickers(docs):
    make(docs, True)
    R.main(["--write"])
    t = (docs / "S6_DEV.md").read_text(encoding="utf-8")
    for s in ("\\kappa\\,m_{i,t}", "Параметров 7", "признаков 5", "потеря М17 0.27 %", "граница 90 % 0.61 %", "## 4. Годы dev", "## 5. Бумаги dev", "MTLR", "(42)", "CjgP"):
        assert s in t, s


def test_generator_does_not_read_live_registry_fix_or_calculation():
    """Класс № 178/215: отчёт закрытого этапа строится только из файлов каталога."""
    src = open(R.__file__, encoding="utf-8").read()
    assert "reestr" not in src and "stat import" not in src and "series as" not in src and "calc" not in src


def test_substituted_number_and_removed_row_are_caught(docs, capsys):
    make(docs, True)
    R.main(["--write"])
    dec = json.loads((docs / "decision.json").read_text(encoding="utf-8"))
    dec["h5"]["step"]["loss_pct"] += 0.01
    (docs / "decision.json").write_text(json.dumps(dec, ensure_ascii=False), encoding="utf-8")
    assert R.main(["--check"]) == 1 and "S6_DEV.md" in capsys.readouterr().out
    make(docs, True)
    t = (docs / "S6_DEV.md").read_text(encoding="utf-8")
    (docs / "S6_DEV.md").write_text("\n".join(x for x in t.splitlines() if not x.startswith("- Параметров")), encoding="utf-8")
    assert R.main(["--check"]) == 1


def test_mutant_check_that_writes_is_caught(docs, monkeypatch):
    """Мутант: `--check` дописывает файл — снимок mtime до/после это ловит."""
    make(docs, True)
    R.main(["--write"])
    before = mtimes(docs)
    orig = R.build
    monkeypatch.setattr(R, "build", lambda: (docs.joinpath("S6_DEV.md").write_text(docs.joinpath("S6_DEV.md").read_text(encoding="utf-8"), encoding="utf-8"), orig())[1])
    R.main(["--check"])
    assert mtimes(docs) != before


def test_real_check_if_present(capsys):
    if not (S.DOCS / "decision.json").exists():
        pytest.skip("отчётов ещё нет (до счёта)")
    before = {p.name: p.stat().st_mtime_ns for p in S.DOCS.iterdir() if p.is_file()}
    assert R.main(["--check"]) == 0 and "OK" in capsys.readouterr().out
    assert {p.name: p.stat().st_mtime_ns for p in S.DOCS.iterdir() if p.is_file()} == before
