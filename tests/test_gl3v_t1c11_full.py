"""T1 цикл 11: сквозной прогон full принятых на синтетике (17 бумаг до 27.02.2026): только принятые, КЛ из решения, регистрация до счёта, таблицы и отчёт C11_FULL из них, `--check` по снимку. Реальные данные не читаются."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from models_v2.gl3v.common import data, reestr
from models_v2.gl3v.t1c10 import c10_eng as E0, c10_feat as F0
from models_v2.gl3v.t1c11 import c11_full as FU, c11_report as RP, c11_run as R, c11_spec as S, c11_tables as TB
from tests.gl3v_t1c11_helpers import T17, synth

REAL = reestr.REESTR


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("c11f")
    p = synth(n=3200, seed=7, tickers=T17)
    cols = [c for c in p.columns if c in ("date", "ticker", "rv", "rsv_pos", "rsv_neg", "rkurt", "jump", "jump_annualized", "jump_lag1", "jump_lag5", "jump_lag22")]
    pan = data._add_targets(p[p["date"] <= data.CUT["full"]][cols].reset_index(drop=True))
    base = E0.series22(pan, "B0", "full")
    mp = pytest.MonkeyPatch()
    n = len(REAL.read_text(encoding="utf-8").splitlines()) if REAL.exists() else 0
    mp.setattr(R, "REG_PATH", tmp / "REESTR.csv")
    mp.setattr(R, "DEC", tmp / "decision.json")
    mp.setattr(S, "DOCS", tmp)
    mp.setattr(S, "OUT", tmp / "out")
    mp.setattr(FU.s_calc, "panel", lambda scope: pan)
    mp.setattr(TB, "b0_frame", lambda scope: base)
    mp.setattr(F0, "read_raw", lambda scope: pan[F0.RAW_COLS])
    dec = {"select": {"accepted": ["Q1", "L1"], "seed": S.SEED, "n_dates_grid": 1}, "g3": {"step": {"passed": True, "selected_kl": "KL0"}, "vs_j1b": {"passed": False}, "recommended": "G3", "replaces_j1b": False},
           "nest": {}, "code_sha": S.code_sha(), "card_sha": S.card_sha()}
    (tmp / "decision.json").write_text(json.dumps(dec), encoding="utf-8")
    yield tmp, R.run_full(), n
    mp.undo()


def test_full_computed_for_accepted_only_with_registration_before_calculation(run):
    tmp, rc, n = run
    assert rc == 0
    rows = pd.read_csv(tmp / "full_rows.csv")
    assert list(rows["cand"]) == ["J1b", "Q1", "L1", "G3"] and (rows["h"] == 22).all() and (rows.loc[rows["cand"] != "J1b", "kl"] == "KL0").all()
    reg = {r["id"] for r in reestr.read(R.REG_PATH) if r["kind"] == "reg"}
    assert reg == {S.full_id(v) for v in ("Q1", "L1", "G3")}  # J1b — опорная строка, не новое испытание; других пар нет
    assert {r["id"] for r in reestr.read(R.REG_PATH) if r["kind"] == "res"} == reg
    assert len(pd.read_csv(tmp / "full_years.csv")) == 3 * len(range(2017, 2026)) and len(list((tmp / "out").glob("T1c11.*.full.h22.parquet"))) == 3
    assert (len(REAL.read_text(encoding="utf-8").splitlines()) if REAL.exists() else 0) == n


def test_full_report_from_tables_check_and_catches_substitution(run):
    tmp, *_ = run
    assert RP.main(["--write"]) == 0 and RP.main(["--check"]) == 0
    assert (tmp / "C11_FULL.md").exists() and "цель достигнута" in (tmp / "C11_FULL.md").read_text(encoding="utf-8")
    d = pd.read_csv(tmp / "full_rows.csv")
    d["goal_met"] = ~d["goal_met"]
    d.to_csv(tmp / "full_rows.csv", index=False)
    assert RP.main(["--check"]) == 1


def test_generator_has_no_typed_results_and_reads_no_live_registry():
    import re

    from models_v2.gl3v.t1c11 import c11_text as TX
    src = open(TX.__file__, encoding="utf-8").read()
    assert "reestr" not in src and "REESTR" not in src and "code_sha()" not in src and not re.findall(r"(?<![\w.])0[.,]\d{3,}", src)
