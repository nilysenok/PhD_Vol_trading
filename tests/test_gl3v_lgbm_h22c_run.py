"""Лист В5-H22C: сквозной прогон на синтетическом мире в tmp_path — слои помогают там, где должны; PIT от порчи RV после d; вложение; защита окна dev;
запись и `--check` (ничего не пишет), CLI-отказы; мутанты «d ≤ D вместо t⁺ ≤ D», «режим всплеска с днём d+1», «контроль со сдвигом 0», «(д) по одному зерну».

Боевые пути `docs/` и `data/regen` не пишутся: все записи — в tmp_path. Мутанты печатают MUTANT-CAUGHT.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

import test_gl3v_lgbm_h22c_world as W
from models_v2.gl3v.lgbm_h22a import layers as Ly, verdict as V
from models_v2.gl3v.lgbm_h22c import __main__ as cli, market, outputs, run, ryady, sloi, verd

D0 = 1565  # порча RV с этой сессии (внутри окна «затухание» после всплеска 1500–1539): строки с датой раньше обязаны остаться прежними
KEYS = ("CAP", "CAL", "S4L", "S4g5", "MON.ALL", "EQ.ALL")


@pytest.fixture(scope="module")
def honest(tmp_path_factory):
    root = W.write_world(tmp_path_factory.mktemp("honest"))
    return root, run.build(root, check_file=False)


@pytest.fixture(scope="module")
def corrupted(tmp_path_factory):
    return W.write_world(tmp_path_factory.mktemp("corrupt"), corrupt_from=D0)


def _upto(R: dict) -> dict:
    """Ряды строк с датой раньше D0. Состав S4 (с календарём или без) выбирается по полному dev — поэтому компоненты и ансамбли берутся с фиксированным составом (с календарём)."""
    rows = (R["e"].D["date"] < W.DATES[D0]).to_numpy()
    S = dict(R["S"])
    ryady.ens_series(R["e"], S, True)
    return {k: S[k][rows] for k in KEYS}


def _differs(A: dict, B: dict) -> bool:
    return any(not np.array_equal(A[k], B[k]) for k in A)


def test_layers_help_in_the_world_where_they_should(honest):
    st = honest[1]["stages"].set_index("id")
    assert st.loc["CAP", "эффект_%"] > 1.0 and st.loc["CAL", "эффект_%"] > 0.1 and st.loc["S4", "эффект_%"] > st.loc["CAP", "эффект_%"]
    assert abs(st.loc["CAP.c252", "эффект_%"]) < 0.5 * st.loc["CAP", "эффект_%"] and st.loc["CAP.call", "эффект_%"] < 0  # контроли ловят механизм
    assert st.loc["CAL.perm", "эффект_%"] < 0.5 * st.loc["CAL", "эффект_%"]


def test_nesting_and_relative_part_in_pipeline(honest):
    n = honest[1]["nest"]
    assert all(n[k] == 0.0 for k in ("cap_beta_inf", "cal_gamma0", "s4_off", "ens_w0", "early_cap")) and n["cap_relative_drift"] <= 1e-12 and n["cap_rows_changed"] > 0 and n["early_rows"] > 0


def test_max_target_date_is_dev_and_inputs_have_no_banned_paths(honest):
    R = honest[1]
    assert pd.Timestamp(R["meta"]["max_t+"].iloc[0]) <= pd.Timestamp("2021-12-30")
    assert not any(b in f for f in R["reads"]["file"] for b in outputs.BANNED)


def test_corruption_of_rv_after_d_does_not_change_forecast_of_day_d_and_mutants_are_caught(honest, corrupted, monkeypatch):
    base = _upto(honest[1])
    assert not _differs(base, _upto(run.build(corrupted, check_file=False)))
    with monkeypatch.context() as m:  # мутант 1: d ≤ D вместо t⁺ ≤ D в выборе β и γ
        m.setattr(sloi, "pairs", lambda date, tp, y: Ly.Pairs(date, date, y))
        assert _differs(base, _upto(run.build(corrupted, check_file=False)))
    print("MUTANT-CAUGHT: d ≤ D вместо t⁺ ≤ D (сквозной прогон)")
    real = market.market

    def lead(P):  # мутант 2: рыночные ряды дня d взяты с днём d+1
        return real(P).shift(-1)
    with monkeypatch.context() as m:
        m.setattr(market, "market", lead)
        assert _differs(base, _upto(run.build(corrupted, check_file=False)))
    print("MUTANT-CAUGHT: режим всплеска с днём d+1 / порча RV после d меняет F дня d (сквозной прогон)")


def small_panel(corrupt_day: int | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    a = np.cumsum(rng.normal(0, 0.02, 700))
    a[500:510] += 1.8
    lr = a[:, None] + 0.3 * rng.normal(size=(700, 17)) - 8.0
    if corrupt_day is not None:
        lr[corrupt_day] += 6.0
    return pd.DataFrame({"date": np.repeat(pd.bdate_range("2015-01-01", periods=700), 17), "ticker": [f"T{i}" for i in range(17)] * 700, "rv": np.exp(lr).ravel()})


def test_regime_uses_only_days_up__to_d_mutant_with_day_d_plus_1_is_caught():
    X = market.market(small_panel())
    m = market.fade_mask(X)
    assert m.iloc[520:560].any() and not m.iloc[:400].any()  # режим «затухание» после всплеска есть, до него нет
    X2 = market.market(small_panel(corrupt_day=531))  # порча только дня 531
    assert X2.index.equals(X.index)
    assert market.fade_mask(X2).iloc[:531].equals(m.iloc[:531])  # режим дней ≤ 530 не меняется
    assert not market.fade_mask(X2.shift(-1)).iloc[:531].equals(m.iloc[:531])  # мутант: ряды дня d+1 — меняется
    with pytest.raises(ValueError):
        market.fade_mask(X, shift=-1)
    print("MUTANT-CAUGHT: режим всплеска с днём d+1")


def test_control_with_shift_zero_is_the_stage_itself_and_is_caught_by_half_rule(honest):
    e, S = honest[1]["e"], honest[1]["S"]
    assert market.SHIFT_CTRL > 0 and np.array_equal(e.cap(S["S3"], shift=0)[0], S["CAP"]) and not np.array_equal(S["CAP.c252"], S["CAP"])
    D = e.D
    g_stage = V.metrics(D, S, "S3", "CAP")["gain_pct"]
    g_ctrl = V.metrics(D, S, "S3", "CAP.c252")["gain_pct"]
    g_zero = V.metrics(D, S, "S3", "CAP")["gain_pct"]  # контроль со сдвигом 0 = сам слой
    assert V.control_ok(g_stage, [{"gain_pct": g_ctrl}])[0] and not V.control_ok(g_stage, [{"gain_pct": g_zero}])[0]
    print("MUTANT-CAUGHT: контроль со сдвигом 0")


def test_seed_condition_requires_every_seed_not_one(honest):
    e = honest[1]["e"]
    D = e.D
    base = D["rv"].to_numpy() * np.exp(-1.0)  # прогноз занижен на 1 в ln: рост прогноза — улучшение
    S = {"S3": base, "X": base * np.exp(0.2)}
    for s, d in zip((42, 43, 44), (0.4, 0.4, -0.4)):
        S[f"S3.{s}"], S[f"X.{s}"] = base, base * np.exp(d)
    m = verd.met(D, S, "S3", "X")
    assert m["seeds_all_better"] is False and V.conditions(m)["д"] is False and m["seed_gains"][0] > 0 > m["seed_gains"][2]
    one = V.metrics(D, S, "S3", "X", (("S3.42", "X.42"),))  # мутант: (д) по одному зерну
    assert one["seeds_all_better"] is True
    print("MUTANT-CAUGHT: (д) по одному зерну")


def test_guard_refuses_row_after_2021(tmp_path):
    with pytest.raises(SystemExit, match="отказ"):
        run.build(W.write_world(tmp_path / "a", extra_row_2022=True), check_file=False)


def _sha(dirs) -> dict:
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for d in dirs for p in sorted(d.rglob("*")) if p.is_file()}


def test_write_then_check_ok_and_check_writes_nothing_and_detects_change(honest, tmp_path):
    R = honest[1]
    doc, data = tmp_path / "doc", tmp_path / "data"
    outputs.write(R, doc, data)
    before = _sha([doc, data])
    assert outputs.check(R, doc, data, real=False) == [] and _sha([doc, data]) == before
    (doc / "H22C_DEV.csv").write_text((doc / "H22C_DEV.csv").read_text().replace("CAP", "CAQ", 1))
    assert outputs.check(R, doc, data, real=False) != []
    p = next(data.glob("CAP.h22.dev.parquet"))
    df = pd.read_parquet(p)
    with pytest.raises(SystemExit, match="отказ"):  # повторная запись ряда с иным содержимым — отказ
        outputs.write(dict(R, S=dict(R["S"], CAP=R["S"]["CAP"] * 1.0001)), doc, data)
    assert pd.read_parquet(p).equals(df)


def test_cli_refuses_unknown_flag_full_and_missing_mode(capsys, tmp_path):
    for a in (["--bogus"], ["--full", "--check", "--data-root", str(tmp_path)], ["--check"], ["--check", "--write", "--data-root", str(tmp_path)], ["--data-root"]):
        assert cli.main(a) == 2
    assert "отказ" in capsys.readouterr().out
