"""T1S3 (G4): правило (42) воспроизводит закрытые решения (S1 и K6x0 против FINAL); S1 против самой себя; кандидат против точной и против S1 по одной функции. Реестр не трогается."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.stat import core
from models_v2.gl3v.t1s import s_tables as T0
from models_v2.gl3v.t1s3 import s3_spec as S, s3_tables as TB

CLOSED = S.ROOT / "docs/otchety/gl3v/T1/S/decision.json"


def test_s1_vs_exact_reproduces_closed_decision():
    d = TB.decide_vs(TB.frames_of(S.S1_ID), T0.exact_frames(1, "dev"))
    old = json.loads(CLOSED.read_text(encoding="utf-8"))["h1"]["steps"][0]
    assert old["cand"] == "S1" and abs(d["loss_pct"] - old["loss_pct"]) < 1e-9 and abs(d["upper90_pct"] - old["upper90_pct"]) < 1e-9 and d["passed"]


def test_control_k6x0_matches_ni_fix_row():
    ni = pd.read_csv(S.ROOT / "docs/otchety/gl3v/STAT/NI_FIX.csv")
    r = ni[(ni["h"] == 1) & (ni["simple_id"] == S.K6_ID) & (ni["exact_id"] == "T1-FULL-FINAL")]
    if r.empty:
        pytest.skip("строки K6x0 h1 в NI_FIX нет")
    c = TB.control_row()
    assert c["cand"] == "Ak" and abs(c["loss_pct"] - float(r["loss_pct"].iloc[0])) < 1e-9 and abs(c["upper90_pct"] - float(r["upper90_pct"].iloc[0])) < 1e-9


def test_exact_against_itself_is_zero_loss_and_accepted():
    ex = T0.exact_frames(1, "dev")
    d = TB.decide_vs(ex, ex)
    assert abs(d["loss_pct"]) < 1e-12 and d["passed"]


def test_base_of_rule_is_exact_not_s1(monkeypatch):
    """Мутант «база правила — S1 вместо точной»: потеря S1 против самой S1 равна нулю, против точной — 0,27 % — функция честно различает базы."""
    s1 = TB.frames_of(S.S1_ID)
    own = TB.decide_vs(s1, s1)["loss_pct"]
    vs_exact = TB.decide_vs(s1, T0.exact_frames(1, "dev"))["loss_pct"]
    assert abs(own) < 1e-12 and vs_exact > 0.1


def test_sign_convention_worse_candidate_has_positive_loss():
    """Известный ответ: ряд, худший точной (прогноз ×1,5), даёт положительную потерю; перепутанный знак — падение теста."""
    ex = T0.exact_frames(1, "dev")
    worse = ex[0].copy()
    worse["f"] = worse["f"] * 1.5
    assert TB.decide_vs(worse, ex)["loss_pct"] > 0 and not TB.decide_vs(worse, ex)["passed"]


def test_step_row_fields_and_vs_s1_columns(monkeypatch):
    ex = T0.exact_frames(1, "dev")[0]
    row = TB.step_row("Cj", ("Cj",), S.build(("Cj",)), "KL1", ex, 0.0)
    assert row["loss_pct"] == pytest.approx(0, abs=1e-9) and row["passed"] and row["params"] == 6
    assert "loss_vs_s1_pct" in row and "upper90_vs_s1_pct" in row and row["n_rows"] > 20000 and np.isfinite(row["loss_vs_s1_pct"])
    assert core is not None
