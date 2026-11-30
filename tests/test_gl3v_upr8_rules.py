"""UPR8: правила решения (устойчивость, кризис, реальное сокращение), автомат лестницы (до первого не прошедшего), запись один раз, регистрация до счёта. Тест не пишет в боевой реестр."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.upr8 import evalr as E, lad, run, spec as S


@pytest.fixture(autouse=True)
def no_real_registry_writes(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("тест пытается писать в боевой реестр")
    monkeypatch.setattr(reestr, "register", boom)
    monkeypatch.setattr(reestr, "record", boom)


def synth_L(bad_tickers=0, bad_years=0, crisis_bad=False, delta=0.0):
    """Таблица потерь: 17 бумаг, 5 лет dev, по 40 дат в год; a = b·(1 + delta); плохие бумаги/годы — +3 % потери; кризис — +20 % в окне 2020-02…04."""
    rows = []
    for t in range(17):
        for y in range(2017, 2022):
            for d in pd.date_range(f"{y}-01-02", periods=40, freq="B"):
                b = 1.0
                a = b * (1 + delta) * (1.03 if t < bad_tickers else 1.0) * (1.03 if y >= 2022 - bad_years else 1.0)
                rows.append((d, f"T{t:02d}", y, a, b, 1.0))
    if crisis_bad:
        rows += [(d, f"T{t:02d}", 2020, 1.2, 1.0, 1.0) for t in range(17) for d in pd.date_range("2020-02-03", "2020-04-28", freq="B")]
    return pd.DataFrame(rows, columns=["date", "ticker", "year", "a", "b", "rv"])


def cmp(passed=True, tk=17, yr=5, crisis=0.0, loss=0.1, up=0.3):
    return {"passed": passed, "loss_pct": loss, "upper90_pct": up, "stab": {"tickers_ok": tk, "years_ok": yr, "n_tickers": 17, "n_years": 5}, "crisis": {S.GATE_WINDOW: crisis}}


CUT = {"features": 25.0, "params": 5.0}


def test_stability_counts_tickers_years_and_crisis_window():
    s = E.stability(synth_L(bad_tickers=4))
    assert s["tickers_ok"] == 13 and s["years_ok"] == 5 and s["n_tickers"] == 17
    s = E.stability(synth_L(bad_years=2))
    assert s["years_ok"] == 3
    assert E.crisis(synth_L(crisis_bad=True))[S.GATE_WINDOW] > 5.0
    assert abs(E.crisis(synth_L())[S.GATE_WINDOW]) < 1e-9


def test_verdict_accepts_clean_step():
    assert E.verdict(cmp(), None, CUT)["accepted"]


@pytest.mark.parametrize("kw, text", [({"passed": False, "loss": 0.7, "up": 1.4}, "(42)"), ({"tk": 13}, "бумаг"), ({"yr": 3}, "лет"), ({"crisis": 1.5}, "кризис")])
def test_verdict_rejects_each_condition(kw, text):
    v = E.verdict(cmp(**kw), None, CUT)
    assert not v["accepted"] and any(text in w for w in v["why"])


def test_verdict_rejects_when_exact_fails_and_when_no_real_cut():
    assert not E.verdict(cmp(), cmp(passed=False, loss=0.6, up=1.2), CUT)["accepted"]
    assert not E.verdict(cmp(), None, {"features": 5.0, "params": 0.0})["accepted"]  # меньше 10 %
    assert not E.verdict(cmp(), None, {"features": 30.0, "params": -3.0})["accepted"]  # рост 3 % > допуска 2 %
    assert E.verdict(cmp(), None, {"features": 30.0, "params": -1.5})["accepted"]  # шум ≤ 2 % допустим


def test_mutation_condition_dropped_is_caught(monkeypatch):
    """Мутант: ворота кризиса сняты — ступень с кризисом +9 % прошла бы; тест правила это обязан различать."""
    assert not E.verdict(cmp(crisis=9.0), None, CUT)["accepted"]
    c = cmp(crisis=0.0)
    monkeypatch.setattr(S, "GATE_WINDOW", "нет-такого-окна")
    assert not E.verdict(c, None, CUT)["accepted"]  # нет окна — отказ, а не молчаливый пропуск


def test_cut_pct_known_answer():
    assert E.cut_pct({"leaves": 6.0, "trees": 51.0}, {"leaves": 8.0, "trees": 51.0}) == {"leaves": 25.0, "trees": 0.0}
    assert E.real_cut({"leaves": 25.0, "trees": 0.0}) and not E.real_cut({"leaves": 9.0}) and not E.real_cut({})


# ---- автомат лестницы --------------------------------------------------------------------------------------------------------------------------------------------
def fake_step(accept: dict, called: list):
    def one(cell, k, ks, base_fin, exact_fin, bcx):
        called.append(k)
        ok = accept.get(k, False)
        return {"id": S.rid(cell, k), "steps": ks, "cfg": {}, "kl": "KL0", "cal_rows": [], "cx": {}, "base_cx": bcx, "cuts_pct": {"features": 40.0 if k.startswith("C") else 20.0}, "vs_base": cmp(ok), "vs_exact": None,
                "verdict": {"accepted": ok, "why": [] if ok else ["x"]}, "m17_dev": 0.5}
    return one


def patch_ladder(monkeypatch, tmp_path, accept, called):
    monkeypatch.setattr(S, "DOCS", tmp_path)
    monkeypatch.setattr(lad, "one_step", fake_step(accept, called))
    monkeypatch.setattr(lad, "base_cx", lambda cell: {"kl": "KL0"})
    monkeypatch.setattr(E, "ref_frames", lambda cell, name, window="dev": [])
    monkeypatch.setattr(E, "compare", lambda *a, **k: cmp())


def test_ladder_stops_at_first_failing_rung_and_combines(monkeypatch, tmp_path):
    called: list = []
    patch_ladder(monkeypatch, tmp_path, {"E1": False, "N1": True, "N2": False, "P6": True, "P3": False, "C1": True}, called)
    d = lad.run_cell("HJ22")
    assert called == ["E1", "N1", "N2", "P6", "P3", "C1"]  # E2 пропущена: E1 не прошла
    assert d["winner"] == "UPR8.HJ22.C1" and lad.dec_path("HJ22").exists()
    with pytest.raises(SystemExit):
        lad.run_cell("HJ22")  # решение пишется один раз


def test_ladder_mutation_continuing_after_failure_is_caught_by_dec_check(monkeypatch, tmp_path):
    called: list = []
    patch_ladder(monkeypatch, tmp_path, {}, called)
    d = lad.run_cell("HJ5")
    assert called == ["N2", "P5"] and d["winner"] is None
    bad = json.loads(lad.dec_path("HJ5").read_text())
    bad["steps"].insert(1, {**bad["steps"][0], "id": "UPR8.HJ5.N2b", "dim": "RV"})  # лишний шаг после непринятого в том же измерении
    bad["steps"][0]["dim"] = "RV"
    lad.dec_path("HJ5").write_text(json.dumps(bad))
    for c in set(S.CELLS) - {"HJ5"}:
        lad.dec_path(c).write_text(json.dumps({"steps": []}))
    assert any("после непринятой" in m for m in run.dec_check())


def test_unregistered_step_is_refused_before_any_work(monkeypatch):
    monkeypatch.setattr(lad.reestr, "read", lambda *a, **k: [])
    with pytest.raises(SystemExit, match="не зарегистрирована"):
        lad.need_registered("XG5", "I6")


def test_register_cell_refuses_without_card_and_registers_all_ids(monkeypatch, tmp_path):
    monkeypatch.setattr(S, "CARD", tmp_path / "нет.md")
    with pytest.raises(SystemExit, match="карточк"):
        lad.register_cell("XG5")
    card = tmp_path / "C.md"
    card.write_text("карточка")
    monkeypatch.setattr(S, "CARD", card)
    seen = []
    monkeypatch.setattr(lad.reestr, "register", lambda id, *a, **k: seen.append((id, k["h"])))
    assert lad.register_cell("XG5") == [S.rid("XG5", k) for k in lad.ids_of("XG5")]
    assert [h for _, h in seen] == [5] * len(seen) and len(seen) == len(S.CAND["XG5"]) + 2


def test_combo_spec_merges_steps_and_keeps_jump_and_seeds():
    c = lad.merged("HJ22", ["N1", "P6"])
    assert c.rv == "w_m" and c.het == "grp" and c.ng == 6 and c.jump
    x = lad.merged("XG1", ["I120", "G100"])
    assert x.topk == 120 and x.fixed == 100 and x.seeds == (42, 43, 44)


def test_every_candidate_changes_something_and_ids_unique():
    ids = [S.rid(c, k) for c in S.CELLS for k in lad.ids_of(c)]
    assert len(ids) == len(set(ids))
    for c, ks in S.CAND.items():
        for k in ks:
            assert lad.merged(c, [k]) != S.BASE[c], (c, k)
