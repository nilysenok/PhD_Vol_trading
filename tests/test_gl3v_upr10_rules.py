"""UPR10: правила решения (устойчивость, кризис, реальное сокращение), автомат лестницы (до первого не прошедшего), запись один раз, регистрация до счёта. Тест не пишет в боевой реестр."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.upr10 import evalr as E, lad, run, spec as S


@pytest.fixture(autouse=True)
def no_real_registry_writes(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("тест пытается писать в боевой реестр")
    monkeypatch.setattr(reestr, "register", boom)
    monkeypatch.setattr(reestr, "record", boom)


def synth_L(bad_tickers=0, bad_years=0, crisis_bad=False, delta=0.0):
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


CUT = {"features": 25.0, "leaves": 5.0}


def test_stability_counts_tickers_years_and_crisis_window():
    s = E.stability(synth_L(bad_tickers=4))
    assert s["tickers_ok"] == 13 and s["years_ok"] == 5 and s["n_tickers"] == 17
    assert E.stability(synth_L(bad_years=2))["years_ok"] == 3
    assert E.crisis(synth_L(crisis_bad=True))[S.GATE_WINDOW] > 5.0
    assert abs(E.crisis(synth_L())[S.GATE_WINDOW]) < 1e-9


def test_verdict_accepts_clean_step():
    assert E.verdict(cmp(), None, CUT)["accepted"]


@pytest.mark.parametrize("kw, text", [({"passed": False, "loss": 0.7, "up": 1.4}, "(42)"), ({"tk": 13}, "бумаг"), ({"yr": 3}, "лет"), ({"crisis": 1.5}, "кризис")])
def test_verdict_rejects_each_condition(kw, text):
    v = E.verdict(cmp(**kw), None, CUT)
    assert not v["accepted"] and any(text in w for w in v["why"])


def test_verdict_rejects_when_no_real_cut_or_growth():
    assert not E.verdict(cmp(), None, {"features": 5.0, "leaves": 0.0})["accepted"]
    assert not E.verdict(cmp(), None, {"features": 30.0, "trees": -3.0})["accepted"]  # рост 3 % > допуска 2 %
    assert E.verdict(cmp(), None, {"features": 30.0, "trees": -1.5})["accepted"]


def test_mutation_condition_dropped_is_caught(monkeypatch):
    assert not E.verdict(cmp(crisis=9.0), None, CUT)["accepted"]
    c = cmp(crisis=0.0)
    monkeypatch.setattr(S, "GATE_WINDOW", "нет-такого-окна")
    assert not E.verdict(c, None, CUT)["accepted"]  # нет окна — отказ, а не молчаливый пропуск


def test_cut_pct_known_answer():
    assert E.cut_pct({"leaves": 6.0, "trees": 51.0}, {"leaves": 8.0, "trees": 51.0}) == {"leaves": 25.0, "trees": 0.0}
    assert E.real_cut({"leaves": 25.0, "trees": 0.0}) and not E.real_cut({"leaves": 9.0}) and not E.real_cut({})


def test_meta_complexity_known_answer(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"models": [{"leaves": 10, "trees": 4, "n_inputs": 6, "fit_sec": 1.0, "pred_sec_sber": 0.1}, {"leaves": 30, "trees": 8, "n_inputs": 8, "fit_sec": 3.0, "pred_sec_sber": 0.3}]}))
    c = E.meta_complexity(p)
    assert (c["leaves"], c["trees"], c["features"], c["n_models"], c["fit_sec"]) == (20.0, 6.0, 7.0, 2, 2.0)


# ---- автомат лестницы --------------------------------------------------------------------------------------------------------------------------------------------
def fake_step(accept: dict, called: list):
    def one(cell, k, ks, base_fin, bcx):
        called.append(k)
        ok = accept.get(k, False)
        return {"id": S.rid(cell, k), "steps": ks, "cfg": {"seeds": [42, 43, 44]}, "kl": "KL0", "cx": {}, "base_cx": bcx, "cuts_pct": {"features": 40.0 if k.startswith("C") else 20.0}, "vs_base": cmp(ok),
                "vs_exact": None, "verdict": {"accepted": ok, "why": [] if ok else ["x"]}, "m17_dev": 0.5}
    return one


def patch_ladder(monkeypatch, tmp_path, accept, called):
    monkeypatch.setattr(S, "DOCS", tmp_path)
    monkeypatch.setattr(lad, "one_step", fake_step(accept, called))
    monkeypatch.setattr(lad, "base_cx", lambda cell: {"kl": "KL0"})
    monkeypatch.setattr(E, "ref_frames", lambda cell, name, window="dev": [])
    monkeypatch.setattr(E, "compare", lambda *a, **k: cmp())


def test_ladder_stops_at_first_failing_rung_and_combines(monkeypatch, tmp_path):
    called: list = []
    patch_ladder(monkeypatch, tmp_path, {"I117": False, "T600": True, "T400": False, "L64": True, "M2": True, "C1": True}, called)
    d = lad.run_cell("LG22")
    assert called == ["I117", "T600", "T400", "L64", "M2", "C1"]  # I58 пропущена: I117 не прошла
    assert d["winner"] == "UPR10.LG22.C1" and lad.dec_path("LG22").exists()
    with pytest.raises(SystemExit):
        lad.run_cell("LG22")  # решение пишется один раз


def test_ladder_without_two_picks_has_no_combination(monkeypatch, tmp_path):
    called: list = []
    patch_ladder(monkeypatch, tmp_path, {"I117": True, "I58": False}, called)
    d = lad.run_cell("LG1")
    assert called == ["I117", "I58", "T250", "L8", "M2"] and d["winner"] == "UPR10.LG1.I117"


def test_ladder_mutation_continuing_after_failure_is_caught_by_dec_check(monkeypatch, tmp_path):
    called: list = []
    patch_ladder(monkeypatch, tmp_path, {}, called)
    lad.run_cell("LG1")
    bad = json.loads(lad.dec_path("LG1").read_text())
    bad["steps"].insert(1, {**bad["steps"][0], "id": "UPR10.LG1.I117b"})  # лишний шаг после непринятого в том же измерении
    lad.dec_path("LG1").write_text(json.dumps(bad))
    lad.dec_path("LG22").write_text(json.dumps({"steps": []}))
    assert any("после непринятой" in m for m in run.dec_check())
    bad["steps"][0]["cfg"]["seeds"] = [42]
    lad.dec_path("LG1").write_text(json.dumps(bad))
    assert any("не три зерна" in m for m in run.dec_check())  # мутант «одно зерно» в записанном решении


def test_unregistered_step_is_refused_before_any_work(monkeypatch):
    monkeypatch.setattr(lad.reestr, "read", lambda *a, **k: [])
    with pytest.raises(SystemExit, match="не зарегистрирована"):
        lad.need_registered("LG1", "I117")


def test_register_cell_refuses_without_card_and_registers_all_ids(monkeypatch, tmp_path):
    monkeypatch.setattr(S, "CARD", tmp_path / "нет.md")
    with pytest.raises(SystemExit, match="карточк"):
        lad.register_cell("LG1")
    card = tmp_path / "C.md"
    card.write_text("карточка")
    monkeypatch.setattr(S, "CARD", card)
    seen = []
    monkeypatch.setattr(lad.reestr, "register", lambda id, *a, **k: seen.append((id, k["h"])))
    assert lad.register_cell("LG22") == [S.rid("LG22", k) for k in lad.ids_of("LG22")]
    assert [h for _, h in seen] == [22] * len(seen) and len(seen) == len(S.CAND["LG22"]) + 2


def test_combo_spec_merges_steps_and_keeps_seeds():
    x = lad.merged("LG22", ["I117", "T600"])
    assert x.topk == 117 and x.trees == 600 and x.seeds == (42, 43, 44) and x.h == 22
    assert lad.merged("LG1", ["L8", "M2"]).leaves == 8 and lad.merged("LG1", ["L8", "M2"]).mdl == 2


def test_series_names_carry_window_suffix_class_223a():
    p = S.series_path("LG1", "I117", "dev", 42).name
    q = S.series_path("LG1", "I117", "full", 42).name
    assert ".dev." in p and ".full." in q and p != q and ".dev." in S.av_path("LG22", "T400", "dev").name
