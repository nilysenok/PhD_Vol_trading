"""UPR9: правила решения (те же, что UPR8), подписи, автомат лестницы (до первого не прошедшего), запись один раз, регистрация до счёта, справочная строка не кандидат. Тест не пишет в боевой реестр."""
from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.upr8 import spec as S8
from models_v2.gl3v.upr9 import evalr as E, lad, run, spec as S


@pytest.fixture(autouse=True)
def no_real_registry_writes(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("тест пытается писать в боевой реестр")
    monkeypatch.setattr(reestr, "register", boom)
    monkeypatch.setattr(reestr, "record", boom)


def cmp(passed=True, tk=17, yr=5, crisis=0.0, loss=0.1, up=0.3):
    return {"passed": passed, "loss_pct": loss, "upper90_pct": up, "dm_p1": 0.5, "stab": {"tickers_ok": tk, "years_ok": yr, "n_tickers": 17, "n_years": 5}, "crisis": {S.GATE_WINDOW: crisis}}


CUT = {"leaves": 40.0, "trees": 0.0, "features": 0.0}


def test_constants_are_those_of_upr8():
    for n in ("LIM_PCT", "MIN_TICKERS", "MIN_YEARS", "CRISIS", "GATE_WINDOW", "MIN_CUT_PCT", "GROW_TOL_PCT", "SEEDS", "DEV_YEARS", "ADD_YEARS"):
        assert getattr(S, n) == getattr(S8, n), n
    assert (S.LIM_PCT, S.MIN_TICKERS, S.MIN_YEARS, S.MIN_CUT_PCT, S.GROW_TOL_PCT) == (1.0, 14, 4, 10.0, 2.0)


def test_verdict_accepts_clean_step_and_rejects_each_condition():
    assert E.verdict(cmp(), cmp(), CUT)["accepted"]
    for kw, text in (({"passed": False, "loss": 0.7, "up": 1.4}, "(42) против текущей простой"), ({"tk": 13}, "бумаг"), ({"yr": 3}, "лет"), ({"crisis": 1.5}, "кризис")):
        v = E.verdict(cmp(**kw), cmp(), CUT)
        assert not v["accepted"] and any(text in w for w in v["why"]), kw


def test_verdict_requires_exact_too_and_real_cut_and_prints_exact_label():
    v = E.verdict(cmp(), cmp(passed=False, loss=0.6, up=1.2), CUT)
    assert not v["accepted"] and any("(42) против точной" in w for w in v["why"])
    assert not E.verdict(cmp(), cmp(), {"leaves": 5.0, "trees": 0.0})["accepted"]  # меньше 10 %
    assert not E.verdict(cmp(), cmp(), {"leaves": 30.0, "trees": -3.0})["accepted"]  # рост 3 % > допуска 2 %
    assert E.verdict(cmp(), cmp(), {"leaves": 30.0, "trees": -1.5})["accepted"]


def test_mutation_crisis_gate_dropped_is_caught(monkeypatch):
    assert not E.verdict(cmp(crisis=9.0), cmp(), CUT)["accepted"]
    monkeypatch.setattr(S8, "GATE_WINDOW", "нет-такого-окна")
    assert not E.verdict(cmp(), cmp(), CUT)["accepted"]  # нет окна — отказ, а не молчаливый пропуск


# ---- состав ступеней и основа ---------------------------------------------------------------------------------------------------------------------------------
def test_base_is_upr8_winner_and_only_depth_differs():
    step = E.upr8_step("XG1")
    cfg = {**asdict(S.BASE["XG1"]), "seeds": list(S.BASE["XG1"].seeds)}
    assert cfg == step["cfg"] and step["id"] == S.BASE_ID["XG1"] == "UPR8.XG1.I120"
    for k, d in {"D3": 3, "D2": 2}.items():
        c = S.cfg_of("XG1", k)
        assert c.depth == d and {**asdict(c), "depth": 4} == asdict(S.BASE["XG1"])
    assert S.ladder("XG1", "DEPTH") == ["D3", "D2"]  # от простого к более простому


def test_upr8_winner_check_refuses_other_base(monkeypatch):
    monkeypatch.setitem(S.BASE_ID, "XG1", "UPR8.XG1.I60")
    with pytest.raises(SystemExit):
        E.upr8_step("XG1")


# ---- автомат лестницы ---------------------------------------------------------------------------------------------------------------------------------------------
def fake_step(accept: dict, called: list):
    def one(cell, k, ks, base_fin, exact_fin, bcx):
        called.append(k)
        ok = accept.get(k, False)
        return {"id": S.rid(cell, k), "steps": ks, "cfg": {}, "kl": "KL1", "cal_rows": [], "cx": {}, "base_cx": bcx, "cuts_pct": {"leaves": 40.0 if k == "D2" else 20.0}, "vs_base": cmp(ok), "vs_exact": cmp(ok),
                "verdict": {"accepted": ok, "why": [] if ok else ["x"]}, "m17_dev": 0.28}
    return one


def patch_ladder(monkeypatch, tmp_path, accept, called):
    monkeypatch.setattr(S, "DOCS", tmp_path)
    monkeypatch.setattr(S, "card_sha", lambda: "0" * 64)
    monkeypatch.setattr(lad, "one_step", fake_step(accept, called))
    monkeypatch.setattr(lad, "base_cx", lambda cell: {"kl": "KL1"})
    monkeypatch.setattr(E, "ref_frames", lambda cell, name, window="dev": [])
    monkeypatch.setattr(E, "compare", lambda *a, **k: cmp())
    monkeypatch.setattr(E, "ref_files", lambda cell: [])


def test_ladder_stops_at_first_failing_rung(monkeypatch, tmp_path):
    called: list = []
    patch_ladder(monkeypatch, tmp_path, {}, called)
    d = lad.run_cell("XG1")
    assert called == ["D3"] and d["winner"] is None and lad.dec_path("XG1").exists()  # D2 не считается после непринятой D3
    with pytest.raises(SystemExit):
        lad.run_cell("XG1")  # решение пишется один раз


def test_ladder_continues_after_pass_and_picks_largest_cut(monkeypatch, tmp_path):
    called: list = []
    patch_ladder(monkeypatch, tmp_path, {"D3": True, "D2": True}, called)
    d = lad.run_cell("XG1")
    assert called == ["D3", "D2"] and d["winner"] == "UPR9.XG1.D2"


def test_dec_check_catches_step_after_rejected(monkeypatch, tmp_path):
    called: list = []
    patch_ladder(monkeypatch, tmp_path, {}, called)
    lad.run_cell("XG1")
    bad = json.loads(lad.dec_path("XG1").read_text())
    bad["steps"].append({**bad["steps"][0], "id": "UPR9.XG1.D2", "dim": "DEPTH"})
    lad.dec_path("XG1").write_text(json.dumps(bad))
    assert any("после непринятой" in m for m in run.dec_check())


# ---- регистрация до счёта ---------------------------------------------------------------------------------------------------------------------------------------
def test_unregistered_step_is_refused_before_any_work(monkeypatch):
    monkeypatch.setattr(lad.reestr, "read", lambda *a, **k: [])
    with pytest.raises(SystemExit, match="не зарегистрирована"):
        lad.need_registered("XG1", "D3")


def test_register_cell_refuses_without_card_and_registers_exactly_the_ladder(monkeypatch, tmp_path):
    monkeypatch.setattr(S, "CARD", tmp_path / "нет.md")
    with pytest.raises(SystemExit, match="карточк"):
        lad.register_cell("XG1")
    card = tmp_path / "C.md"
    card.write_text("карточка")
    monkeypatch.setattr(S, "CARD", card)
    seen = []
    monkeypatch.setattr(lad.reestr, "register", lambda id, *a, **k: seen.append((id, k["h"], a[-1] if a else "")))
    assert lad.register_cell("XG1") == ["UPR9.XG1.D3", "UPR9.XG1.D2"]
    assert [s[1] for s in seen] == [1, 1]


def test_reg_check_reports_rows_outside_the_ladder(monkeypatch):
    rows = [{"kind": "reg", "id": "UPR9.XG1.D3", "h": "1", "note": "", "time": "2026-12-01T00:00:00"}, {"kind": "reg", "id": "UPR9.XG22.D2", "h": "22", "note": "", "time": "2026-12-01T00:00:00"}]
    monkeypatch.setattr(run.reestr, "read", lambda *a, **k: rows)
    assert any("нет в составе" in m for m in run.reg_check())


def test_ref_check_flags_candidate_registration_when_ref_file_exists(monkeypatch, tmp_path):
    monkeypatch.setattr(S, "DOCS", tmp_path)
    (tmp_path / "decisions_REF22.json").write_text("{}")
    monkeypatch.setattr(run.reestr, "read", lambda *a, **k: [{"kind": "reg", "id": "UPR9.XG22.D2", "h": "22"}])
    assert "зарегистрирован как кандидат" in run.ref_check()[0]
    monkeypatch.setattr(run.reestr, "read", lambda *a, **k: [])
    assert run.ref_check() == []


def test_ref_cx_known_answer(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"models": [{"leaves": 200, "trees": 50, "fit_sec": 0.02, "pred_sec_sber": 0.001}, {"leaves": 220, "trees": 52, "fit_sec": 0.04}]}))
    cx = E.ref_cx([p], 1)
    assert cx["leaves"] == 210.0 and cx["trees"] == 51.0 and cx["features"] == 1.0 and cx["pred_sec"] == 0.001 and abs(cx["fit_sec"] - 0.03) < 1e-12
