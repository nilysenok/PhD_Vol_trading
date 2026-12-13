"""T1S: правило (42) через `stat`, остановка лестницы на первой не прошедшей, регистрация до расчёта, запуск. Боевой реестр не трогается."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import m17_extra
from models_v2.gl3v.t1s import s_calc as C, s_run as R, s_spec as S, s_tables as TB


def keys_frame(h: int, f_mult: float = 1.0, seed: int = 5) -> pd.DataFrame:
    """Кадр на ключах строгого dev (дата, бумага); rv общий, прогноз = rv·exp(шум)·f_mult."""
    k = m17_extra.strict_keys(h).to_frame(index=False)
    k.columns = ["date", "ticker"]
    rng = np.random.default_rng(seed)
    rv = np.exp(rng.standard_normal(len(k)) * 0.4 - 6)
    k["rv"] = rv
    k["f"] = rv * np.exp(rng.standard_normal(len(k)) * 0.3) * f_mult
    k["tp"] = k["date"] + pd.Timedelta(days=h)
    return k


def test_decide_identical_series_passes_and_clearly_worse_fails(monkeypatch):
    ex = keys_frame(1)
    monkeypatch.setattr(TB, "exact_frames", lambda h, w: [ex])
    ok = TB.decide(ex.copy(), 1)
    assert ok["passed"] is True and abs(ok["loss_pct"]) < 1e-12 and ok["cond_a"] and ok["cond_b"]
    bad = TB.decide(ex.assign(f=ex["f"] * 1.5), 1)
    assert bad["passed"] is False and not bad["cond_a"] and bad["loss_pct"] > 0.5 and bad["B"] == 2000 and bad["seed"] == 2811


def test_decide_requires_both_conditions(monkeypatch):
    ex = keys_frame(1)
    monkeypatch.setattr(TB, "exact_frames", lambda h, w: [ex])
    mk = lambda a, b: {"m17_simple": 1.0, "m17_exact": 1.0, "loss_pct": 0.1, "upper90_pct": 2.0, "B": 2000, "cond_a": a, "cond_b": b, "accepted": a and b}
    for a, b, want in ((True, False, False), (False, True, False), (True, True, True)):
        monkeypatch.setattr(TB.boot, "ni_upper", lambda *x, a=a, b=b, **k: mk(a, b))
        assert TB.decide(ex, 1)["passed"] is want


def _fake_world(monkeypatch, passes: list, picks: dict):
    """Лестница на заглушках: расчёт ряда и решения подменены, реестр — запись вызовов. Возвращает журнал событий."""
    ev: list = []
    base = keys_frame(1)

    def series_of(cand, h, scope):
        assert ev and ev[-1].startswith("reg ") and f"{S.PFX}{cand}.KL0" in ev[-1], "ряд считается до регистрации ступени"
        ev.append(f"calc {cand}")
        return base

    state = {"i": -1}

    def decide(sel, h):
        state["i"] += 1
        p = passes[state["i"]]
        return {"n_rows": 1, "m17_simple": 0.3, "m17_exact": 0.3, "loss_pct": 0.0, "upper90_pct": 0.0, "cond_a": p, "cond_b": p, "passed": p, "B": 2000, "seed": 2811}

    seq = iter(picks)  # выбранная КЛ по очереди вызовов dev_rows (ступени, которые реально считаются)

    def dev_rows(b, alts, h):
        return [{"variant": v, "M17": 0.3, "M17_KL0": 0.31, "window": "dev"} for v in alts], next(seq)

    monkeypatch.setattr(C, "panel", lambda s: None)
    monkeypatch.setattr(C, "series_of", series_of)
    monkeypatch.setattr(C, "calibrate", lambda df, h, kl: df)
    monkeypatch.setattr(C, "dev_rows", dev_rows)
    monkeypatch.setattr(TB, "s0_frames", lambda h, w: [base])
    monkeypatch.setattr(TB, "decide", decide)
    monkeypatch.setattr(TB, "loss_pct", lambda a, b, h, w="dev": 0.0)
    monkeypatch.setattr(R, "register", lambda ids, h, scope, role: ev.append("reg " + " ".join(ids)))
    monkeypatch.setattr(R, "need_registered", lambda *a: None)
    monkeypatch.setattr(R, "record", lambda res, h: ev.append("rec"))
    monkeypatch.setattr(R, "save", lambda *a: None)
    return ev


def test_ladder_stops_at_first_failed_step_and_registers_before_calc(monkeypatch):
    ev = _fake_world(monkeypatch, [True, False], ["KL0", "KL0"])
    dec, _ = R.run_h(1, {})
    assert [s["cand"] for s in dec["steps"]] == ["S1", "S2", "S3"] and dec["steps"][1].get("status", "").startswith("совпадает")
    assert dec["simplest"] == "S1" and dec["stopped_at"] == "S3"
    assert not any("S4" in e for e in ev)  # S4 не регистрируется и не считается после первой не прошедшей
    assert ev.index("reg T1-S-S3.KL0 " + " ".join(f"T1-S-S3.{v}" for v in S.COMMON)) < ev.index("calc S3")


def test_ladder_all_pass_goes_down_to_s4_and_s2_only_if_kl4_chosen(monkeypatch):
    _fake_world(monkeypatch, [True, True, True], ["KL0", "KL0", "KL0"])
    dec, _ = R.run_h(5, {})
    assert dec["simplest"] == "S4" and dec["stopped_at"] is None and [s["cand"] for s in dec["steps"]] == ["S1", "S2", "S3", "S4"]
    _fake_world(monkeypatch, [True, True, True, True], ["KL4", "KL0", "KL0", "KL0"])
    dec2, _ = R.run_h(5, {})
    assert [s["cand"] for s in dec2["steps"]] == ["S1", "S2", "S3", "S4"] and dec2["steps"][1].get("selected_kl") == "KL0" and dec2["steps"][1]["cand"] == "S2"


def test_first_step_failed_keeps_current_simple_s0(monkeypatch):
    _fake_world(monkeypatch, [False], ["KL0"])
    dec, _ = R.run_h(1, {})
    assert dec["simplest"] == "S0" and dec["stopped_at"] == "S1" and len(dec["steps"]) == 1


def test_unknown_flag_refused_and_full_does_not_register_without_dev(monkeypatch, tmp_path):
    assert R.main(["--help"]) == 2 and R.main(["--dev", "--full"]) == 2 and R.main([]) == 2
    monkeypatch.setattr(R, "DEC", tmp_path / "none.json")
    monkeypatch.setattr(R, "register", lambda *a: (_ for _ in ()).throw(AssertionError("регистрация без dev")))
    assert R.run_full() == 0


def test_full_skipped_when_simplest_is_s0(monkeypatch, tmp_path):
    d = tmp_path / "decision.json"
    d.write_text(json.dumps({"h1": {"simplest": "S0", "steps": []}, "h5": {"simplest": "S0", "steps": []}}))
    monkeypatch.setattr(R, "DEC", d)
    monkeypatch.setattr(R, "register", lambda *a: (_ for _ in ()).throw(AssertionError("full не нужен")))
    assert R.run_full() == 0


def test_need_registered_refuses_when_code_changed(monkeypatch):
    monkeypatch.setattr(S, "code_sha", lambda: "0" * 64)
    with pytest.raises(SystemExit):
        R.need_registered([f"{S.PFX}S1.KL0"], 1, "dev")
