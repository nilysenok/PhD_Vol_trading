"""T1S3 (G1, G4): сочетание принятых абляций и откат (не более 3 попыток), рекомендация, регистрация до расчёта, проводка кандидата. Боевой реестр тестами не пишется."""
from __future__ import annotations

import inspect
import textwrap

import pandas as pd
import pytest

from models_v2.gl3v.t1s3 import s3_run as R, s3_spec as S


@pytest.fixture(autouse=True)
def no_real_registry_writes(monkeypatch):
    """Боевой реестр тестами не пишется: запись из любого пути — отказ (нарушение 28.11, `T1/S2/NARUSHENIE.md`)."""
    def refuse(*a, **k):
        raise AssertionError("тест пишет в боевой реестр")

    monkeypatch.setattr(R.reestr, "register", refuse)
    monkeypatch.setattr(R.reestr, "record", refuse)


def steps_of(loss: dict) -> dict:
    return {c: {"loss_pct": v} for c, v in loss.items()}


def fake_run(accept: set, calls: list):
    def run(comps):
        calls.append(tuple(comps))
        return {"passed": S.name_of(tuple(comps)) in accept, "comps": "+".join(comps)}, []
    return run


def test_combination_uses_all_passed_and_stops_at_first_accepted():
    calls = []
    out = R.combos(["Aj1", "Aj2", "Bp"], steps_of({"Aj1": 0.1, "Aj2": 0.3, "Bp": 0.2}), fake_run({"Z.Aj1Aj2Bp"}, calls))
    assert calls == [("Aj1", "Aj2", "Bp")] and out[0][0]["passed"]


def test_rollback_removes_largest_own_loss_and_retries():
    calls = []
    R.combos(["Aj1", "Aj2", "Bp"], steps_of({"Aj1": 0.1, "Aj2": 0.3, "Bp": 0.2}), fake_run({"Z.Aj1Bp"}, calls))
    assert calls == [("Aj1", "Aj2", "Bp"), ("Aj1", "Bp")]  # Aj2 (потеря 0,3) убрана первой


def test_at_most_three_attempts_and_no_single_component_combination():
    calls = []
    R.combos(["Ad", "Aw", "Am", "Aj0", "Aj1"], steps_of({"Ad": 5, "Aw": 4, "Am": 3, "Aj0": 2, "Aj1": 1}), fake_run(set(), calls))
    assert len(calls) == R.MAX_Z == 3 and calls[-1] == ("Am", "Aj0", "Aj1")
    calls.clear()
    assert R.combos(["Aj1"], steps_of({"Aj1": 0.1}), fake_run(set(), calls)) == [] and calls == []  # одного шага — не сочетание


def test_mutant_rollback_removes_smallest_loss_is_caught():
    src = textwrap.dedent(inspect.getsource(R.combos)).replace('comps.remove(max(', 'comps.remove(min(', 1)
    assert "min(comps" in src
    ns = {"MAX_Z": R.MAX_Z}
    exec(src, ns)  # noqa: S102
    calls = []
    ns["combos"](["Aj1", "Aj2", "Bp"], steps_of({"Aj1": 0.1, "Aj2": 0.3, "Bp": 0.2}), fake_run({"Z.Aj1Bp"}, calls))
    assert calls[1] != ("Aj1", "Bp")  # честный тест выше на этом мутанте упал бы


def test_recommend_fewest_params_then_rarer_refit_then_lower_m17():
    prior = [{"cand": "T1S.S1", "params": 5, "refit_k": 1, "m17_simple": 0.2844}, {"cand": "T1S2.R1", "params": 5, "refit_k": 2, "m17_simple": 0.2839}]
    new = [{"cand": "Dd", "params": 3, "refit_k": 1, "m17_simple": 0.30, "passed": False}, {"cand": "Cj", "params": 6, "refit_k": 1, "m17_simple": 0.2830, "passed": True}]
    assert R.recommend(new, prior)["cand"] == "T1S2.R1"  # равенство параметров → реже переобучение
    new2 = new + [{"cand": "Z.X", "params": 4, "refit_k": 1, "m17_simple": 0.2850, "passed": True}]
    assert R.recommend(new2, prior)["cand"] == "Z.X" and not R.recommend(new2, prior)["prior"]  # меньше параметров — выигрывает, даже при худшем М17
    assert R.recommend(new, prior)["prior"] is True


def test_not_accepted_candidate_is_never_recommended():
    prior = [{"cand": "T1S.S1", "params": 5, "refit_k": 1, "m17_simple": 0.2844}]
    new = [{"cand": "Dd", "params": 3, "refit_k": 1, "m17_simple": 0.20, "passed": False}]
    assert R.recommend(new, prior)["cand"] == "T1S.S1"


def test_run_candidate_registers_before_computing(monkeypatch):
    """Регистрация (запись пар) происходит до расчёта ряда: расчёт, вызванный раньше регистрации, ронял бы тест."""
    order = []
    monkeypatch.setattr(R, "register", lambda ids, scope, role: order.append("reg"))
    monkeypatch.setattr(R, "need_registered", lambda ids, scope: order.append("need"))
    monkeypatch.setattr(R.C, "series_of", lambda sp, h, scope: order.append("calc") or pd.DataFrame())
    monkeypatch.setattr(R.C, "select", lambda base, h, kls: (_ for _ in ()).throw(RuntimeError("stop")))
    with pytest.raises(RuntimeError):
        R.run_candidate(("Aw",))
    assert order == ["reg", "need", "calc"]


def test_main_refuses_unknown_flag_without_writing(capsys):
    assert R.main(["--chek"]) == 2 and R.main([]) == 2 and R.main(["--dev", "--full"]) == 2
    assert "флаги" in capsys.readouterr().out
