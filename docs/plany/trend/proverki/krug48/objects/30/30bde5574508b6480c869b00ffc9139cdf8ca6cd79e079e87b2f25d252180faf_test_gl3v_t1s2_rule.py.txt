"""T1S2: цепочки размерностей до первого не прошедшего, сочетание и откат, рекомендация, регистрация до расчёта, проводка решения (42) и КЛ (37). Реестр боевой не трогается.
Мутанты — правка исходного текста функции и повторное исполнение: тест на мутанте обязан упасть."""
from __future__ import annotations

import inspect
import textwrap

import pandas as pd
import pytest

from models_v2.gl3v.t1s import s_tables as T1T
from models_v2.gl3v.t1s2 import s2_calc as C, s2_run as R, s2_spec as S, s2_tables as TB

@pytest.fixture(autouse=True)
def no_real_registry_writes(monkeypatch):
    """Боевой реестр тестами не пишется (поймано 28.11: мутант с «живыми» именами вызвал настоящую регистрацию): запись из любого пути — отказ."""
    def refuse(*a, **k):
        raise AssertionError("тест пишет в боевой реестр")

    monkeypatch.setattr(R.reestr, "register", refuse)
    monkeypatch.setattr(R.reestr, "record", refuse)


LOSS = {"P1": 0.10, "C1": 0.60, "R1": 0.40, "R2": 0.45, "F1": 0.20}
PARAMS = {"P1": 6, "C1": 4, "R1": 5, "R2": 5, "F1": 4}


def mutant(fn, old: str, new: str):
    src = textwrap.dedent(inspect.getsource(fn))
    assert old in src, f"в {fn.__name__} нет {old!r}"
    live = fn.__globals__

    class Ns(dict):  # имена модуля читаются «живыми» — заглушки monkeypatch видны мутанту
        def __missing__(self, key):
            return live[key]

    ns = Ns()
    exec(src.replace(old, new, 1), ns)  # noqa: S102
    return ns[fn.__name__]


def fake_candidate(monkeypatch, passes: set, calls: list):
    def run_candidate(comps, h):
        calls.append("+".join(comps))
        name = S.name_of(comps)
        ok = name in passes or (name.startswith("Z.") and name in passes)
        loss = max(LOSS.get(c, 0.0) for c in comps)
        return {"cand": name, "comps": "+".join(comps), "h": h, "passed": ok, "loss_pct": loss, "params": min(PARAMS.get(c, 9) for c in comps),
                "refit_k": 4 if "R2" in comps else 2 if "R1" in comps else 1, "m17_simple": 0.3 + loss / 100, "seconds": 0.0, "selected_kl": "KL0"}, []

    monkeypatch.setattr(R, "run_candidate", run_candidate)
    monkeypatch.setattr(C, "panel", lambda s: None)


def check_chain_and_combo(calls_of) -> None:
    """h5: P1 принят, C1 нет (дальше по C ничего), R1 принят, R2 нет, F1 принят; сочетание Z.P1R1F1 не принято → убирается R1 (потеря 0,40) → Z.P1F1 принято."""
    calls = calls_of({"P1", "R1", "F1", "Z.P1F1"})
    assert calls == ["P1", "C1", "R1", "R2", "F1", "P1+R1+F1", "P1+F1"], calls


def test_chains_stop_at_first_failed_and_combo_drops_largest_loss(monkeypatch):
    def calls_of(passes):
        calls: list = []
        fake_candidate(monkeypatch, passes, calls)
        R.run_h(5, {})
        return calls

    check_chain_and_combo(calls_of)


def test_r2_not_run_when_r1_fails_and_h1_has_no_p(monkeypatch):
    calls: list = []
    fake_candidate(monkeypatch, set(), calls)
    dec, _ = R.run_h(1, {})
    assert calls == ["C1", "R1", "F1"] and dec["recommended"]["current"] and dec["recommended"]["cand"] == "T1S.S1"
    calls.clear()
    R.run_h(5, {})
    assert calls == ["P1", "C1", "R1", "F1"]


def test_mutant_chain_without_stop_is_caught(monkeypatch):
    mut = mutant(R.run_h, 'if not step["passed"]:\n                break', 'if False:\n                break')
    monkeypatch.setattr(R, "run_h", mut)

    def calls_of(passes):
        calls: list = []
        fake_candidate(monkeypatch, passes, calls)
        R.run_h(5, {})
        return calls

    with pytest.raises(AssertionError):
        check_chain_and_combo(calls_of)


def test_mutant_combo_drops_smallest_loss_is_caught(monkeypatch):
    monkeypatch.setattr(R, "combos", mutant(R.combos, "max(comps", "min(comps"))
    calls: list = []
    fake_candidate(monkeypatch, {"P1", "R1", "F1", "Z.P1F1"}, calls)
    R.run_h(5, {})
    assert calls[-1] != "P1+F1"  # честная версия заканчивается на P1+F1 (тест выше)


def test_combo_all_fail_stops_at_single_and_single_passed_is_not_repeated(monkeypatch):
    calls: list = []
    fake_candidate(monkeypatch, {"P1", "F1"}, calls)
    dec, _ = R.run_h(5, {})
    assert calls[-2:] == ["P1+F1"] or calls[-1] == "P1+F1"
    assert [s["cand"] for s in dec["steps"]].count("P1") == 1 and dec["recommended"]["cand"] in ("P1", "F1")


def test_recommend_fewest_params_then_rarer_refit_then_m17():
    st = [{"cand": "a", "comps": "x", "passed": True, "params": 5, "refit_k": 1, "m17_simple": 0.30},
          {"cand": "b", "comps": "y", "passed": True, "params": 5, "refit_k": 4, "m17_simple": 0.31},
          {"cand": "c", "comps": "z", "passed": False, "params": 1, "refit_k": 4, "m17_simple": 0.20},
          {"cand": "d", "comps": "w", "passed": True, "params": 6, "refit_k": 4, "m17_simple": 0.25}]
    assert R.recommend(1, st)["cand"] == "b"  # c не принят; среди 5 параметров реже переобучение
    assert R.recommend(5, [s | {"passed": False} for s in st]) == {"cand": "T1-U5-K6x0", "comps": "", "current": True}


def test_mutant_recommend_prefers_more_frequent_refit_is_caught(monkeypatch):
    st = [{"cand": "a", "comps": "x", "passed": True, "params": 5, "refit_k": 1, "m17_simple": 0.30},
          {"cand": "b", "comps": "y", "passed": True, "params": 5, "refit_k": 4, "m17_simple": 0.31}]
    monkeypatch.setattr(R, "recommend", mutant(R.recommend, '-s["refit_k"]', 's["refit_k"]'))
    assert R.recommend(1, st)["cand"] != "b"


def world(monkeypatch, ev: list) -> list:
    """Один кандидат на заглушках: журнал событий реестра и расчёта; возвращает список аргументов select/decide."""
    base = pd.DataFrame({"f": [1.0]})
    seen: list = []

    def series_of(sp, h, scope):
        assert ev and ev[-1].startswith("reg "), "ряд считается до регистрации"
        ev.append("calc")
        return base

    monkeypatch.setattr(C, "series_of", series_of)
    monkeypatch.setattr(C, "select", lambda b, h, kls: (seen.append(b), ("KL0", [], b))[1])
    monkeypatch.setattr(TB, "step_row", lambda *a: {"passed": True, "m17_simple": 0.3})
    monkeypatch.setattr(R, "register", lambda ids, h, scope, role: ev.append("reg " + " ".join(ids)))
    monkeypatch.setattr(R, "need_registered", lambda *a: None)
    monkeypatch.setattr(R, "record", lambda res, h: ev.append("rec"))
    monkeypatch.setattr(R, "save", lambda *a: None)
    return seen


def test_candidate_registered_before_calc_and_calibration_on_own_series(monkeypatch):
    ev: list = []
    seen = world(monkeypatch, ev)
    R.run_candidate(("R1",), 1)
    assert ev[0].startswith("reg T1-S2-R1.KL0 T1-S2-R1.KL1") and ev.index("calc") == 1 and seen[0] is not None and len(seen) == 1
    assert ev[-1] == "rec"


def test_mutant_calibration_selected_on_other_series_is_caught(monkeypatch):
    ev: list = []
    other = pd.DataFrame({"f": [99.0]})
    seen = world(monkeypatch, ev)
    monkeypatch.setattr(R, "run_candidate", mutant(R.run_candidate, "C.select(base,", "C.select(OTHER,"))
    R.run_candidate.__globals__["OTHER"] = other
    try:
        R.run_candidate(("R1",), 1)
        assert seen[0] is other  # мутант подаёт чужой ряд
    finally:
        R.run_candidate.__globals__.pop("OTHER", None)
    assert seen[0] is not None


def test_step_row_passes_candidate_series_to_decision_not_the_base(monkeypatch):
    got: list = []
    cand, cur = pd.DataFrame({"f": [1.0]}), pd.DataFrame({"f": [2.0]})
    stub = {"n_rows": 1, "m17_simple": 0.3, "m17_exact": 0.3, "loss_pct": 0.0, "upper90_pct": 0.0, "cond_a": True, "cond_b": True, "passed": True, "B": 2000, "seed": 2811}
    monkeypatch.setattr(TB, "current_frames", lambda h: [cur])
    monkeypatch.setattr(TB.TB, "decide", lambda sel, h: (got.append(sel), stub)[1])
    monkeypatch.setattr(TB.TB, "loss_pct", lambda a, b, h, w="dev": 0.0)
    monkeypatch.setattr(TB, "stability", lambda *a: {"years_ok": 5, "n_years": 5, "tickers_ok": 17, "n_tickers": 17})
    TB.step_row("F1", ("F1",), 1, S.build(1, ("F1",)), "KL1", cand, 0.1)
    assert got[0] is cand
    monkeypatch.setattr(TB, "step_row", mutant(TB.step_row, "**TB.decide(sel, h)", "**TB.decide(base, h)"))
    got.clear()
    TB.step_row("F1", ("F1",), 1, S.build(1, ("F1",)), "KL1", cand, 0.1)
    assert got[0] is not cand  # мутант «база правила — текущая простейшая вместо ряда кандидата/точной» виден


def test_decision_base_is_exact_not_current(monkeypatch):
    """(59): правило (42) читает кадры точной версии (FINAL + КЛ1) через `t1s.s_tables.exact_frames`, а не текущую простейшую."""
    assert T1T.S.EXACT == S.EXACT == ("T1-FULL-FINAL", "KL1")
    src = inspect.getsource(T1T.decide)
    assert "exact_frames(h," in src and "s0_frames" not in src


def test_unknown_flag_refused_and_full_time_refuse_without_dev(monkeypatch, tmp_path):
    assert R.main(["--help"]) == 2 and R.main(["--dev", "--full"]) == 2 and R.main([]) == 2
    monkeypatch.setattr(R, "DEC", tmp_path / "none.json")
    monkeypatch.setattr(R, "register", lambda *a: (_ for _ in ()).throw(AssertionError("регистрация без dev")))
    assert R.run_full() == 2 and R.run_time() == 2


def test_real_registry_write_is_refused_inside_tests():
    with pytest.raises(AssertionError):
        R.register([f"{S.PFX}R1.KL0"], 1, "dev", "select")


def test_need_registered_accepts_only_current_or_declared_legacy_sha(monkeypatch):
    row = lambda sha, card=None: [{"kind": "reg", "id": "T1-S2-R1.KL0", "h": "1", "scope": "dev", "code_sha": sha, "params_sha": card or S.card_sha()}]  # noqa: E731
    for sha, ok in ((S.code_sha(), True), (S.LEGACY_CODE_SHA[0], True), (S.LEGACY_CODE_SHA[1], True), ("f" * 64, False)):
        monkeypatch.setattr(R.reestr, "read", lambda sha=sha: row(sha))
        if ok:
            R.need_registered(["T1-S2-R1.KL0"], 1, "dev")
        else:
            with pytest.raises(SystemExit):
                R.need_registered(["T1-S2-R1.KL0"], 1, "dev")
    monkeypatch.setattr(R.reestr, "read", lambda: row(S.code_sha(), "0" * 64))
    with pytest.raises(SystemExit):
        R.need_registered(["T1-S2-R1.KL0"], 1, "dev")


def test_need_registered_refuses_when_code_or_card_changed(monkeypatch):
    monkeypatch.setattr(S, "code_sha", lambda: "0" * 64)
    monkeypatch.setattr(R.reestr, "read", lambda: [{"kind": "reg", "id": "T1-S2-R1.KL0", "h": "1", "scope": "dev", "code_sha": "a" * 64, "params_sha": S.card_sha()}])
    with pytest.raises(SystemExit):
        R.need_registered([f"{S.PFX}R1.KL0"], 1, "dev")
    with pytest.raises(SystemExit):
        R.need_registered([f"{S.PFX}NOPE.KL0"], 1, "dev")  # не зарегистрирована
