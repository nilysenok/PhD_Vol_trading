"""T1S4 (G1): цепочки размерностей до первого не прошедшего, база не прошла — цепочки нет, сочетание и откат, рекомендация, регистрация до расчёта. Реестр боевой не трогается.
Мутанты — правка исходного текста функции и повторное исполнение: тест на мутанте обязан упасть."""
from __future__ import annotations

import inspect
import textwrap

import pandas as pd
import pytest

from models_v2.gl3v.t1s3 import s3_calc as C
from models_v2.gl3v.t1s4 import s4_run as R, s4_spec as S, s4_tables as TB


@pytest.fixture(autouse=True)
def no_real_registry_writes(monkeypatch):
    """Боевой реестр тестами не пишется: запись из любого пути — отказ."""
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


def fake_step(h: int, comps: tuple, passes: set) -> dict:
    name = S.name_of(h, comps)
    loss = max([LOSS.get(c, 0.0) for c in comps] or [0.0])
    return {"cand": name, "comps": "+".join(comps), "h": h, "passed": name in passes, "loss_pct": loss, "params": min([PARAMS.get(c, 9) for c in comps] or [22 if h == 5 else 6]),
            "refit_k": 4 if "R2" in comps else 2 if "R1" in comps else 1, "m17_simple": 0.3 + loss / 100, "selected_kl": "KL0"}


def fake(monkeypatch, passes: set, calls: list) -> None:
    def run_candidate(comps, h):
        calls.append("+".join(comps) or S.BASE_NAME[h])
        return fake_step(h, comps, passes), []

    monkeypatch.setattr(R, "run_candidate", run_candidate)
    monkeypatch.setattr(R, "base_h1", lambda: (fake_step(1, (), passes), []))
    monkeypatch.setattr(TB, "control_row", lambda h, sid: {"cand": sid})


def h5_calls(monkeypatch, passes: set, run=None) -> list:
    calls: list = []
    fake(monkeypatch, passes, calls)
    (run or R.run_h)(5)
    return calls


def check_chain_and_combo(monkeypatch) -> None:
    """h5: P1 принят, C1 нет, R1 принят, R2 нет, F1 принят; Z.P1R1F1 не принято → убирается R1 (потеря 0,40) → Z.P1F1 принято."""
    calls = h5_calls(monkeypatch, {"Cjfe", "P1", "R1", "F1", "Z.P1F1"})
    assert calls == ["Cjfe", "P1", "C1", "R1", "R2", "F1", "P1+R1+F1", "P1+F1"], calls


def test_chains_stop_at_first_failed_and_combo_drops_largest_loss(monkeypatch):
    check_chain_and_combo(monkeypatch)


def test_h1_base_is_not_recomputed_and_chain_is_c_r_f(monkeypatch):
    calls: list = []
    fake(monkeypatch, {"Cj"}, calls)
    dec, _ = R.run_h(1)
    assert calls == ["C1", "R1", "F1"] and dec["recommended"]["cand"] == "Cj" and not dec["recommended"]["exact"]


def test_h5_base_fails_no_chain_and_recommended_is_exact(monkeypatch):
    calls: list = []
    fake(monkeypatch, set(), calls)
    dec, _ = R.run_h(5)
    assert calls == ["Cjfe"] and dec["recommended"] == {"cand": S.FINAL_ID, "comps": "", "exact": True}


def test_mutant_run_h_chain_after_failed_base_is_caught(monkeypatch):
    mut = mutant(R.run_h, 'if step["passed"]:', "if True:")
    with pytest.raises(AssertionError):
        calls = h5_calls(monkeypatch, set(), mut)
        assert calls == ["Cjfe"]


def test_mutant_chain_without_stop_is_caught(monkeypatch):
    mut = mutant(R.run_h, 'if not st["passed"]:\n                    break', 'if False:\n                    break')
    monkeypatch.setattr(R, "run_h", mut)
    with pytest.raises(AssertionError):
        check_chain_and_combo(monkeypatch)


def test_mutant_combo_drops_smallest_loss_is_caught(monkeypatch):
    monkeypatch.setattr(R, "combos", mutant(R.combos, "max(comps", "min(comps"))
    calls = h5_calls(monkeypatch, {"Cjfe", "P1", "R1", "F1", "Z.P1F1"})
    assert calls[-1] != "P1+F1"


def test_recommend_fewest_params_then_rarer_refit_then_m17():
    st = [{"cand": "a", "comps": "x", "passed": True, "params": 5, "refit_k": 1, "m17_simple": 0.30},
          {"cand": "b", "comps": "y", "passed": True, "params": 5, "refit_k": 4, "m17_simple": 0.31},
          {"cand": "c", "comps": "z", "passed": False, "params": 1, "refit_k": 4, "m17_simple": 0.20},
          {"cand": "d", "comps": "w", "passed": True, "params": 6, "refit_k": 4, "m17_simple": 0.25}]
    assert R.recommend(1, st)["cand"] == "b"
    assert R.recommend(5, [s | {"passed": False} for s in st]) == {"cand": S.FINAL_ID, "comps": "", "exact": True}


def test_mutant_recommend_prefers_more_params_or_frequent_refit_is_caught(monkeypatch):
    st = [{"cand": "a", "comps": "x", "passed": True, "params": 5, "refit_k": 1, "m17_simple": 0.30},
          {"cand": "b", "comps": "y", "passed": True, "params": 5, "refit_k": 4, "m17_simple": 0.31},
          {"cand": "d", "comps": "w", "passed": True, "params": 22, "refit_k": 4, "m17_simple": 0.25}]
    orig = R.recommend
    for old, new in (('-s["refit_k"]', 's["refit_k"]'), ('s["params"],', '-s["params"],')):
        monkeypatch.setattr(R, "recommend", mutant(orig, old, new))
        assert R.recommend(1, st)["cand"] != "b"


def events(monkeypatch, run) -> list:
    """Один кандидат на заглушках: журнал событий регистрации и расчёта."""
    ev: list = []
    base = pd.DataFrame({"f": [1.0]})

    def series_of(sp, h, scope):
        assert ev and ev[-1] == "need", "ряд считается до регистрации"
        ev.append("calc")
        return base

    monkeypatch.setattr(C, "series_of", series_of)
    monkeypatch.setattr(C, "select", lambda b, h, kls: ("KL0", [], b))
    monkeypatch.setattr(TB, "step_row", lambda *a: {"passed": True, "m17_simple": 0.3})
    monkeypatch.setattr(R, "register", lambda ids, h, scope, role: ev.append("reg"))
    monkeypatch.setattr(R, "need_registered", lambda ids, h, scope: ev.append("need"))
    monkeypatch.setattr(R, "save", lambda *a: ev.append("save"))
    monkeypatch.setattr(R, "record", lambda *a: ev.append("record"))
    run((), 5)
    return ev


def test_registration_precedes_calculation_and_result_follows(monkeypatch):
    assert events(monkeypatch, R.run_candidate) == ["reg", "need", "calc", "save", "record"]


def test_mutant_calculation_before_registration_is_caught(monkeypatch):
    mut = mutant(R.run_candidate, "    register(ids, h, \"dev\", \"select\")\n    need_registered(ids, h, \"dev\")\n    base = C.series_of(sp, h, \"dev\")",
                 "    base = C.series_of(sp, h, \"dev\")\n    register(ids, h, \"dev\", \"select\")\n    need_registered(ids, h, \"dev\")")
    with pytest.raises(AssertionError):
        events(monkeypatch, mut)


def test_need_registered_refuses_changed_code_or_card(monkeypatch):
    row = {"id": "T1-S4-X.KL0", "kind": "reg", "h": "5", "scope": "dev", "code_sha": S.code_sha(), "params_sha": S.card_sha()}
    monkeypatch.setattr(R.reestr, "read", lambda: [row])
    R.need_registered(["T1-S4-X.KL0"], 5, "dev")
    for bad in ({"code_sha": "0"}, {"params_sha": "0"}):
        monkeypatch.setattr(R.reestr, "read", lambda bad=bad: [row | bad])
        with pytest.raises(SystemExit):
            R.need_registered(["T1-S4-X.KL0"], 5, "dev")
    monkeypatch.setattr(R.reestr, "read", lambda: [])
    with pytest.raises(SystemExit):
        R.need_registered(["T1-S4-X.KL0"], 5, "dev")


def test_unknown_flag_refuses_without_write(monkeypatch, capsys):
    monkeypatch.setattr(R, "run_dev", lambda: pytest.fail("запуск при неизвестном флаге"))
    assert R.main(["--chek"]) == 2 and R.main([]) == 2 and R.main(["--dev", "--full"]) == 2
