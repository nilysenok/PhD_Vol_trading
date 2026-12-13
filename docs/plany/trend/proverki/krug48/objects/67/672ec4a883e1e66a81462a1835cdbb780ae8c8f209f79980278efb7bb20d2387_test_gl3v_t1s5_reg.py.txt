"""T1S5: регистрация до счёта (порядок на заглушках; мутант «регистрация после счёта» ловится), ряды не раньше регистрации, карточка и N, у каждой версии есть скачок (101),
рекомендация и сочетание. Боевой реестр тестами не пишется: запись из любого пути — отказ."""
from __future__ import annotations

import datetime as dt
import inspect
import json
import textwrap

import pandas as pd
import pytest

from models_v2.gl3v.t1s5 import run as R, spec as S


@pytest.fixture(autouse=True)
def no_real_registry_writes(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("тест пишет в боевой реестр")

    monkeypatch.setattr(R.reestr, "register", refuse)
    monkeypatch.setattr(R.reestr, "record", refuse)


def mutant(fn, old: str, new: str):
    src = textwrap.dedent(inspect.getsource(fn))
    assert old in src, f"в {fn.__name__} нет {old!r}"
    live = fn.__globals__

    class Ns(dict):
        def __missing__(self, key):
            return live[key]

    ns = Ns()
    exec(src.replace(old, new, 1), ns)  # noqa: S102
    return ns[fn.__name__]


def test_test_registry_guard_refuses_real_write():
    with pytest.raises(AssertionError):
        R.reestr.register("x", "T1", "S5", "dev", "a", "b", h=1)
    with pytest.raises(AssertionError):
        R.reestr.record("x", 0.1, h=1)


# ---- спецификации ----
def test_pair_counts_and_params_known_answer():
    assert [len(S.ids_of(c, S.build((c,)))) for c in S.SINGLES] == [2, 6, 6]
    sp = S.build(())
    assert S.n_params(sp, "KL1") == 6 and S.n_components(sp, "KL1") == 2 and S.refits(2) == 5
    e1, r3 = S.build(("E1",)), S.build(("R3",))
    assert (S.n_params(e1, "KL1"), S.n_components(e1, "KL1"), S.n_slopes(e1)) == (5, 2, 3)
    assert (S.n_params(r3, "KL1"), S.n_components(r3, "KL1"), S.refits(3)) == (6, 2, 3)
    assert S.name_of(("K1", "E1")) == "Z.K1E1" and S.comps_of("Z.K1E1") == ("K1", "E1") and S.comps_of("E1") == ("E1",)
    assert 2 + 6 + 6 + 6 == 20 <= S.POTOLOK_N  # верхняя граница dev по карточке (K1 2 пары, E1 6, R3 6, Kc ≤ 6)


def test_every_version_has_jump_term_rule_101():
    for comps in [(), ("K1",), ("E1",), ("R3",), ("K1", "E1"), ("E1", "R3"), ("K1", "R3"), ("K1", "E1", "R3")]:
        assert S.has_jump(S.build(comps).regs), comps
    mut = mutant(S.has_jump, "r.startswith(\"J\")", "False")
    assert not mut(S.BASE_REGS)


def test_k1_has_no_calibration_layer_and_kl1_never_applied_over_k1():
    for comps in [("K1",), ("K1", "E1"), ("K1", "R3"), ("K1", "E1", "R3")]:
        sp = S.build(comps)
        assert sp.kls == ("KL0",) and sp.sig
    assert S.apply(S.BASE, "K1").kls != S.BASE.kls  # мутант «КЛ1 поверх K1» — kls не сбрасывается — отличается
    bad = mutant(S.apply, 'replace(sp, sig=True, kls=("KL0",))', "replace(sp, sig=True)")
    assert bad(S.BASE, "K1").kls == S.COMMON  # тест выше падал бы на мутанте


# ---- порядок регистрации и счёта ----
def fake_step(comps: tuple, passes: set, loss: dict) -> dict:
    name = S.name_of(comps)
    sp = S.build(comps)
    return {"cand": name, "comps": "+".join(comps), "passed": name in passes, "loss_pct": max([loss.get(c, 0.0) for c in comps] or [0.0]), "upper90_pct": 0.5,
            "params": S.n_params(sp, "KL0" if sp.sig else "KL1"), "components": 1 if sp.sig else 2, "refits": S.refits(sp.k), "m17_simple": 0.284, "selected_kl": "KL0",
            "r1_loss_pct": 0.0, "r1_upper90_pct": 0.0, "diag_kl": "KL1", "diag_m17": 0.283}


def flow(monkeypatch, tmp_path, passes: set, run_dev=None, loss=None) -> list:
    ev, regs = [], set()
    monkeypatch.setattr(R.S, "DOCS", tmp_path)
    monkeypatch.setattr(R, "DEC", tmp_path / "decision.json")
    monkeypatch.setattr(R, "INP", tmp_path / "inputs.json")
    monkeypatch.setattr(R.C, "panel", lambda scope: None)
    monkeypatch.setattr(R, "register", lambda ids, scope, role: (ev.append(("reg", tuple(ids))), regs.update(ids)))

    def run_candidate(comps):
        name = S.name_of(comps)
        ids = S.ids_of(name, S.build(comps))
        assert set(ids) <= regs, f"счёт {name} до регистрации {ids}"
        ev.append(("calc", name))
        return fake_step(comps, passes, loss or {}), [], [], []

    monkeypatch.setattr(R, "run_candidate", run_candidate)
    monkeypatch.setattr(R, "r1_row", lambda: fake_step((), {"R1"}, {}) | {"cand": "R1", "passed": True, "components": 2})
    monkeypatch.setattr(R.TB, "position_row", lambda label, fr: {"cand": label})
    monkeypatch.setattr(R.TB, "r1_frames", lambda kl: [None])
    monkeypatch.setattr(R.TB, "control_row", lambda sid: {"cand": sid})
    monkeypatch.setattr(R.pd, "read_parquet", lambda path: None)
    monkeypatch.setattr(R, "inputs", lambda: {})
    (run_dev or R.run_dev)()
    return ev


def test_registration_precedes_calculation(monkeypatch, tmp_path):
    ev = flow(monkeypatch, tmp_path, set())
    assert [k for k, _ in ev] == ["reg", "reg", "reg", "calc", "calc", "calc"] and [n for k, n in ev if k == "calc"] == ["K1", "E1", "R3"]


def test_mutant_registration_after_calculation_is_caught(monkeypatch, tmp_path):
    bad = mutant(R.run_dev, 'register(S.ids_of(c, S.build((c,))), "dev", "select")', "pass")
    with pytest.raises(AssertionError):
        flow(monkeypatch, tmp_path, set(), run_dev=bad)


def test_combination_registered_before_its_calculation_and_rolls_back(monkeypatch, tmp_path):
    loss = {"K1": 0.1, "E1": 0.4, "R3": 0.2}
    # принято K1, E1, R3; Kc из трёх не прошло → без E1 (наибольшая одиночная потеря) → K1 + R3 прошло
    ev = flow(monkeypatch, tmp_path, {"K1", "E1", "R3", "Z.K1R3"}, loss=loss)
    calcs = [n for k, n in ev if k == "calc"]
    assert calcs == ["K1", "E1", "R3", "Z.K1E1R3", "Z.K1R3"]
    assert [i for i, (k, _) in enumerate(ev) if k == "reg"][3:] == [6, 8]  # Kc регистрируется непосредственно перед своим счётом
    assert [k for k, _ in ev[6:]] == ["reg", "calc", "reg", "calc"]
    dec = json.loads((tmp_path / "decision.json").read_text(encoding="utf-8"))["h1"]
    assert dec["recommended"]["cand"] == "E1"  # меньше параметров (5)


def test_no_combination_when_fewer_than_two_passed(monkeypatch, tmp_path):
    assert [n for k, n in flow(monkeypatch, tmp_path, {"E1"}) if k == "calc"] == ["K1", "E1", "R3"]


def test_recommend_known_answer_order_43():
    r1 = {"cand": "R1", "passed": True, "params": 6, "components": 2, "refits": 5, "m17_simple": 0.2839}
    k1 = {"cand": "K1", "passed": True, "params": 6, "components": 1, "refits": 5, "m17_simple": 0.2850}
    e1 = {"cand": "E1", "passed": True, "params": 5, "components": 2, "refits": 5, "m17_simple": 0.2860}
    r3 = {"cand": "R3", "passed": False, "params": 6, "components": 2, "refits": 3, "m17_simple": 0.2830}
    assert R.recommend([r1, r3])["cand"] == "R1" and R.recommend([r1, r3])["exhausted"]
    assert R.recommend([r1, k1, r3])["cand"] == "K1" and not R.recommend([r1, k1])["exhausted"]
    assert R.recommend([r1, k1, e1])["cand"] == "E1"
    bad = mutant(R.recommend, "s[\"params\"], s[\"components\"]", "s[\"components\"], s[\"params\"]")
    assert bad([r1, k1, e1])["cand"] != "E1"


def test_unregistered_candidate_refuses_before_any_calculation(monkeypatch):
    monkeypatch.setattr(R.reestr, "read", lambda *a, **k: [])
    monkeypatch.setattr(R.C, "series_of", lambda *a: (_ for _ in ()).throw(AssertionError("счёт без регистрации")))
    with pytest.raises(SystemExit):
        R.run_candidate(("E1",))


def test_need_registered_refuses_stale_code_or_card(monkeypatch):
    ids = S.ids_of("E1", S.build(("E1",)))
    ok = [{"kind": "reg", "id": i, "h": "1", "scope": "dev", "code_sha": S.code_sha(), "params_sha": S.card_sha()} for i in ids]
    monkeypatch.setattr(R.reestr, "read", lambda *a, **k: ok)
    R.need_registered(ids, "dev")
    for key in ("code_sha", "params_sha"):
        stale = [dict(r) for r in ok]
        stale[0][key] = "0" * 64
        monkeypatch.setattr(R.reestr, "read", lambda *a, _s=stale, **k: _s)
        with pytest.raises(SystemExit):
            R.need_registered(ids, "dev")


def test_unknown_flag_refuses_without_write(tmp_path, monkeypatch):
    monkeypatch.setattr(R.S, "DOCS", tmp_path)
    assert R.main(["--dev2"]) == 2 and R.main([]) == 2 and R.main(["--dev", "--full"]) == 2 and not list(tmp_path.iterdir())


# ---- реальные ряды и реестр: только чтение ----
def _own() -> list:
    return [r for r in R.reestr.read() if r["kind"] == "reg" and r["id"].startswith(S.PFX)]


def parse(fname: str) -> tuple:
    parts = fname[: -len(".parquet")].split(".")
    return ".".join(parts[1:-3]), parts[-3], parts[-2], int(parts[-1][1:])


def test_parse_known_answer():
    assert parse("T1s5.E1.KL1.dev.h1.parquet") == ("E1", "KL1", "dev", 1) and parse("T1s5.Z.K1R3.KL0.full.h1.parquet") == ("Z.K1R3", "KL0", "full", 1)


def test_series_files_registered_before_written():
    files = sorted(S.OUT.glob("T1s5.*.parquet"))
    if not files:
        pytest.skip("рядов листа ещё нет (до счёта)")
    reg = {r["id"]: r["time"] for r in _own()}
    for f in files:
        name, _, window, _h = parse(f.name)
        rid = f"{S.PFX}F{name}" if window == "full" else f"{S.PFX}{name}.KL0"
        assert rid in reg, f"{f.name}: нет регистрации {rid}"
        assert dt.datetime.fromtimestamp(f.stat().st_mtime) >= dt.datetime.fromisoformat(reg[rid]), f.name


def test_registrations_carry_current_card_and_n_within_bound():
    own = _own()
    if not own:
        pytest.skip("регистраций листа ещё нет")
    assert len(own) <= S.POTOLOK_N and {r["h"] for r in own} == {"1"}
    assert all(r["params_sha"] == S.card_sha() for r in own), "карточка изменена после регистрации"
    assert not [r for r in own if r["id"].startswith(f"{S.PFX}R1")]  # R1 из S4 заново не регистрируется
