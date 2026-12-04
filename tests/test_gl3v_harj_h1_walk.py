"""HARJ-H1: обход снизу вверх, допуск, порядок (Т2, Т3, Т7, Т9), регистрация до счёта и проверки только чтением (Т10). Мутанты — источник-копии с одной подложенной правкой."""
from __future__ import annotations

import dataclasses
import hashlib
import re
from types import SimpleNamespace

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.harj_h1 import kit, reg, run, spec as S, walk as W

WALK, RUN, REG = "models_v2.gl3v.harj_h1.walk", "models_v2.gl3v.harj_h1.run", "models_v2.gl3v.harj_h1.reg"
FULL = {"1a": 0.52, "1b": 0.47, "1v": 0.42, "2": 0.375, "3": 0.373, "4": 0.372, "5": 0.371, "6": 0.3737}  # 1б — первая прошедшая; argmin — 5; 1в тоже проходит


def prop_walk(walk_fn):
    """Первая снизу прошедшая ступень — 1б; запись выбора до любого следующего full; full ступеней выше выбранной в обходе не считается; выбор не argmin."""
    trace = []
    def full_of(s):
        trace.append(("full", s.n))
        return FULL[s.n]
    def on_select(s, q):
        trace.append(("select", s.n))
    chosen, done = walk_fn(list(S.STEPS), full_of, S.GOAL, on_select, lambda s: True)
    assert chosen is not None and chosen.n == "1b", f"выбрана {chosen}"
    assert trace == [("full", "1a"), ("full", "1b"), ("select", "1b")], trace
    assert set(done) == {"1a", "1b"}


def test_walk_first_passing_step_bottom_up():
    prop_walk(W.walk)


def test_walk_skips_not_admitted_and_returns_none_when_nobody_passes():
    ch, done = W.walk(list(S.STEPS), lambda s: 0.9, S.GOAL, lambda s, q: pytest.fail("выбор не должен записываться"), lambda s: True)
    assert ch is None and len(done) == len(S.STEPS)
    ch, done = W.walk(list(S.STEPS), lambda s: FULL[s.n], S.GOAL, lambda s, q: None, lambda s: s.n != "1b")
    assert ch.n == "1v" and "1b" not in done


@pytest.mark.parametrize("tag,old,new", [
    ("argmin", "        if q <= gate:\n            on_select(s, q)\n            return s, done\n    return None, done",
     "    best = min(done, key=done.get)\n    on_select(S.BY_N[best], done[best])\n    return S.BY_N[best], done"),
    ("no_stop", "            on_select(s, q)\n            return s, done", "            on_select(s, q)"),
    ("all_full_before_select", "    done = {}\n    for s in steps:\n        if not is_admitted(s):\n            continue\n        q = full_of(s)",
     "    done = {}\n    pre = {s.n: full_of(s) for s in steps if is_admitted(s)}\n    for s in steps:\n        if not is_admitted(s):\n            continue\n        q = pre[s.n]"),
    ("gate_inverted", "if q <= gate:", "if q >= gate:"),
])
def test_walk_mutants_caught(tag, old, new):
    mod = kit.load_mutant(WALK, old, new, tag)
    with pytest.raises((AssertionError, KeyError, ValueError)):
        prop_walk(mod.walk)


def _dev_frame(f=1e-4):
    return pd.DataFrame({"f": [f, 2 * f]})


def test_admission_conditions_and_k9_or_no_jump_refused():
    s = S.BY_N["5"]
    assert W.admission(s, _dev_frame(), True, True)["admitted"]
    assert not W.admission(dataclasses.replace(s, k=9), _dev_frame(), True, True)["admitted"]  # одна оценка на старте / k > 2
    assert not W.admission(dataclasses.replace(s, skachki=0), _dev_frame(), True, True)["admitted"]  # без скачков
    assert not W.admission(s, _dev_frame(), False, True)["admitted"]  # не в реестре
    assert not W.admission(s, _dev_frame(), True, False)["admitted"]  # PIT
    assert not W.admission(s, _dev_frame(-1e-4), True, True)["admitted"]  # прогноз не положителен
    assert not W.admission(s, _dev_frame(float("nan")), True, True)["admitted"]
    assert not W.admission(s, None, True, True)["admitted"]


def test_admission_does_not_depend_on_full_numbers():
    import inspect

    assert list(inspect.signature(W.admission).parameters) == ["step", "dev", "registered", "pit_ok"]  # числа full в допуск не передаются


def test_corridor_note_names_nearest_above_and_below():
    full = {"1v": 0.4217, "2": 0.3754, "6": 0.4900}
    txt = W.corridor_note(S.BY_N["1v"], 0.4217, full)
    assert "вне коридора" in txt and "ближайшая сверху: H1-6" in txt and "ближайшая снизу: H1-2" in txt  # сама выбранная в соседи не попадает
    assert "в коридоре" in W.corridor_note(S.BY_N["1b"], 0.47, {"1b": 0.47})


def _card_table() -> list:
    txt = S.CARD.read_text(encoding="utf-8")
    block = re.search(r"```csv lestnica\n(.*?)```", txt, re.S).group(1).strip().splitlines()[1:]
    return [r.split(";") for r in block if r.startswith("h1;")]


def test_steps_equal_card_appendix_machine_readable():
    rows = _card_table()
    assert len(rows) == len(S.STEPS) == 8
    for r, s in zip(rows, S.STEPS):
        _, n, forma, kal, svob, k, skachki, wm, param, ozhid = r
        assert (n, forma, kal, svob, int(k), int(skachki), int(wm), int(param), ozhid) == (s.n, s.form, s.kal, s.svob, s.k, s.skachki, s.wm, s.param, s.ozhid), n


def prop_one_change(steps):
    for a, b in zip(steps, steps[1:]):
        diff = [i for i, (x, y) in enumerate(zip(a.fields, b.fields)) if x != y]
        assert len(diff) == 1, f"{a.n} → {b.n}: изменено полей {len(diff)}"


def test_adjacent_steps_differ_by_exactly_one_field():
    prop_one_change(S.STEPS)
    bad = list(S.STEPS)
    bad[4] = dataclasses.replace(bad[4], kal="KL1")  # ступень 3 с КЛ1: две правки против 2 (fe и КЛ)
    with pytest.raises(AssertionError):
        prop_one_change(bad)


def test_expectation_parsing_and_hit():
    assert S.expectation(S.BY_N["1a"]) == (0.37, 0.50) and S.expectation(S.BY_N["1v"]) == (0.42172, 0.42172)
    assert S.expectation_hit(S.BY_N["1v"], 0.421720) and not S.expectation_hit(S.BY_N["1v"], 0.43) and S.expectation_hit(S.BY_N["3"], 0.375)


# ---- регистрация до счёта и проверки только чтением (Т10) ----
@pytest.fixture()
def tmp_reestr(tmp_path, monkeypatch):
    p = tmp_path / "REESTR.csv"
    monkeypatch.setattr(reestr, "REESTR", p)
    monkeypatch.setattr(S, "inputs_sha", lambda: "0" * 64)
    return p


def test_register_five_pairs_once_and_refuses_second_without_writing(tmp_reestr):
    ids = reg.register_all(tmp_reestr)
    assert ids == [f"LS.H1.{n}" for n in ("1a", "1b", "3", "4", "5")]
    before = tmp_reestr.read_bytes()
    with pytest.raises(SystemExit):
        reg.register_all(tmp_reestr)
    assert tmp_reestr.read_bytes() == before
    rows = reg.rows(tmp_reestr)
    assert [r["kind"] for r in rows] == ["reg"] * 5 and {r["h"] for r in rows} == {"1"} and all(f"карточка {S.card_sha()[:16]}" in r["note"] for r in rows)


def test_check_reads_only_and_catches_series_older_than_registration(tmp_reestr, tmp_path, monkeypatch):
    reg.register_all(tmp_reestr)
    for s in S.MINE:
        reestr.record(s.id, 0.3, tmp_reestr, h=1)
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    S.OUT.mkdir()
    snap = hashlib.sha256(tmp_reestr.read_bytes()).hexdigest()
    assert reg.check(tmp_reestr) == []
    old = S.series_path("1a", "dev")
    old.write_bytes(b"x")
    import os
    os.utime(old, (1.0, 1.0))  # ряд «записан» раньше регистрации
    assert any("раньше регистрации" in m for m in reg.check(tmp_reestr))
    assert hashlib.sha256(tmp_reestr.read_bytes()).hexdigest() == snap  # проверка ничего не пишет


class _Boom(Exception):
    pass


def _boom(*a, **k):
    raise _Boom("расчёт начался")


def prop_dev_refuses_before_registration(run_mod, reg_mod):
    with pytest.raises(SystemExit, match="не зарегистрированы до счёта"):
        run_mod.cmd_dev()


def test_dev_refuses_before_registration_nothing_written(tmp_reestr, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "DEV", tmp_path / "DEV.json")
    monkeypatch.setattr(run.engine, "panel", _boom)
    prop_dev_refuses_before_registration(run, reg)
    assert not (tmp_path / "DEV.json").exists() and not tmp_reestr.exists()


def test_mutant_calc_before_registration_caught(tmp_reestr, tmp_path, monkeypatch):
    mut = kit.load_mutant(REG, '    if miss:\n        raise SystemExit(f"не зарегистрированы до счёта: {miss}")', "    pass", "no_guard")
    monkeypatch.setattr(run, "reg", mut)
    monkeypatch.setattr(run, "DEV", tmp_path / "DEV.json")
    monkeypatch.setattr(run.engine, "panel", _boom)
    with pytest.raises(_Boom):  # без защиты расчёт начинается — свойство «отказ до расчёта» нарушено
        prop_dev_refuses_before_registration(run, mut)


def test_rest_and_walk_refuse_without_selection_record(tmp_path, monkeypatch):
    wj = tmp_path / "WALK.json"
    wj.write_text('{"chosen": "1b", "role": {}, "full": {}}', encoding="utf-8")  # обход «был», записи выбора (VYBOR.md) нет
    for n, v in (("VYBOR", tmp_path / "VYBOR.md"), ("WALK_JSON", wj), ("DEV", tmp_path / "DEV.json")):
        monkeypatch.setattr(run, n, v)
    monkeypatch.setattr(run.engine, "panel", _boom)
    with pytest.raises(SystemExit, match="VYBOR"):
        run.cmd_rest()
    with pytest.raises(SystemExit):
        run.cmd_walk()
    mut = kit.load_mutant(RUN, "    if not VYBOR.exists() or not WALK_JSON.exists():\n        raise SystemExit", "    if False:\n        raise SystemExit", "rest_no_guard")
    mut.VYBOR, mut.WALK_JSON, mut.engine = tmp_path / "VYBOR.md", wj, SimpleNamespace(panel=_boom)
    with pytest.raises(_Boom):  # без защиты full остальных ступеней начинает считаться до записи выбора
        mut.cmd_rest()


def _fake_frame():
    d = pd.bdate_range("2017-01-02", periods=5)
    return pd.DataFrame({"date": d, "ticker": "A", "rv": 1.0, "f": 1.0, "tp": d})


def prop_gate_by_full(run_mod):
    calls = []
    run_mod._compute = lambda p, n, w: (_fake_frame(), {})
    run_mod._write_series = lambda *a: None
    run_mod.metr = SimpleNamespace(m17_of=lambda df, w: calls.append(w) or 0.3)
    store = {}
    q = run_mod._full_runner(None, store)(S.BY_N["1b"])
    assert calls == ["full"] and q == 0.3 and store["1b"]["m17_full"] == 0.3, calls


def test_gate_uses_full_window_and_mutant_by_dev_caught():
    mod = kit.load_mutant(RUN, 'q = metr.m17_of(fr, "full")', 'q = metr.m17_of(fr, "dev")', "gate_dev")
    ok = kit.load_mutant(RUN, "def _now() -> str:", "def _now() -> str:", "gate_ok")  # чистая копия модуля: подмены внутри свойства не задевают боевой модуль
    prop_gate_by_full(ok)
    with pytest.raises(AssertionError):
        prop_gate_by_full(mod)
