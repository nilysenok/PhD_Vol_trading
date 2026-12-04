"""HARJ-K2, обход через `run.cmd_walk` (публичный путь, чтение DEV.json): ворота — М17 full, не dev; выбор записан до full ступеней выше; допуск из dev; числа dev выбор не меняют.
Синтетика: лестница, где порядок прохождения ворот по dev и по full разный; DEV.json содержит оба числа (`m17_dev` и допуск), full отдаёт подменённый `core.series`. Мутанты — копии модуля в памяти:
«ворота по dev» (прямой ключ и `.get`), «выбор по минимуму full», «full выше выбранной до записи выбора» (в walk и в run), «допуск не читается». Мутант обязан падать на assert о выборе или порядке, не на KeyError."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from models_v2.gl3v.harj_h1 import ctl, metr
from models_v2.gl3v.harj_h5 import ladder as L5
from models_v2.gl3v.harj_k2 import core, run, spec as S, walk
from tests.test_gl3v_harj_k2_mut import mutant

# М17 full по ступеням. h1: цель 0,480 — 1а не проходит, 1б проходит (выбор), выше есть числа ниже (1в — минимум).
# h5: цель 0,740 — 1а не проходит, 1б не допущена (но число «проходит»), 1в проходит (выбор), выше числа ниже.
FULL = {"LS2.H1.1a": 0.50, "LS2.H1.1b": 0.47, "LS2.H1.1v": 0.39, "LS2.H1.2": 0.45, "LS2.H1.3": 0.44, "LS2.H1.4": 0.441, "LS2.H1.5": 0.442,
        "LS2.H5.1a": 1.30, "LS2.H5.1b": 0.50, "LS2.H5.1v": 0.73, "LS2.H5.2": 0.63, "LS2.H5.3": 0.620, "LS2.H5.4": 0.621, "LS2.H5.5": 0.622}
# dev: A — нижняя ступень проходит цель по dev (но не по full); B — все числа dev выше цели (допуск от этого не зависит).
DEV_A = {**{i: 0.40 for i in FULL}, "LS2.H5.1a": 0.60, "LS2.H5.1v": 0.90}
DEV_B = {i: 0.95 for i in FULL}
NOT_ADMITTED = {"LS2.H5.1b"}
CHOSEN = {"1": "LS2.H1.1b", "5": "LS2.H5.1v"}
OPENED = [(1, "1a"), (1, "1b"), (5, "1a"), (5, "1v")]  # full открывался только у этих ступеней, по порядку лестницы
Q_OPENED = {"LS2.H1.1a": 0.50, "LS2.H1.1b": 0.47, "LS2.H5.1a": 1.30, "LS2.H5.1v": 0.73}


def prepare(tmp_path, monkeypatch, dev_q: dict) -> list:
    """Временные OUT/DOCS, DEV.json (оба числа и допуск), расчёт full — подмена `core.series`; возвращает ленту вызовов (h, n, окно, VYBOR h1/h5 уже есть?)."""
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    monkeypatch.setattr(S, "DOCS", tmp_path / "docs")
    S.OUT.mkdir()
    steps = {i: {"m17_dev": dev_q[i], "admission": {"admitted": i not in NOT_ADMITTED}} for i in FULL}
    (S.OUT / run.DEV).write_text(json.dumps({"steps": steps}), encoding="utf-8")
    calls = []

    def fake_series(st, scope, excl=True):
        calls.append((st.h, st.n, scope, tuple((S.DOCS / f"H{h}" / "VYBOR.md").exists() for h in S.HORIZONS)))
        return pd.DataFrame({"q": [FULL[st.id]]}), {}

    monkeypatch.setattr(core, "series", fake_series)
    monkeypatch.setattr(metr, "m17_of", lambda fr, w: float(fr["q"].iloc[0]))
    monkeypatch.setattr(metr, "clip", lambda d, w: d)
    monkeypatch.setattr(ctl, "compare", lambda a, b: {"ok": True})
    monkeypatch.setattr(L5, "read_series", lambda p: pd.DataFrame({"date": [], "tp": []}))
    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: pd.DataFrame({"date": [], "tp": []}))
    return calls


def vybor(h: int) -> str:
    return (S.DOCS / f"H{h}" / "VYBOR.md").read_text(encoding="utf-8")


def check_choice(mod, calls) -> None:
    """Выбор по full: первая снизу допущенная ступень с М17 full ≤ цели; запись выбора и WALK.json совпадают с ним."""
    mod.cmd_walk()
    w = json.loads((S.OUT / run.WALK).read_text(encoding="utf-8"))
    assert w["chosen"] == CHOSEN, f"выбор не по full: {w['chosen']}"
    assert {i: v["m17_full"] for i, v in w["full"].items()} == Q_OPENED
    assert "Выбрана ступень H1-1b (LS2.H1.1b); М17 full = 0.470000" in vybor(1)
    assert "Выбрана ступень H5-1v (LS2.H5.1v); М17 full = 0.730000" in vybor(5)
    assert "H1-1a 0.500000, H1-1b 0.470000." in vybor(1) and "H1-1v" not in vybor(1) and "H5-1b" not in vybor(5)


def check_order(mod, calls) -> None:
    """Full открывался только у ступеней обхода; к full очередной ступени выбор предыдущего горизонта записан, а своего — ещё нет; full ступеней выше выбранной не считался."""
    mod.cmd_walk()
    assert calls == [(h, n, "full", (h == 5, False)) for h, n in OPENED], calls
    assert vybor(1) and vybor(5)


@pytest.mark.parametrize("dev_q", [DEV_A, DEV_B], ids=["dev_нижняя_проходит", "dev_все_выше_цели"])
def test_walk_gate_is_full_not_dev(tmp_path, monkeypatch, dev_q):
    check_choice(run, prepare(tmp_path, monkeypatch, dev_q))


@pytest.mark.parametrize("dev_q", [DEV_A, DEV_B], ids=["dev_нижняя_проходит", "dev_все_выше_цели"])
def test_walk_records_choice_before_full_of_higher_steps(tmp_path, monkeypatch, dev_q):
    check_order(run, prepare(tmp_path, monkeypatch, dev_q))


def test_walk_never_opens_not_admitted_step(tmp_path, monkeypatch):
    calls = prepare(tmp_path, monkeypatch, DEV_A)
    run.cmd_walk()
    assert (5, "1b", "full") not in [c[:3] for c in calls] and "LS2.H5.1b" not in json.loads((S.OUT / run.WALK).read_text())["full"]


GATE_DEV = "adm, lambda s: _full_step(s, store), S.GOAL[h]"
MUT_RUN = {
    "ворота_по_dev_ключ": [(GATE_DEV, 'adm, lambda s: dev["steps"][s.id]["m17_dev"], S.GOAL[h]')],
    "ворота_по_dev_get": [(GATE_DEV, 'adm, lambda s: dev["steps"][s.id].get("m17_dev", 9.0), S.GOAL[h]')],
    "допуск_не_читается": [('adm = {s.n: dev["steps"][s.id]["admission"]["admitted"] for s in S.STEPS[h]}', "adm = {s.n: True for s in S.STEPS[h]}")],
    "vybor_после_full_остальных": [("lambda s, q: _write_vybor(h, s, q, seen())", "lambda s, q: ([_full_step(x, store) for x in S.STEPS[h] if x.id not in store], _write_vybor(h, s, q, seen()))")],
}
MUT_WALK = {
    "минимум_full": [("        if q <= gate:\n            on_select(s, q)\n            return s, done\n    return None, done\n",
                      "    ok = {n: q for n, q in done.items() if q <= gate}\n    if not ok:\n        return None, done\n    best = next(x for x in steps if x.n == min(ok, key=ok.get))\n    on_select(best, ok[best.n])\n    return best, done\n")],
    "full_выше_до_записи": [("    done = {}\n    for s in steps:", "    done = {x.n: q_full(x) for x in steps if admitted[x.n]}\n    for s in steps:")],
}


def run_mutant(name: str):
    if name in MUT_RUN:
        return mutant("models_v2.gl3v.harj_k2.run", *MUT_RUN[name])
    mut = mutant("models_v2.gl3v.harj_k2.run")
    mut.W = mutant("models_v2.gl3v.harj_k2.walk", *MUT_WALK[name])
    return mut


@pytest.mark.parametrize("name", [*MUT_RUN, *MUT_WALK])
@pytest.mark.parametrize("dev_q", [DEV_A, DEV_B], ids=["dev_нижняя_проходит", "dev_все_выше_цели"])
def test_mutants_of_walk_are_caught_by_assert(tmp_path, monkeypatch, name, dev_q):
    """Каждый мутант обязан быть пойман хотя бы одной из двух проверок (выбор / порядок) именно по существу: AssertionError, не KeyError и не отказ."""
    calls = prepare(tmp_path, monkeypatch, dev_q)
    mut, caught = run_mutant(name), []
    for n, check in (("choice", check_choice), ("order", check_order)):
        sub = tmp_path / n
        sub.mkdir()
        monkeypatch.setattr(S, "OUT", sub / "out")
        monkeypatch.setattr(S, "DOCS", sub / "docs")
        S.OUT.mkdir()
        (S.OUT / run.DEV).write_text((tmp_path / "out" / run.DEV).read_text(encoding="utf-8"), encoding="utf-8")
        calls.clear()
        try:
            check(mut, calls)
        except AssertionError:
            caught.append(n)
    assert caught == ["choice", "order"], f"мутант «{name}» пойман только проверками {caught}"


def test_honest_walk_module_is_what_runs():
    """Контроль самого теста: боевой `run` вызывает боевой `walk.choose`; подмена мутантом идёт только в копии."""
    assert run.W is walk and run.W.choose.__module__ == "models_v2.gl3v.harj_k2.walk"
