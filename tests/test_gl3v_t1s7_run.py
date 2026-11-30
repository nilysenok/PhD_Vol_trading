"""T1S7 (запуск): регистрация до счёта (порядок на заглушках; мутант «регистрация после счёта» ловится), сочетание h = 5 регистрируется перед своим счётом и только из принятых,
КЛ выбирается только на dev (мутант «КЛ по full» ловится), рекомендация по (43), неизвестный флаг — отказ без записи, ряды не раньше регистрации. Боевой реестр тестами не пишется."""
from __future__ import annotations

import datetime as dt
import inspect
import json
import textwrap

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t1s7 import calc as C, run as R, spec as S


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
        R.reestr.register("x", "T1", "S7", "dev", "a", "b", h=1)
    with pytest.raises(AssertionError):
        R.reestr.record("x", 0.1, h=1)


# ---- выбор КЛ только на dev ----
def frame(tp_last: str) -> pd.DataFrame:
    return pd.DataFrame({"tp": pd.to_datetime(["2021-06-01", tp_last])})


def test_pick_kl_refuses_targets_after_dev_end_and_mutant_is_caught(monkeypatch):
    monkeypatch.setattr(C.C3, "select", lambda base, h, kls: ("KL0", [], base))
    assert C.pick_kl(frame("2021-12-31"), 5, ("KL0",))[0] == "KL0"
    with pytest.raises(ValueError):
        C.pick_kl(frame("2022-01-03"), 5, ("KL0",))
    bad = mutant(C.pick_kl, "if pd.to_datetime(base[\"tp\"]).max() > pd.Timestamp(S.DEV_END):", "if False:")  # «КЛ по full»
    assert bad(frame("2022-01-03"), 5, ("KL0",))[0] == "KL0"  # мутант молча принимает — тест выше на нём падает


# ---- порядок регистрации и счёта ----
def fake_step(h: int, name: str, role: str, accepted: bool, params: int = 20, hyper: int = 0, m17: float = 0.30) -> dict:
    return {"h": h, "cand": name, "id": S.series_id(h, name), "role": role, "comps": name, "selected_kl": "KL0", "params": params, "hyper": hyper, "components": 1, "m17_simple": m17,
            "accepted": accepted, "loss_pct": 0.1, "upper90_pct": 0.5, "r_loss_pct": 0.1, "r_upper90_pct": 0.5}


def flow(monkeypatch, tmp_path, accepted: set, mutate: dict | None = None) -> list:
    ev = []
    regs = {i for i, _ in R.plan_ids()}  # пары плана зарегистрированы `--reg` до счёта; сочетание — внутри `--dev`, перед своим счётом
    monkeypatch.setattr(R.S, "DOCS", tmp_path)
    monkeypatch.setattr(R, "DEC", tmp_path / "decision.json")
    monkeypatch.setattr(R, "INP", tmp_path / "inputs.json")
    monkeypatch.setattr(R, "need_registered", lambda pairs, scope: None)
    monkeypatch.setattr(R.C, "panel", lambda scope: None)
    monkeypatch.setattr(R, "register", lambda ids, h, scope, role: (ev.append(("reg", h, tuple(ids))), regs.update(ids)))

    def run_candidate(h, name, role):
        sp = S.build(h, name)
        assert set(S.ids_of(h, name, sp)) <= regs, f"счёт {h}/{name} до регистрации"
        ev.append(("calc", h, name))
        pr = {"E2": 20, "G94": 20, "G80": 20, "P6": 28, "P3": 25}.get(name, 20)
        return fake_step(h, name, role, (h, name) in accepted and role == "select", params=pr), [], [], []

    monkeypatch.setattr(R, "run_candidate", run_candidate)
    monkeypatch.setattr(R, "base_row", lambda h: (fake_step(h, "BASE", "base", False, params=21 if h == 5 else 5) | {"id": S.BASE_ID[h]}, [], []))
    monkeypatch.setattr(R, "inputs", lambda: {})
    for k, v in (mutate or {}).items():
        monkeypatch.setattr(R, k, v)
    R.run_dev()
    return ev


def test_registration_precedes_calculation_and_h1_has_no_combination(monkeypatch, tmp_path):
    ev = flow(monkeypatch, tmp_path, {(1, "E2"), (1, "G94"), (1, "G80")})
    assert [n for k, h, n in ev if k == "calc" and h == 1] == ["E2", "G94", "G80", S.CONTROL]  # на h = 1 сочетаний нет: группы только на h = 5


def test_mutant_registration_after_calculation_is_caught(monkeypatch, tmp_path):
    bad = mutant(R.run_h, "register(S.ids_of(h, cn, S.build(h, cn)), h, \"dev\", \"select\")", "pass")  # сочетание считается без регистрации
    with pytest.raises(AssertionError, match="до регистрации"):
        flow(monkeypatch, tmp_path, {(5, "E2"), (5, "P3")}, mutate={"run_h": bad})


def test_combination_h5_registered_right_before_its_calc_and_from_accepted_only(monkeypatch, tmp_path):
    ev = flow(monkeypatch, tmp_path, {(5, "E2"), (5, "G94"), (5, "P6"), (5, "P3")})
    names = [e for e in ev if e[1] == 5]
    i = [j for j, e in enumerate(names) if e[0] == "calc" and e[2] == "Z.E2P3"][0]
    assert names[i - 1][0] == "reg" and "T1-S7-h5-Z.E2P3.KL0" in names[i - 1][2]  # простейший блок E2 (0 гиперпараметров) + простейшие группы P3 (25 < 28)
    assert ("calc", 5, "P6") in ev


def test_no_combination_without_both_dimensions(monkeypatch, tmp_path):
    ev = flow(monkeypatch, tmp_path, {(5, "E2"), (5, "G94")})  # приняты только блоки RV — групп нет
    assert not [e for e in ev if e[0] == "calc" and e[2].startswith("Z.")]


def test_combo_known_answer_and_mutant_takes_not_accepted():
    steps = [fake_step(5, "E2", "select", True, 20, 0), fake_step(5, "G94", "select", True, 20, 1), fake_step(5, "P6", "select", True, 28, 1), fake_step(5, "P3", "select", False, 25, 1)]
    assert R.combo(steps, 5) == "Z.E2P6" and R.combo(steps, 1) is None  # P3 не принята → P6
    bad = mutant(R.combo, "acc = [s for s in steps if s[\"accepted\"]]", "acc = list(steps)")
    assert bad(steps, 5) == "Z.E2P3"  # мутант берёт непринятую — отличается


def test_recommend_known_answer_order_43():
    base = fake_step(5, "BASE", "base", False, 21, 0, 0.3739)
    a = fake_step(5, "E2", "select", True, 20, 0, 0.3745)
    b = fake_step(5, "G94", "select", True, 20, 1, 0.3741)
    c = fake_step(5, "P6", "select", False, 12, 1, 0.3700)
    r = R.recommend(5, base, [a, b, c])
    assert r["cand"] == "E2" and not r["exhausted"]  # при равных параметрах — меньше гиперпараметров; непринятая P6 не участвует
    assert R.recommend(5, base, [c])["exhausted"] and R.recommend(5, base, [c])["cand"] == "BASE"
    bad = mutant(R.recommend, "cands = [base_row] + [s for s in steps if s[\"accepted\"]]", "cands = [base_row] + list(steps)")
    assert bad(5, base, [a, b, c])["cand"] == "P6"  # мутант выбирает непринятую


def test_unknown_flag_refuses_without_write(tmp_path, monkeypatch):
    monkeypatch.setattr(R.S, "DOCS", tmp_path)
    assert R.main(["--dev2"]) == 2 and R.main([]) == 2 and R.main(["--dev", "--full"]) == 2 and R.main(["--help"]) == 2 and not list(tmp_path.iterdir())


def test_full_refuses_above_limit_before_any_registration_or_write(monkeypatch, tmp_path, capsys):
    steps = [fake_step(5, n, "select", True) for n in ("E2", "G94", "G80", "P6", "P3")]
    (tmp_path / "decision.json").write_text(json.dumps({"h1": {"steps": []}, "h5": {"steps": steps}}), encoding="utf-8")
    monkeypatch.setattr(R, "DEC", tmp_path / "decision.json")
    monkeypatch.setattr(R.S, "DOCS", tmp_path)
    monkeypatch.setattr(R, "register", lambda *a, **k: (_ for _ in ()).throw(AssertionError("регистрация при превышении потолка")))
    before = sorted(p.name for p in tmp_path.iterdir())
    assert R.run_full() == 2 and sorted(p.name for p in tmp_path.iterdir()) == before and "потолок" in capsys.readouterr().out
    bad = mutant(R.run_full, "if len(acc) > S.FULL_MAX:", "if False:")
    monkeypatch.setattr(R.C, "series_of", lambda *a, **k: (_ for _ in ()).throw(AssertionError("счёт сверх потолка")))
    with pytest.raises(AssertionError):
        bad()


def test_need_registered_refuses_stale_code_or_card(monkeypatch):
    ids = S.ids_of(5, "E2", S.build(5, "E2"))
    ok = [{"kind": "reg", "id": i, "h": "5", "scope": "dev", "code_sha": S.code_sha(), "params_sha": S.card_sha()} for i in ids]
    monkeypatch.setattr(R.reestr, "read", lambda *a, **k: ok)
    R.need_registered([(i, 5) for i in ids], "dev")
    for key in ("code_sha", "params_sha"):
        stale = [dict(r) for r in ok]
        stale[0][key] = "0" * 64
        monkeypatch.setattr(R.reestr, "read", lambda *a, _s=stale, **k: _s)
        with pytest.raises(SystemExit):
            R.need_registered([(i, 5) for i in ids], "dev")


def test_unregistered_candidate_refuses_before_any_calculation(monkeypatch):
    monkeypatch.setattr(R.reestr, "read", lambda *a, **k: [])
    monkeypatch.setattr(R.C, "series_of", lambda *a, **k: (_ for _ in ()).throw(AssertionError("счёт без регистрации")))
    with pytest.raises(SystemExit):
        R.run_candidate(5, "E2", "select")


def test_status_is_read_only_and_reports_guard(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(R, "GUARD", tmp_path / "guard.json")
    monkeypatch.setattr(R.reestr, "read", lambda *a, **k: [])
    assert R.run_status() == 1 and not list(tmp_path.iterdir())  # ничего не пишет; без снимка — не ОК
    assert "зарегистрировано 0 из 40" in capsys.readouterr().out


def test_guard_snapshot_changes_when_base_series_changes(monkeypatch, tmp_path):
    f = tmp_path / "x.parquet"
    f.write_bytes(b"a")
    monkeypatch.setattr(R, "GUARDED", ("x.parquet",))
    monkeypatch.setattr(R.S, "ROOT", tmp_path)
    a = R.guard_snapshot()
    f.write_bytes(b"b")
    assert R.guard_snapshot() != a


# ---- реальные ряды и реестр: только чтение ----
def own() -> list:
    return [r for r in R.reestr.read() if r["kind"] == "reg" and r["id"].startswith(S.PFX)]


def parse(fname: str) -> tuple:
    parts = fname[: -len(".parquet")].split(".")
    return parts[1], ".".join(parts[2:-2]), parts[-2], parts[-1]


def test_parse_known_answer():
    assert parse("T1S7.h5.P6.KL1.dev.parquet") == ("h5", "P6", "KL1", "dev") and parse("T1S7.h5.Z.E2P3.KL0.full.parquet") == ("h5", "Z.E2P3", "KL0", "full")


def test_series_files_registered_before_written():
    files = sorted(S.OUT.glob("T1S7.*.parquet"))
    if not files:
        pytest.skip("рядов листа ещё нет (до счёта)")
    reg = {(r["id"], r["scope"]): r["time"] for r in own()}
    for f in files:
        h, name, kl, window = parse(f.name)
        hh = int(h[1:])
        rid, scope = (S.full_id(hh, name), "full") if window == "full" else (S.pair_id(hh, name, "KL0"), "dev")
        assert (rid, scope) in reg, f"{f.name}: нет регистрации {rid}"
        assert dt.datetime.fromtimestamp(f.stat().st_mtime) >= dt.datetime.fromisoformat(reg[(rid, scope)]), f.name


def test_registrations_carry_current_card_and_n_within_bound():
    mine = own()
    if not mine:
        pytest.skip("регистраций листа ещё нет")
    assert len({(r["id"], r["h"]) for r in mine}) == len(mine) <= S.POTOLOK_N
    assert {r["params_sha"] for r in mine} == {S.card_sha()}
