"""T1S6 (G1): регистрация до счёта (7 пар dev: KL0, КЛ1, КЛ2, КЛ3, КЛ6, КЛ6b, CjgP; full — одна пара после решения), ключ (карточка, спецификация, данные, код), N по своим строкам,
full только принятой. Боевой реестр тестами не пишется (класс (90)): запись идёт во временный файл. Мутант «регистрация после счёта» ловится."""
from __future__ import annotations

import datetime as dt
import inspect
import json
import textwrap

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data, reestr
from models_v2.gl3v.t1s6 import calc as C, run as R, spec as S, tables as TB

REAL = (reestr.register, reestr.record, reestr.read)  # настоящие функции, до подмены заглушкой
IDS = [f"T1S6.h5.Cjg.{v}" for v in ("KL0", "KL1", "KL2", "KL3", "KL6", "KL6b")] + ["T1S6.h5.CjgP"]


@pytest.fixture(autouse=True)
def no_real_registry_writes(monkeypatch):
    """Боевой реестр тестами не пишется: запись из любого пути — отказ (временный реестр подставляется отдельной фикстурой)."""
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


def own(rows=None) -> list:
    return [r for r in (reestr.read() if rows is None else rows) if r["kind"] == "reg" and r["id"].startswith(S.PFX)]


def synth_panel() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2014-01-01", periods=300)
    parts = [pd.DataFrame({"date": dates, "ticker": t, "rv": np.exp(-6 + 0.3 * rng.standard_normal(300)), "jump": 0.1 * rng.random(300)}) for t in ("A", "B")]
    return pd.concat(parts).reset_index(drop=True)


@pytest.fixture
def dry(monkeypatch, tmp_path):
    """Пробный прогон `run` на синтетике: временный реестр, каталоги, заглушки расчёта; журнал событий порядка «регистрация → счёт»."""
    reg = tmp_path / "REESTR.csv"
    orig = REAL
    events = []
    monkeypatch.setattr(R.reestr, "register", lambda *a, **k: orig[0](*a, path=reg, **k))
    monkeypatch.setattr(R.reestr, "record", lambda *a, **k: orig[1](*a, path=reg, **k))
    monkeypatch.setattr(R.reestr, "read", lambda path=reg: orig[2](path))
    for m, n in ((S, "OUT"), (S, "DOCS")):
        monkeypatch.setattr(m, n, tmp_path / n.lower())
    (tmp_path / "docs").mkdir()
    monkeypatch.setattr(R, "DEC", tmp_path / "docs/decision.json")
    monkeypatch.setattr(R, "INP", tmp_path / "docs/inputs.json")
    p = synth_panel()
    monkeypatch.setattr(C, "panel", lambda scope: p)

    def series(level, h, scope, lvl=None):
        have = {r["id"] for r in own(orig[2](reg))}
        events.append(("series", scope, sorted(have)))
        assert set(IDS if scope == "dev" else [S.full_id("KL1")]) <= have, "расчёт раньше регистрации"
        return pd.DataFrame({"date": p["date"], "ticker": p["ticker"], "rv": 0.1, "f": 0.1, "tp": p["date"]})

    monkeypatch.setattr(C, "series_of", series)
    monkeypatch.setattr(C, "select", lambda b, h, k: ("KL1", [{"variant": v, "M17": 0.3, "M17_KL0": 0.31, "rel_pct": 3.0, "years_better": 5, "dm_p1": 0.01, "accepted": True, "selected": v == "KL1"} for v in k], b))
    monkeypatch.setattr(C, "calibrate", lambda b, h, v: b)
    monkeypatch.setattr(TB, "step_row", lambda kl, sel: {"selected_kl": kl, "m17_simple": 0.3, "passed": True, "loss_pct": 0.1, "upper90_pct": 0.2})
    monkeypatch.setattr(TB, "perm_control", lambda p_, lvl, m: ([], {"m17_mean": 0.31, "p": 0.5}))
    monkeypatch.setattr(TB, "kappa_by_step", lambda p_, lvl: [])
    monkeypatch.setattr(TB, "by_year_ticker", lambda sel: ([], []))
    monkeypatch.setattr(TB, "full_row", lambda kl, sel: ({"m17_full": 0.6, "goal": 0.74}, [], []))
    monkeypatch.setattr(R, "inputs", lambda: {})
    return {"reg": reg, "events": events, "read": orig[2], "tmp": tmp_path}


def test_dev_registers_seven_pairs_before_calculation_and_records_results(dry):
    assert R.run_dev() == 0
    rows = dry["read"](dry["reg"])
    regs = [r for r in rows if r["kind"] == "reg"]
    assert [r["id"] for r in regs] == IDS and {r["scope"] for r in regs} == {"dev"} and {r["h"] for r in regs} == {"5"}
    assert all(r["params_sha"] == S.params_sha(C.panel("dev")) and r["code_sha"] == S.code_sha() for r in regs)
    assert {r["id"] for r in rows if r["kind"] == "res"} == set(IDS)
    assert len(dry["events"]) == 1 and dry["events"][0][2] == sorted(IDS)


def test_series_files_are_not_older_than_registration(dry):
    R.run_dev()
    t0 = max(dt.datetime.fromisoformat(r["time"]) for r in dry["read"](dry["reg"]) if r["kind"] == "reg")
    files = sorted(S.OUT.glob("T1s6.Cjg.*.dev.h5.parquet"))
    assert len(files) == 6 and all(dt.datetime.fromtimestamp(f.stat().st_mtime) >= t0 for f in files)


def test_calibration_is_selected_on_own_series_not_on_cjfe_class_37(dry, monkeypatch):
    made, seen = [], []
    inner = C.series_of
    monkeypatch.setattr(C, "series_of", lambda *a, **k: made.append(inner(*a, **k)) or made[-1])
    monkeypatch.setattr(C, "select", lambda b, h, k: (seen.append(b) or "KL1", [{"variant": v, "M17": 0.3, "M17_KL0": 0.3} for v in k], b))
    R.run_dev()
    assert len(seen) == 1 and seen[0] is made[0]
    bad = mutant(R.pick_series, "C.select(base,", "C.select(TB.cjfe_frame(),")  # мутант: множитель КЛ Cjfe поверх Cjg
    monkeypatch.setattr(TB, "cjfe_frame", lambda *a, **k: pd.DataFrame({"x": [1]}))
    assert bad(made[0])[2] is not made[0]  # чужой ряд виден: контроль выше (seen[0] is made[0]) на нём бы упал


def test_mutant_registration_after_calculation_is_caught(dry):
    bad = mutant(R.run_dev, 'register(ids, "dev", "select", psha)\n    need_registered(ids, "dev", psha)\n',
                 "pass\n")
    with pytest.raises(AssertionError, match="раньше регистрации"):
        bad()


def test_changed_code_or_card_after_registration_refuses_calculation(dry, monkeypatch):
    p = C.panel("dev")
    R.register(IDS, "dev", "select", S.params_sha(p))
    monkeypatch.setattr(S, "code_sha", lambda: "x" * 64)
    with pytest.raises(SystemExit):
        R.need_registered(IDS, "dev", S.params_sha(p))
    monkeypatch.undo()


def test_full_refuses_when_not_accepted_and_writes_nothing(dry):
    R.DEC.write_text(json.dumps({"h5": {"accepted": False, "step": {"selected_kl": "KL1"}}}), encoding="utf-8")
    assert R.run_full() == 2
    assert not dry["reg"].exists() and R.main(["--ful"]) == 2 and R.main([]) == 2


def test_full_registers_one_pair_before_calculation_when_accepted(dry):
    R.DEC.write_text(json.dumps({"h5": {"accepted": True, "step": {"selected_kl": "KL1"}}}), encoding="utf-8")
    assert R.run_full() == 0
    regs = [r for r in dry["read"](dry["reg"]) if r["kind"] == "reg"]
    assert [(r["id"], r["scope"]) for r in regs] == [("T1S6.h5.Cjg.full.KL1", "full")]


def test_n_is_counted_by_own_rows_not_whole_registry():
    rows = [{"kind": "reg", "id": i, "h": "5", "scope": "dev"} for i in IDS + ["T4.other.1", "T4.other.2"]]
    assert len(own(rows)) == 7 and len(own(rows + [{"kind": "res", "id": IDS[0], "h": "5"}])) == 7


def test_real_registrations_and_series_order():
    rows = own()
    if not rows:
        pytest.skip("регистраций листа ещё нет (до счёта)")
    dev = [r for r in rows if r["scope"] == "dev"]
    assert len(rows) <= S.POTOLOK_N and {r["h"] for r in rows} == {"5"} and set(IDS) >= {r["id"] for r in dev}
    assert all(f"card={S.card_sha()[:8]}" in r["note"] for r in rows), "карточка изменена после регистрации"
    reg = {r["id"]: r["time"] for r in rows}
    for f in sorted(S.OUT.glob("T1s6.Cjg.*.h5.parquet")):
        _, _, kl, window, _, _ = f.name.split(".")
        rid = S.full_id(kl) if window == "full" else "T1S6.h5.Cjg.KL0"
        assert rid in reg and dt.datetime.fromtimestamp(f.stat().st_mtime) >= dt.datetime.fromisoformat(reg[rid]), f.name
