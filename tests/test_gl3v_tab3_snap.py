"""Р4-TAB3: снимок входов (класс № 178), отказ на неизвестный флаг, 63 значения в записанном файле."""
import csv
import hashlib
import re
from pathlib import Path

import pytest

from models_v2.gl3v.tab3 import __main__ as M, snap as S, spec

TAB = spec.TAB


def test_unknown_flag_refuses_without_write(tmp_path, monkeypatch):
    before = {p.name: p.stat().st_mtime_ns for p in TAB.glob("TAB_ITOG_*")}
    assert M.main(["--help"]) == 2 and M.main([]) == 2 and M.main(["--write", "--check"]) == 2
    assert {p.name: p.stat().st_mtime_ns for p in TAB.glob("TAB_ITOG_*")} == before


def test_verify_names_changed_input(tmp_path, monkeypatch):
    monkeypatch.setattr(spec, "ROOT", tmp_path)
    f = tmp_path / "in.csv"
    f.write_text("a")
    snap = {"inputs": {"in.csv": hashlib.sha256(b"a").hexdigest()}}
    assert S.verify(snap) == []
    f.write_text("b")
    assert S.verify(snap) == ["вход изменён после --write: in.csv"]


def test_check_rebuilds_from_live_manifests_and_series(monkeypatch):
    """R14 (Ж-332, Ж-328): вместо прежнего свойства «`--check` не читает живые FIX» (R13) — `--check` пересобирает таблицы из живых манифестов (`S.build`) и читает FIX_h*.json."""
    seen, calls = [], []
    orig_rt, orig_rb, real = Path.read_text, Path.read_bytes, S.build
    monkeypatch.setattr(Path, "read_text", lambda s, *a, **k: (seen.append(s.name), orig_rt(s, *a, **k))[1])
    monkeypatch.setattr(Path, "read_bytes", lambda s, *a, **k: (seen.append(s.name), orig_rb(s, *a, **k))[1])
    monkeypatch.setattr(S, "build", lambda: (calls.append(1), real())[1])
    assert M._check() == 0
    assert calls and [n for n in seen if n.startswith("FIX_h") and n.endswith(".json")]


def _bump(x):
    """Подменить первое число в структуре снимка (глубоко), вернуть копию."""
    done = []

    def go(v):
        if isinstance(v, dict):
            return {k: go(w) for k, w in v.items()}
        if isinstance(v, list):
            return [go(w) for w in v]
        if isinstance(v, float) and not done:
            done.append(1)
            return v + 0.01
        return v
    return go(x)


def test_consistent_substitution_of_snapshot_and_table_is_caught(monkeypatch, tmp_path):
    """Мутант «снимок и таблица подменены согласованно»: число подменено и в снимке (sha входов «сошёлся»), и в `TAB_ITOG_*` — пересборка из рядов краснит выпуск."""
    for p in TAB.glob("TAB_ITOG_*"):
        (tmp_path / p.name).write_bytes(p.read_bytes())
    t = next(p for p in sorted(tmp_path.glob("TAB_ITOG_*.csv")))
    t.write_text(re.sub(r"\d", lambda m: str((int(m.group()) + 1) % 10), t.read_text(encoding="utf-8"), count=1), encoding="utf-8")
    stored = _bump(S.read())
    assert stored != S.read()
    monkeypatch.setattr(spec, "TAB", tmp_path)
    monkeypatch.setattr(S, "read", lambda: stored)
    monkeypatch.setattr(S, "verify", lambda snap: [])
    assert M._check() == 1


def test_63_values_one_version_per_model_h():
    rows = list(csv.DictReader(open(TAB / "TAB_ITOG_3.8_63.csv", encoding="utf-8")))
    assert len(rows) == 63 == len(spec.MODELS) * len(spec.HS) * 3
    for m in spec.MODELS:
        for h in spec.HS:
            vs = {(r["ряд"], r["кл"], r["версия"]) for r in rows if r["модель"] == m and r["h"] == str(h)}
            assert len(vs) == 1, (m, h, vs)
    for h in spec.HS:
        assert len({r["n_ключей"] for r in rows if r["h"] == str(h) and r["n_ключей"]}) == 1
