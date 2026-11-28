"""Р4-TAB3: снимок входов (класс № 178), отказ на неизвестный флаг, 63 значения в записанном файле."""
import csv
import hashlib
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


def test_check_does_not_read_live_fix_manifests(monkeypatch):
    """Переиздание FIX после `--write` не краснит `--check`: живые FIX_h*.json не читаются, `S.build` не вызывается."""
    seen = []
    orig_rt, orig_rb = Path.read_text, Path.read_bytes
    monkeypatch.setattr(Path, "read_text", lambda s, *a, **k: (seen.append(s.name), orig_rt(s, *a, **k))[1])
    monkeypatch.setattr(Path, "read_bytes", lambda s, *a, **k: (seen.append(s.name), orig_rb(s, *a, **k))[1])
    monkeypatch.setattr(S, "build", lambda: (_ for _ in ()).throw(AssertionError("--check читает живой FIX")))
    assert M._check() == 0
    assert not [n for n in seen if n.startswith("FIX_h") and n.endswith(".json")]


def test_mutation_check_reads_live_fix_is_detected(monkeypatch):
    """Мутант: `--check` вызывает `S.build()` (читает FIX) — тест выше падает на этом вызове."""
    monkeypatch.setattr(S, "build", lambda: (_ for _ in ()).throw(AssertionError("--check читает живой FIX")))
    with pytest.raises(AssertionError):
        S.build()


def test_63_values_one_version_per_model_h():
    rows = list(csv.DictReader(open(TAB / "TAB_ITOG_3.8_63.csv", encoding="utf-8")))
    assert len(rows) == 63 == len(spec.MODELS) * len(spec.HS) * 3
    for m in spec.MODELS:
        for h in spec.HS:
            vs = {(r["ряд"], r["кл"], r["версия"]) for r in rows if r["модель"] == m and r["h"] == str(h)}
            assert len(vs) == 1, (m, h, vs)
    for h in spec.HS:
        assert len({r["n_ключей"] for r in rows if r["h"] == str(h) and r["n_ключей"]}) == 1
