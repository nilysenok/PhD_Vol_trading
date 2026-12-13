"""K3-0, мутанты M3 (сторож дат), M7 (N из ключа регистрации), M8 (регистрация до расчёта), M10 (sha кода по замыканию). Реестр и RUN — временные."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4k3 import frame as F, mon_full as MF, reg as R
from tests.gl3v_t4k3_helpers import no_real_registry_writes  # noqa: F401

P = {i: (str(n) * 64)[:64] for n, i in enumerate(R.IDS)}


@pytest.fixture
def treg(tmp_path):
    return R.Reg(tmp_path / "REESTR.csv", tmp_path / "K3_RUN.json")


def _register(treg, code=None):
    return treg.register(params=P, code=code or R.code_sha())


# ---- M3: сторож дат — отказ ДО чтения y

def _lock_file(tmp_path, col):
    d = pd.DataFrame({"date": pd.to_datetime(["2025-12-30", "2026-03-02"]), "tp": pd.to_datetime(["2026-01-29", "2026-03-30"]), "ticker": "A", "y": [1.0, 2.0]})
    d[col] = pd.Timestamp("2026-03-02")
    p = tmp_path / "x.parquet"
    d.to_parquet(p)
    return p


@pytest.mark.parametrize("col", ["date", "tp"])
def test_m3_guard_refuses_lock_date_before_reading_y(tmp_path, monkeypatch, col):
    p, calls = _lock_file(tmp_path, col), []
    real = pd.read_parquet

    def spy(path, *a, **k):
        calls.append(k.get("columns"))
        return real(path, *a, **k)

    monkeypatch.setattr(R.pd, "read_parquet", spy)
    with pytest.raises(R.Refusal):
        R.read_guarded(p)
    assert calls and all(c is not None and set(c) <= {"date", "tp"} for c in calls), "y (и прочие столбцы) не читаются до охраны дат"


def test_m3_guard_passes_day_before_lock(tmp_path):
    d = pd.DataFrame({"date": pd.to_datetime(["2026-03-01"]), "tp": pd.to_datetime(["2026-03-01"]), "ticker": "A", "y": [1.0]})
    p = tmp_path / "ok.parquet"
    d.to_parquet(p)
    assert len(R.read_guarded(p)) == 1


def test_m3_guard_frame_and_every_reader_uses_guard():
    with pytest.raises(R.Refusal):
        R.guard_frame(pd.DataFrame({"date": pd.to_datetime(["2026-03-02"])}), "t")
    for mod in (F, MF):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "pd.read_parquet" not in src, f"{mod.__name__}: чтение только через сторож `read_guarded`"


# ---- M8: регистрация до расчёта

def test_m8_register_writes_three_pairs_and_key_and_refuses_duplicate(treg, no_real_registry_writes):
    rec = _register(treg)
    assert set(treg.rows()) == set(R.IDS) and rec["n_own"] == 3 and treg.run.exists()
    before = (treg.path.read_bytes(), treg.run.read_bytes())
    with pytest.raises(R.Refusal):
        _register(treg)
    assert (treg.path.read_bytes(), treg.run.read_bytes()) == before, "дубль — отказ до записи"


def test_m8_partial_duplicate_refused_before_any_write(treg, no_real_registry_writes):
    reestr.register(R.MON, "T4", "K3", "full", "c" * 64, "p" * 64, "", treg.path, h=22)
    before = treg.path.read_bytes()
    with pytest.raises(R.Refusal):
        _register(treg)
    assert treg.path.read_bytes() == before and not treg.run.exists()


def test_m8_calc_refused_without_registration_and_after_code_change(treg, no_real_registry_writes):
    with pytest.raises(R.Refusal):
        treg.registered(R.MON)
    _register(treg, code="0" * 64)                      # код в записи ≠ живому замыканию (изменён после регистрации)
    with pytest.raises(R.Refusal):
        treg.registered(R.MON)
    treg.run.unlink()
    with pytest.raises(R.Refusal):
        treg.registered(R.MON)


def test_m8_registered_passes_with_live_code_and_key_mismatch_refused(treg, no_real_registry_writes):
    _register(treg)
    assert treg.registered(R.MON)["code_sha"] == R.code_sha()
    rec = json.loads(treg.run.read_text())
    rec["rows"][R.MON]["params_sha"] = "z" * 64
    treg.run.write_text(json.dumps(rec))
    with pytest.raises(R.Refusal):
        treg.registered(R.MON)


def test_m8_series_older_than_registration_is_flagged(treg, no_real_registry_writes, tmp_path, monkeypatch):
    _register(treg)
    old = tmp_path / "old.parquet"
    old.write_bytes(b"x")
    os.utime(old, (1_000_000_000, 1_000_000_000))
    monkeypatch.setattr(R, "hsp_file", lambda out=R.T4: old)
    assert any("раньше регистрации" in b for b in treg.check())


# ---- M7: N программы — из ключа своей регистрации, не из живого реестра

def test_m7_n_program_from_own_key_not_live_registry(treg, no_real_registry_writes, monkeypatch):
    monkeypatch.setattr(reestr, "n_prior", lambda path=reestr.N_PRIOR_CSV: 1000)
    reestr.register("OTHER.1", "T4", "C1", "dev", "c" * 64, "p" * 64, "", treg.path, h=22)
    rec = _register(treg)
    assert rec["n_program"] == 1000 + 1 + 3 and rec["n_own"] == 3
    reestr.register("OTHER.2", "T4", "C1", "dev", "c" * 64, "p" * 64, "", treg.path, h=22)   # позже: живой N вырос, ключ — нет
    assert reestr.n_program(treg.path, reestr.N_PRIOR_CSV) == 1005, "живой N вырос"
    assert treg.load()["n_program"] == 1004, "ключ регистрации неизменен"


# ---- M10: sha кода — по замыканию импортов, не по каталогу

def _tree(root: Path, files: dict):
    d = root / "models_v2/gl3v/t4k3"
    d.mkdir(parents=True)
    for n, s in files.items():
        (d / f"{n}.py").write_text(s, encoding="utf-8")


def test_m10_closure_independent_and_dir_change_does_not_move_sha(tmp_path):
    _tree(tmp_path, {"a": "from models_v2.gl3v.t4k3 import b\n", "b": "X = 1\n", "c": "Y = 2\n"})
    names = [p.name for p in R.closure(("a",), tmp_path)]
    assert names == ["a.py", "b.py"]
    s0 = R.code_sha(("a",), tmp_path)
    (tmp_path / "models_v2/gl3v/t4k3/c.py").write_text("Y = 3\n")           # файл вне замыкания
    assert R.code_sha(("a",), tmp_path) == s0, "мутант «sha по каталогу» поменял бы значение"
    (tmp_path / "models_v2/gl3v/t4k3/b.py").write_text("X = 2\n")           # внутри замыкания
    assert R.code_sha(("a",), tmp_path) != s0


def test_m10_real_closure_matches_independent_walker():
    def walk(entry: str) -> set:
        todo, seen = [entry], set()
        while todo:
            m = todo.pop()
            p = R.ROOT / (m.replace(".", "/") + ".py")
            if not p.exists() or p in seen:
                continue
            seen.add(p)
            for ln in p.read_text(encoding="utf-8").splitlines():
                mm = re.match(r"\s*from (models_v2\.gl3v[\w.]*) import (.+)", ln)
                if mm:
                    todo += [mm.group(1)] + [f"{mm.group(1)}.{x.strip().split(' ')[0]}" for x in mm.group(2).replace("(", "").replace(")", "").split(",") if x.strip()]
        return seen
    ind = walk("models_v2.gl3v.t4k3.mon_full") | walk("models_v2.gl3v.t4k3.frame")
    got = set(R.closure())
    assert ind <= got, "независимое замыкание не должно содержать лишнего относительно кода"
    names = {p.relative_to(R.ROOT).as_posix() for p in got}
    assert {"models_v2/gl3v/t3c11/fit.py", "models_v2/gl3v/t4k3/reg.py", "models_v2/gl3v/t4k3/mon_full.py", "models_v2/gl3v/t4k3/frame.py"} <= names
    assert "models_v2/gl3v/t4k3/report.py" not in names and "models_v2/gl3v/t4k3/cmp.py" not in names
