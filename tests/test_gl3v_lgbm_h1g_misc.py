"""В10-H1G: замыкание кода и sha, CLI (неизвестный флаг — отказ без записи; отказы `--gate` / `--leaves` до чтения), среда `Env` (журнал чтений, границы дат),
набор «объём» не читает бары, ссылки DOPOLNENIE.md. Синтетика; реальные данные не читаются. Мира с обучениями здесь нет — файл быстрый.
"""
from __future__ import annotations

import contextlib
import pathlib
import re

import numpy as np
import pandas as pd
import pytest
from test_gl3v_lgbm_h1f_syn import mutant

from models_v2.gl3v.lgbm_h1a import guard
from models_v2.gl3v.lgbm_h1f import spec as s1f
from models_v2.gl3v.lgbm_h1g import __main__ as cli
from models_v2.gl3v.lgbm_h1g import bars, closure, env, gate, spec, table
from models_v2.gl3v.lgbm_h1g.vol_leaves import saved_parts  # noqa: F401  (импорт модуля: ошибок синтаксиса нет)

ROOT = closure.ROOT


def boom(*a, **k):
    raise AssertionError("бары M10 прочитаны")


# ---- замыкание и sha ----

def test_real_closure_has_own_h1f_h1a_and_closed_modules_and_is_stable():
    mods = [str(p.relative_to(ROOT)) for p in closure.modules()]
    for need in ("models_v2/gl3v/lgbm_h1g/gate.py", "models_v2/gl3v/lgbm_h1g/bars.py", "models_v2/gl3v/lgbm_h1g/leaves.py", "models_v2/gl3v/lgbm_h1f/gate.py",
                 "models_v2/gl3v/lgbm_h1f/pipe.py", "models_v2/gl3v/lgbm_h1a/rng.py", "models_v2/gl3v/lgbm_h1a/vol.py", "models_v2/gl3v/t4/c1_m10.py",
                 "models_v2/daily.py", "models_v2/gl3v/t3c10/fit.py", "models_v2/gl3v/t3/c2core.py", "models_v2/gl3v/lgbm_itog/calc.py"):
        assert need in mods, need
    assert not any(m.startswith("tests/") for m in mods)
    assert closure.code_sha() == closure.code_sha() and len(closure.code_sha()) == 64


@pytest.mark.parametrize("suffix", ["models_v2/gl3v/lgbm_h1g/bars.py", "models_v2/gl3v/lgbm_h1a/rng.py", "models_v2/gl3v/lgbm_h1f/score.py", "models_v2/daily.py"])
def test_mutant_byte_change_in_any_member_changes_sha(monkeypatch, suffix):
    s0, real = closure.code_sha(), pathlib.Path.read_bytes
    monkeypatch.setattr(pathlib.Path, "read_bytes", lambda self: real(self) + (b"#" if self.as_posix().endswith(suffix) else b""))
    assert closure.code_sha() != s0


def test_h1g_sha_differs_from_h1f_sha_and_h1f_closure_is_untouched():
    from models_v2.gl3v.lgbm_h1f import closure as c1f
    assert closure.code_sha() != c1f.code_sha()
    unused = {str(ROOT / "models_v2/gl3v/lgbm_h1f/__main__.py"), str(ROOT / "models_v2/gl3v/lgbm_h1f/dev_equal.py")}  # модули H1F, которые пакет не импортирует
    assert set(map(str, c1f.modules())) - set(map(str, closure.modules())) <= unused


def test_sha_cli_prints_same_sha_twice(capsys):
    outs = []
    for _ in range(2):
        assert cli.main(["--sha"]) == 0
        outs.append(capsys.readouterr().out)
    assert outs[0] == outs[1] and re.search(r"[0-9a-f]{64}", outs[0]).group(0) == closure.code_sha() and "lgbm_h1g/gate.py" in outs[0]


# ---- CLI ----

class Spy:
    scope, years, reads = "full", s1f.STEPS_FULL, []

    def __getattr__(self, name):
        raise AssertionError(f"данные читаются при отказе: {name}")


def _patch_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(spec, "OUT", tmp_path / "out")
    monkeypatch.setattr(spec, "DOCS", tmp_path / "docs")
    monkeypatch.setattr(spec, "VOROTA", tmp_path / "VOROTA.csv")
    monkeypatch.setattr(spec, "VOL_OUT", tmp_path / "vol")


def test_cli_unknown_flag_refuses_without_action(tmp_path, monkeypatch):
    _patch_paths(tmp_path, monkeypatch)
    for bad in (["--bad"], ["--gate", "--bad"], ["--chek"], [], ["--gate", "--check"], ["--gate", "--threads", "9"], ["--leaves", "--gate"], ["--dev-equal", "--sha"]):
        with pytest.raises(SystemExit) as e:
            cli.main(bad)
        assert e.value.code == 2
    assert not (tmp_path / "out").exists() and not (tmp_path / "docs").exists()


def test_cli_gate_without_vorota_row_refuses_before_data(tmp_path, monkeypatch, capsys):
    _patch_paths(tmp_path, monkeypatch)
    assert cli.main(["--gate", "--cand", "H1-5.OBA"], env=Spy()) == 1
    assert "ОТКАЗ: нет строки кандидата H1-5.OBA" in capsys.readouterr().err and not (tmp_path / "out").exists() and not (tmp_path / "docs").exists()


def test_cli_gate_for_candidate_without_bars_and_leaves_for_oba_refuse(tmp_path, monkeypatch, capsys):
    _patch_paths(tmp_path, monkeypatch)
    assert cli.main(["--gate", "--cand", "H1-5.VOL"], env=Spy()) == 1
    assert "без баров" in capsys.readouterr().err
    assert cli.main(["--leaves"], env=Spy()) == 1 and "сам --gate" in capsys.readouterr().err
    assert cli.main(["--leaves", "--cand", "H1-5.VOL"], env=Spy()) == 1 and "не открыта" in capsys.readouterr().err
    assert cli.main(["--dev-equal", "--cand", "H1-5.VOL"], env=Spy()) == 1 and "без баров" in capsys.readouterr().err
    assert not (tmp_path / "out").exists() and not (tmp_path / "docs").exists()


def test_real_env_refusal_touches_no_disk_and_no_data(tmp_path):
    """Настоящая `Env` на несуществующем корне: отказ по `VOROTA.csv` случается до любого чтения (иначе FileNotFoundError)."""
    from models_v2.gl3v.lgbm_h1f.vorota import Refusal
    with pytest.raises(Refusal, match="нет строки"):
        gate.gate("H1-5.OBA", env.Env("full", tmp_path / "нет такого"), vorota_path=tmp_path / "V.csv", out=tmp_path / "o", docs=tmp_path / "d", vol_out=tmp_path / "v")
    assert not (tmp_path / "o").exists() and not (tmp_path / "d").exists()


# ---- среда и таблица ----

@contextlib.contextmanager
def fake_source(ext, limit):
    class Sh:
        calls = [("features_all.parquet", str(limit.date()))]
    yield Sh()


def _env_world(monkeypatch, pr_dates: tuple, scope: str):
    d = pd.to_datetime(list(pr_dates))
    pr = pd.DataFrame({"date": d, "tp": d + pd.Timedelta(days=1), "ticker": "AFLT"})
    panel = pd.DataFrame({"date": d, "ticker": "AFLT", "volume": np.linspace(1e6, 2e6, len(d))})
    monkeypatch.setattr(env.access, "source", fake_source)
    monkeypatch.setattr(env.c2core, "matrix2", lambda *a, **k: (pr, None, None, None, None, None))
    monkeypatch.setattr(env.data, "load", lambda *a, **k: panel)

    def fake_table(ext, sc, journal=None):
        journal.append(("AFLT", str(spec.BAR_CUT[sc].date()), 3))
        return pd.DataFrame({"date": d, "ticker": "AFLT", "lx": 0.5, "lx5": np.nan})

    monkeypatch.setattr(bars, "bars_table", fake_table)
    return env.Env(scope, pathlib.Path("/нет/такого"))


@pytest.mark.parametrize("scope,cut", [("dev", "2021-12-31"), ("full", "2026-03-02")])
def test_env_inputs_journal_has_panel_and_bar_reads_with_scope_cut(monkeypatch, scope, cut):
    e = _env_world(monkeypatch, ("2021-12-20", "2021-12-21"), scope)
    inp, F = e.inputs(s1f.CANDS["H1-5.OBA"])
    assert list(F.columns) == ["date", "ticker", "vol20", "vol60", "lx", "lx5"] and len(F) == 2
    assert e.reads[0][1] == ("2022-01-01" if scope == "dev" else "2026-03-02") and e.reads[1] == ("bars", "AFLT", cut, 3)


def test_env_inputs_refuse_dates_past_scope_border(monkeypatch):
    with pytest.raises(guard.DevError):
        _env_world(monkeypatch, ("2021-12-30", "2022-01-03"), "dev").inputs(s1f.CANDS["H1-5.OBA"])
    with pytest.raises(RuntimeError, match="2026-03-02"):
        _env_world(monkeypatch, ("2026-02-26", "2026-03-02"), "full").inputs(s1f.CANDS["H1-5.OBA"])


def test_volume_candidate_never_reads_bars_and_mutant_is_caught(monkeypatch):
    monkeypatch.setattr(bars, "bars_table", boom)
    d = pd.bdate_range("2019-01-01", periods=30)
    panel = pd.DataFrame({"date": d, "ticker": "AFLT", "volume": np.linspace(1e6, 2e6, len(d))})
    F = table.build(s1f.CANDS["H1-5.VOL"], panel, pathlib.Path("/нет/такого"), "dev")
    assert list(F.columns) == ["date", "ticker", "vol20", "vol60"] and len(F) == len(panel)
    bad = mutant("models_v2.gl3v.lgbm_h1g.table", ("    if c.bars:\n", "    if True:\n"))
    with pytest.raises(AssertionError, match="бары M10 прочитаны"):
        bad.build(s1f.CANDS["H1-5.VOL"], panel, pathlib.Path("/нет/такого"), "dev")


def test_table_oba_dev_full_columns_and_no_duplicates(monkeypatch):
    d = pd.bdate_range("2019-01-01", periods=30)
    panel = pd.DataFrame({"date": d, "ticker": "AFLT", "volume": np.linspace(1e6, 2e6, len(d))})
    monkeypatch.setattr(bars, "bars_table", lambda ext, sc, journal=None: pd.DataFrame({"date": d[:20], "ticker": "AFLT", "lx": 1.0, "lx5": 2.0}))
    F = table.build(s1f.CANDS["H1-5.OBA"], panel, pathlib.Path("/нет/такого"), "full")
    assert F["lx"].notna().sum() == 20 and F["lx"].isna().sum() == 10, "даты панели без строки сессии — NaN"
    monkeypatch.setattr(bars, "bars_table", lambda ext, sc, journal=None: pd.DataFrame({"date": d[[0, 0]], "ticker": "AFLT", "lx": 1.0, "lx5": 2.0}))
    with pytest.raises(pd.errors.MergeError):
        table.build(s1f.CANDS["H1-5.OBA"], panel, pathlib.Path("/нет/такого"), "full")


# ---- DOPOLNENIE ----

DOP = ROOT / "docs/plany/lgbm/vorota/H1-5.OBA/DOPOLNENIE.md"


def test_dopolnenie_refs():
    """G8: каждое звено — `файл:строка` «фрагмент»: файл есть, строка есть и содержит фрагмент."""
    text = DOP.read_text(encoding="utf-8")
    refs = re.findall(r"`([\w/.\-]+\.py):(\d+)` «([^»]+)»", text)
    assert len(refs) >= 20, len(refs)
    for f, n, frag in refs:
        lines = (ROOT / f).read_text(encoding="utf-8").splitlines()
        assert int(n) <= len(lines), (f, n)
        assert frag in lines[int(n) - 1], (f, n, frag, lines[int(n) - 1])
    bullets = [x for x in text.splitlines() if x.startswith("- **")]
    assert bullets and all(re.search(r"`[\w/.\-]+\.py:\d+`", b) or "VERIFY_H1A.md" in b for b in bullets), "у каждого звена должна быть ссылка файл:строка"
    for need in ("42", "выходн", "остановк", "З2", "З3", "З4"):
        assert need in text, need
