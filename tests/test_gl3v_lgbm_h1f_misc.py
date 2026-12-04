"""В4-H1F: бары M10 не читаются у H1-5.VOL (тест), замыкание кода и его sha, CLI (неизвестный флаг — отказ без записи), формат VOROTA.csv, ссылки DOPOLNENIE.md.

Мутанты: «читать бары всегда» (функция чтения баров вызвана при наборе «объём»); правка файла замыкания не меняет sha.
"""
import re
from pathlib import Path

import pytest
from test_gl3v_lgbm_h1f_syn import NAME, SHA, FakeEnv, mutant, write_vorota, world  # noqa: F401

from models_v2.gl3v.lgbm_h1a import rng
from models_v2.gl3v.lgbm_h1f import __main__ as cli
from models_v2.gl3v.lgbm_h1f import closure, spec, table, vorota

ROOT = closure.ROOT


def boom(*a, **k):
    raise AssertionError("бары M10 прочитаны")


def test_vol_candidate_never_reads_bars(world, tmp_path, monkeypatch):
    monkeypatch.setattr(rng, "load_bars", boom)
    monkeypatch.setattr(rng, "lx_feats", boom)
    F = table.build(spec.CANDS["H1-5.VOL"], world["Pd"], tmp_path, "dev")
    assert list(F.columns) == ["date", "ticker", "vol20", "vol60"] and len(F) == len(world["Pd"])
    bad = mutant("models_v2.gl3v.lgbm_h1f.table", ("    if c.bars:\n", "    if True:\n"))
    with pytest.raises(AssertionError, match="бары M10 прочитаны"):
        bad.build(spec.CANDS["H1-5.VOL"], world["Pd"], tmp_path, "dev")


def test_oba_full_refuses_before_any_bar_read(world, tmp_path, monkeypatch):
    monkeypatch.setattr(rng, "load_bars", boom)
    with pytest.raises(table.BarsNotPrepared):
        table.build(spec.CANDS["H1-5.OBA"], world["P"], tmp_path, "full")


def tree(files: dict, root: Path) -> Path:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


def mini(root: Path) -> Path:
    return tree({"models_v2/__init__.py": "", "models_v2/gl3v/__init__.py": "", "models_v2/gl3v/a/__init__.py": "",
                 "models_v2/gl3v/a/main.py": "from models_v2.gl3v import b\n\ndef f():\n    from . import c\n    import models_v2.gl3v.e\n    import numpy\n",
                 "models_v2/gl3v/b.py": "X = 1\n", "models_v2/gl3v/a/c.py": "Y = 1\n",
                 "models_v2/gl3v/e.py": "E = 1\n", "models_v2/gl3v/d.py": "D = 1\n"}, root)


def test_closure_follows_static_imports_including_inner_and_relative(tmp_path):
    root = mini(tmp_path)
    got = [str(p.relative_to(root)) for p in closure.modules(root / "models_v2/gl3v/a", root)]
    assert got == ["models_v2/__init__.py", "models_v2/gl3v/__init__.py", "models_v2/gl3v/a/__init__.py", "models_v2/gl3v/a/c.py", "models_v2/gl3v/a/main.py",
                   "models_v2/gl3v/b.py", "models_v2/gl3v/e.py"]


def test_closure_sha_changes_with_any_member_and_not_with_outsider(tmp_path):
    root = mini(tmp_path)
    mods = closure.modules(root / "models_v2/gl3v/a", root)
    s0 = closure.code_sha(mods, root)
    assert closure.code_sha(closure.modules(root / "models_v2/gl3v/a", root), root) == s0
    (root / "models_v2/gl3v/d.py").write_text("D = 2\n")  # вне замыкания
    assert closure.code_sha(mods, root) == s0
    for rel in ("models_v2/gl3v/b.py", "models_v2/gl3v/e.py", "models_v2/gl3v/a/c.py"):  # внутри — каждое меняет sha
        p = root / rel
        old = p.read_text()
        p.write_text(old + "# правка\n")
        assert closure.code_sha(mods, root) != s0, rel
        p.write_text(old)
    assert closure.code_sha(mods, root) == s0


def test_real_closure_has_own_and_lgbm_and_closed_modules_and_is_stable():
    mods = [str(p.relative_to(ROOT)) for p in closure.modules()]
    for need in ("models_v2/gl3v/lgbm_h1f/gate.py", "models_v2/gl3v/lgbm_h1a/vol.py", "models_v2/gl3v/lgbm_h1a/walk.py", "models_v2/gl3v/lgbm_h1b/tr.py",
                 "models_v2/gl3v/t3c10/fit.py", "models_v2/gl3v/t3/c2core.py", "models_v2/gl3v/t3/post.py", "models_v2/gl3v/t3c5/fit.py"):
        assert need in mods, need
    assert not any(m.startswith("tests/") for m in mods)
    assert closure.code_sha() == closure.code_sha() and len(closure.code_sha()) == 64


def test_cli_unknown_flag_refuses_without_action(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(spec, "OUT", tmp_path / "out")
    for bad in (["--bad"], ["--gate", "--bad"], ["--chek"], [], ["--gate", "--check"], ["--gate", "--threads", "9"]):
        with pytest.raises(SystemExit) as e:
            cli.main(bad)
        assert e.value.code == 2
    assert not (tmp_path / "out").exists()


def test_cli_gate_without_vorota_row_refuses_before_data(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(spec, "OUT", tmp_path / "out")
    monkeypatch.setattr(spec, "DOCS", tmp_path / "docs")
    monkeypatch.setattr(spec, "VOROTA", tmp_path / "VOROTA.csv")

    class Spy(FakeEnv):
        def inputs(self, c):
            raise AssertionError("данные читаются")
    assert cli.main(["--gate", "--cand", NAME], env=Spy({})) == 1
    assert "ОТКАЗ" in capsys.readouterr().err and not (tmp_path / "out").exists() and not (tmp_path / "docs").exists()


def test_vorota_csv_format_example_is_parsed(tmp_path):
    p = tmp_path / "VOROTA.csv"
    p.write_text(vorota.HEADER + "\n" + f"{NAME},отозвано,{'b' * 64},2026-12-04,старая\n{NAME},{spec.READY},{SHA},2026-12-05,ворота № 2 (Л-004)\n", encoding="utf-8")
    assert vorota.last_row(NAME, p)["code_sha256"] == SHA
    vorota.check_row(NAME, SHA, p)
    with pytest.raises(vorota.Refusal):
        vorota.check_row(NAME, "x" * 64, p)
    write_vorota(p, status="отозвано")  # последняя строка решает
    with pytest.raises(vorota.Refusal, match="статус"):
        vorota.check_row(NAME, SHA, p)


DOP = ROOT / "docs/plany/lgbm/vorota/H1-5.VOL/DOPOLNENIE.md"


def test_dopolnenie_refs():
    """G5: каждое звено — `файл:строка` «фрагмент»: файл есть, строка есть и содержит фрагмент."""
    text = DOP.read_text(encoding="utf-8")
    refs = re.findall(r"`([\w/.\-]+\.py):(\d+)` «([^»]+)»", text)
    assert len(refs) >= 25, len(refs)
    for f, n, frag in refs:
        lines = (ROOT / f).read_text(encoding="utf-8").splitlines()
        assert int(n) <= len(lines), (f, n)
        assert frag in lines[int(n) - 1], (f, n, frag, lines[int(n) - 1])
    bullets = [x for x in text.splitlines() if x.startswith("- **")]
    assert bullets and all(re.search(r"`[\w/.\-]+\.py:\d+`", b) for b in bullets), "у каждого звена должна быть ссылка файл:строка"
