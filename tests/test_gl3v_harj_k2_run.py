"""HARJ-K2, порядок работ: регистрация до счёта (реестр во временном файле, боевой не трогается), отказ до записи, `--check` ничего не пишет, запись выбора раньше full ступеней выше, неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json

import pytest

from models_v2.gl3v.harj_k2 import reg, run, spec as S
from tests.test_gl3v_harj_k2_mut import mutant


@pytest.fixture
def tmp_env(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "REGISTRY", tmp_path / "REESTR.csv")
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    monkeypatch.setattr(S, "DOCS", tmp_path / "docs")
    monkeypatch.setattr(S, "inputs_sha", lambda: "i" * 64)
    return tmp_path


def snapshot(root) -> dict:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_register_needs_scan_then_14_pairs_once(tmp_env):
    with pytest.raises(SystemExit):
        reg.register_all()  # скана (SKAN.csv) нет
    assert not reg.rows()
    (S.DOCS).mkdir()
    (S.DOCS / "SKAN.csv").write_text("x", encoding="utf-8")
    ids = reg.register_all()
    assert len(ids) == 14 and {r["h"] for r in reg.rows()} == {"1", "5"} and all(i.startswith("LS2.H") for i in ids)
    before = snapshot(tmp_env)
    with pytest.raises(SystemExit):
        reg.register_all()  # повторная регистрация — отказ, реестр не меняется
    assert snapshot(tmp_env) == before
    reg.need_registered()
    for st in S.ALL:
        reg.record(st, 0.4)
    assert reg.check() == [] and reg.counts()["res"] == 14


def test_changed_code_or_missing_pair_blocks_calculation(tmp_env, monkeypatch):
    S.DOCS.mkdir()
    (S.DOCS / "SKAN.csv").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit):
        reg.need_registered()
    reg.register_all()
    reg.need_registered()
    monkeypatch.setattr(S, "code_sha", lambda: "0" * 64)
    with pytest.raises(SystemExit):
        reg.need_registered()


def test_check_and_unknown_flag_write_nothing(tmp_env, capsys):
    before = snapshot(tmp_env)
    assert run.main(["--check"]) == 1  # прогона нет — красное, но без записи
    assert run.main(["--freeze"]) == 2 and run.main([]) == 2
    assert snapshot(tmp_env) == before


def test_mutant_check_that_writes_is_caught(tmp_env):
    mut = mutant("models_v2.gl3v.harj_k2.run", ("        bad = reg.check() + out.check()\n", "        S.OUT.mkdir(parents=True, exist_ok=True)\n        (S.OUT / 'x').write_text('1')\n        bad = reg.check() + out.check()\n"))
    before = snapshot(tmp_env)
    mut.main(["--check"])
    assert snapshot(tmp_env) != before, "мутант пишет — проверка снимка обязана это видеть"


def test_walk_writes_choice_before_full_of_higher_steps(tmp_env, monkeypatch):
    """cmd_walk: на каждом горизонте запись выбора (VYBOR.md) раньше full ступеней выше выбранной; full ступеней обхода — по порядку лестницы."""
    S.OUT.mkdir()
    steps = {st.id: {"admission": {"admitted": True}} for st in S.ALL}
    (S.OUT / run.DEV).write_text(json.dumps({"steps": steps}), encoding="utf-8")
    q = {"LS2.H1.1a": 0.43, "LS2.H5.1a": 1.3, "LS2.H5.1b": 0.70}
    ev = []

    def fake_full(st, store):
        ev.append(("full", st.id))
        store[st.id] = {"m17_full": q[st.id]}
        return q[st.id]

    def fake_vybor(h, st, qq, seen):
        ev.append(("vybor", st.id if st else None))

    monkeypatch.setattr(run, "_full_step", fake_full)
    monkeypatch.setattr(run, "_write_vybor", fake_vybor)
    run.cmd_walk()
    assert ev == [("full", "LS2.H1.1a"), ("vybor", "LS2.H1.1a"), ("full", "LS2.H5.1a"), ("full", "LS2.H5.1b"), ("vybor", "LS2.H5.1b")]
    assert json.loads((S.OUT / run.WALK).read_text())["chosen"] == {"1": "LS2.H1.1a", "5": "LS2.H5.1b"}


def test_vybor_is_written_once(tmp_env):
    run._write_vybor(1, S.by(1, "1a"), 0.43, {"LS2.H1.1a": 0.43})
    text = (S.DOCS / "H1" / "VYBOR.md").read_text(encoding="utf-8")
    assert "Выбрана ступень H1-1a" in text and "0.430000" in text and "Время записи" in text
    with pytest.raises(SystemExit):
        run._write_vybor(1, S.by(1, "1b"), 0.40, {})
    assert (S.DOCS / "H1" / "VYBOR.md").read_text(encoding="utf-8") == text
