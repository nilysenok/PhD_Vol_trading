"""В4-H1F: отказы `--gate` до чтения данных, замок до чтения, одно открытие. Синтетика; реальные данные не читаются.

Мутанты: проверки условий заменены пустыми (monkeypatch функций `vorota`); замок ставится после чтения (класс № 30, копия исходника `gate.py`); повтор разрешён.
"""
from pathlib import Path

import pytest
from test_gl3v_lgbm_h1f_syn import NAME, SHA, FakeEnv, mutant, setup_gate, world, write_mark  # noqa: F401

from models_v2.gl3v.lgbm_h1f import gate, spec, vorota
from models_v2.gl3v.lgbm_h1f.vorota import Refusal


class Spy(FakeEnv):
    """Любое обращение к данным — ошибка: отказ обязан случиться до него."""

    def inputs(self, c):
        raise AssertionError("данные читаются при отказе")

    base = saved = inputs


def _P(s):
    return spec.paths(spec.CANDS[NAME], s["out"], s["docs"])


def _touch(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("x", encoding="utf-8")


def tree(root: Path) -> list:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


CASES = {
    "status": ({"status": "запрещено"}, None), "sha": ({"sha": "b" * 64}, None),
    "other_candidate": ({"name": "H1-5.OBA"}, None),
    "no_file": ({}, lambda s: s["vorota_path"].unlink()),
    "mark_sha": ({}, lambda s: write_mark(s["out"], sha="c" * 64)), "mark_not_ok": ({}, lambda s: write_mark(s["out"], ok=False)),
    "no_mark": ({}, lambda s: _P(s)["mark"].unlink()),
    "result_exists": ({}, lambda s: _touch(_P(s)["res_csv"])), "lock_exists": ({}, lambda s: _touch(_P(s)["lock"])),
}
PATCH = {"status": "check_row", "sha": "check_row", "other_candidate": "check_row", "no_file": "check_row", "mark_sha": "check_mark",
         "mark_not_ok": "check_mark", "no_mark": "check_mark", "result_exists": "check_fresh", "lock_exists": "check_fresh"}


def attempt(tmp_path, monkeypatch, w, case: str, g=gate):
    """(исключение или None, дерево файлов до, после) — отказ не должен создавать файлов."""
    kw, prep = CASES[case]
    s = setup_gate(tmp_path, monkeypatch, w, **kw)
    if prep:
        prep(s)
    before = tree(tmp_path)
    try:
        g.gate(NAME, Spy(w), **s)
        exc = None
    except (Refusal, AssertionError) as e:
        exc = e
    return exc, before, tree(tmp_path)


@pytest.mark.parametrize("case", list(CASES))
def test_gate_refuses_before_reading_and_creates_nothing(world, tmp_path, monkeypatch, case):
    exc, before, after = attempt(tmp_path, monkeypatch, world, case)
    assert isinstance(exc, Refusal), f"{case}: ожидался отказ, получено {exc!r}"
    assert before == after, f"{case}: отказ создал файлы {set(after) - set(before)}"


@pytest.mark.parametrize("case", [c for c in CASES if c != "lock_exists"])  # замок защищён вдвойне: эксклюзивное открытие тоже отказывает
def test_mutant_condition_removed_is_caught(world, tmp_path, monkeypatch, case):
    """Подложенная ошибка: проверка условия `PATCH[case]` заменена пустой — отказа нет, гейт дошёл до чтения данных (Spy) — тест выше упал бы."""
    monkeypatch.setattr(vorota, PATCH[case], lambda *a, **k: None)
    exc, _, _ = attempt(tmp_path, monkeypatch, world, case)
    assert not isinstance(exc, Refusal)


def test_oba_gate_refuses_without_files(world, tmp_path, monkeypatch):
    s = setup_gate(tmp_path, monkeypatch, world, name="H1-5.OBA")
    before = tree(tmp_path)
    with pytest.raises(Refusal, match="бары"):
        gate.gate("H1-5.OBA", Spy(world), **s)
    assert tree(tmp_path) == before


def test_lock_exists_before_data_read_and_mutant_after_read_is_caught(world, tmp_path, monkeypatch):
    s = setup_gate(tmp_path / "a", monkeypatch, world)
    seen = []
    gate.gate(NAME, FakeEnv(world, hook=lambda: seen.append(_P(s)["lock"].exists())), **s)
    assert seen == [True], "замок обязан существовать до чтения данных"
    s2 = setup_gate(tmp_path / "b", monkeypatch, world)
    g = mutant("models_v2.gl3v.lgbm_h1f.gate", ('lock = open(p["lock"], "x", encoding="utf-8")', 'lock = open("/dev/null", "w")'),
               ("        return _open(c, env, p, sha, threads, t0)", '        r = _open(c, env, p, sha, threads, t0)\n        open(p["lock"], "x").close()\n        return r'))
    seen2 = []
    g.gate(NAME, FakeEnv(world, hook=lambda: seen2.append(_P(s2)["lock"].exists())), **s2)
    assert seen2 == [False], "мутант «замок после чтения» отличим от честного (True) — проверка выше его ловит"


def test_gate_runs_once_and_writes_all_outputs(world, tmp_path, monkeypatch):
    s = setup_gate(tmp_path, monkeypatch, world)
    r = gate.gate(NAME, FakeEnv(world), **s)
    p = _P(s)
    assert r["passed"] == "нет" and all(Path(p[k]).is_file() for k in ("res_md", "res_csv", "series", "lock", "parts", "meta"))
    assert all(p["seed"](x).is_file() for x in spec.SEEDS)
    before = tree(tmp_path)
    with pytest.raises(Refusal, match="уже открывались"):
        gate.gate(NAME, Spy(world), **s)
    assert tree(tmp_path) == before


def test_base_mismatch_removes_lock_and_computes_nothing(world, tmp_path, monkeypatch):
    s = setup_gate(tmp_path, monkeypatch, world)
    monkeypatch.setattr(spec, "BASE_M17_FULL", world["base_m17"] + 1e-3)
    env = FakeEnv(world)
    with pytest.raises(Refusal, match="сверка базы"):
        gate.gate(NAME, env, **s)
    p = _P(s)
    assert not p["lock"].exists() and not p["series"].exists() and not p["res_csv"].exists() and "saved" not in env.calls


def test_dev_part_mismatch_aborts_keeps_lock_and_writes_no_result(world, tmp_path, monkeypatch):
    s = setup_gate(tmp_path, monkeypatch, world)
    saved = {k: {x: v.copy() for x, v in d.items()} for k, d in world["saved"].items() if k != "meta"}
    saved["ens"][42].loc[saved["ens"][42].index[5], "f"] *= 1.0000001
    with pytest.raises(RuntimeError, match="dev-часть расходится"):
        gate.gate(NAME, FakeEnv({**world, "saved": saved}), **s)
    p = _P(s)
    assert p["lock"].exists() and p["abort"].exists() and not p["res_csv"].exists() and not p["series"].exists()
    assert "расходится" in p["abort"].read_text(encoding="utf-8")
