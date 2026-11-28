"""Р4-NI2, п. 3: снимок входов FIX с sha у генераторов STAT (класс № 178 в седьмой раз): `--check` считает по снимку, а не по живому манифесту.
Синтетика — во временном каталоге; боевой прогон — три генератора проверяются при подменённом (пустом) каталоге живых манифестов. Тест в сеть не ходит."""
from __future__ import annotations

import contextlib
import json
import re

import pytest

from models_v2.gl3v.stat import csvio, ni_fix, series as S, slozhnost, tekushchie


def fake_manifest(n: int) -> dict:
    return {"commit": "c" * 40, "versions": [{"model": "M", "role": "exact", "series_id": f"V{i}", "kl": "KL0", "recommended": i == 0, "n_inputs": 3.0,
                                              "series": {}, "numbers": {"m17_dev": 0.3 + i / 100, "m17_full": 0.4}} for i in range(n)]}


@pytest.fixture()
def env(tmp_path, monkeypatch):
    fix, stat = tmp_path / "FIX", tmp_path / "STAT"
    fix.mkdir()
    stat.mkdir()
    monkeypatch.setattr(S, "FIX", fix)
    monkeypatch.setattr(S, "STAT", stat)
    for h in (1, 5, 22):
        (fix / f"FIX_h{h}.json").write_text(json.dumps(fake_manifest(2)), encoding="utf-8")
    return fix, stat


def gen(stat):
    """Генератор-образец: результат — число версий горизонтов и их М17 dev из `fix_versions` (как читают STAT-модули)."""
    out = stat / "X.csv"
    build = lambda: ";".join(f"{len(S.fix_versions(h))}:{sum(v['numbers']['m17_dev'] for v in S.fix_versions(h)):.4f}" for h in (1, 5, 22)) + "\n"  # noqa: E731
    return lambda a: csvio.run(a, out, build, "x", snap=True), out


def test_write_makes_snapshot_with_sha_and_check_reads_it(env):
    fix, stat = env
    run, out = gen(stat)
    assert run(["--write"]) == 0
    snap = json.loads((stat / "INPUTS/x_FIX.json").read_text(encoding="utf-8"))
    assert set(snap) == {"1", "5", "22"} and all(re.fullmatch(r"[0-9a-f]{64}", s["manifest_sha256"]) for s in snap.values())
    assert snap["1"]["versions"][0]["series_id"] == "V0" and "numbers" in snap["1"]["versions"][0]
    before = (out.stat().st_mtime_ns, (stat / "INPUTS/x_FIX.json").stat().st_mtime_ns)
    assert run(["--check"]) == 0
    assert before == (out.stat().st_mtime_ns, (stat / "INPUTS/x_FIX.json").stat().st_mtime_ns)  # --check ничего не пишет


def test_reissue_of_live_manifests_keeps_check_green(env):
    """Переиздание FIX (манифесты заменены: другие версии, числа) не краснит проверку закрытого генератора."""
    fix, stat = env
    run, _ = gen(stat)
    assert run(["--write"]) == 0
    for h in (1, 5, 22):
        (fix / f"FIX_h{h}.json").write_text(json.dumps(fake_manifest(3)), encoding="utf-8")
    assert run(["--check"]) == 0
    (fix / "FIX_h1.json").unlink()  # живого манифеста нет вовсе
    assert run(["--check"]) == 0


def test_tampered_snapshot_and_missing_snapshot_are_red(env):
    fix, stat = env
    run, out = gen(stat)
    run(["--write"])
    p = stat / "INPUTS/x_FIX.json"
    snap = json.loads(p.read_text(encoding="utf-8"))
    snap["5"]["versions"][0]["numbers"]["m17_dev"] += 0.01  # подмена числа во входе
    p.write_text(json.dumps(snap), encoding="utf-8")
    assert run(["--check"]) == 1
    p.unlink()
    assert run(["--check"]) == 1  # нет снимка — отказ, а не пересчёт по живому манифесту
    assert not p.exists()


def test_mutation_snapshot_ignored_is_caught(env, monkeypatch):
    """Мутант: `use_snapshot` ничего не делает (читается живой манифест) — после переиздания проверка краснеет, значит тест выше ловит мутанта."""
    fix, stat = env
    run, _ = gen(stat)
    run(["--write"])
    monkeypatch.setattr(S, "use_snapshot", lambda snap: contextlib.nullcontext())
    for h in (1, 5, 22):
        (fix / f"FIX_h{h}.json").write_text(json.dumps(fake_manifest(3)), encoding="utf-8")
    assert run(["--check"]) == 1


def test_unknown_flag_refuses_before_snapshot(env):
    fix, stat = env
    run, _ = gen(stat)
    assert run(["--help"]) == 2 and not (stat / "INPUTS").exists()


@pytest.mark.parametrize("mod", [ni_fix, slozhnost, tekushchie])
def test_real_generators_check_without_live_manifests(mod, tmp_path, monkeypatch):
    """Боевой снимок: при пустом каталоге живых манифестов `--check` каждого из трёх генераторов зелёный (rc 0)."""
    empty = tmp_path / "FIX"
    empty.mkdir()
    monkeypatch.setattr(S, "FIX", empty)
    assert mod.main(["--check"]) == 0
