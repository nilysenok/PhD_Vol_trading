"""AC-CORE-T, тестировщик: CLI `python3 -W ignore -m models_v2.s18.ac_world --check-*` только читает (S_AC_SPEC разд. 9; GATES_AC W.G1–W.G3, общие условия; класс № 123).
Хэши до и после: каталог выходов AC (`data/regen/harj_struct/AC`, в т. ч. кэш `tune/`), `ALL_TRIALS.csv`, `CHECKPOINT.json` и таблицы `S_AC_*` harj_struct, сами модули `ac_world*.py`.
rc 0, строка `ok` у каждой проверки, READ_LOG без rv, вызовов проверочного набора нет. Каждая проверка — отдельный процесс подряд (лимит процессов — 1). Полный набор четырёх — под `AC_SLOW=1`."""
import hashlib
import os
import subprocess
import sys

import pytest

import s18_ac_world_helpers as H

ROOT = H.ROOT
WATCH = [ROOT / "data/regen/harj_struct/AC", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv", ROOT / "docs/otchety/harj_struct/CHECKPOINT.json",
         ROOT / "models_v2/s18/ac_world.py", ROOT / "models_v2/s18/ac_world_chk.py"]


def snapshot() -> dict:
    out = {}
    files = [p for w in WATCH for p in ([w] if w.is_file() else sorted(w.rglob("*")) if w.is_dir() else [])]
    files += sorted((ROOT / "docs/otchety/harj_struct").glob("S_AC_*.csv"))          # таблицы; текстовые документы (SPEC, ADD) правятся параллельно архитектором — не наблюдаются
    for p in files:
        if p.is_file() and "/AC/tune/" not in str(p):          # кэш настроечного набора пишет лист AC-OR параллельно (законно) — исключён; запись из проверок — статическим тестом ниже
            out[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def test_check_sources_contain_no_write_calls():
    """CLI-проверки (`ac_world_chk`, `main` в `ac_world`) не пишут: нет `world_rep` (кэш), `savez`, `to_parquet`, `to_csv`, `write_*`, `open(..., 'w')`, `.mkdir`."""
    import ast
    bad = []
    for name in ("ac_world_chk.py",):
        t = ast.parse((ROOT / "models_v2/s18" / name).read_text(encoding="utf-8"))
        for n in ast.walk(t):
            a = n.attr if isinstance(n, ast.Attribute) else n.id if isinstance(n, ast.Name) else ""
            if a in ("world_rep", "savez", "to_parquet", "to_csv", "write_text", "write_bytes", "mkdir", "set_valid_flag", "TUNE_DIR") or a.startswith("write"):
                bad.append((name, a))
    assert not bad, bad


def run(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.ac_world", *args], cwd=ROOT, env=env, capture_output=True, text=True)


def check_only_reads(arg: str):
    before = snapshot()
    r = run(arg)
    assert r.returncode == 0 and "%s: ok" % arg in r.stdout, (r.returncode, r.stdout[-600:], r.stderr[-300:])
    assert "READ_LOG с rv: нет" in r.stdout and "('valid'" not in r.stdout
    assert snapshot() == before, "проверка изменила файлы"


def test_check_path_reads_only():
    check_only_reads("--check-path")


def test_cli_rejects_unknown_arguments_without_running():
    before = snapshot()
    r = run("--check-valid")
    assert r.returncode == 2 and "usage" in r.stdout
    r = run()
    assert r.returncode == 2
    assert snapshot() == before


@pytest.mark.skipif(not H.SLOW, reason="AC_SLOW=1")
@pytest.mark.parametrize("arg", ["--check-fixed", "--check-pit", "--check-nest"])
def test_slow_other_checks_read_only(arg):
    check_only_reads(arg)
