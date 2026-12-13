"""AC-EVAL / AC-DOC, CLI `--check` подпроцессом на копии (AC-M12 / M8b), тестировщик: `python3 -m models_v2.s18.ac_eval --check | --check-2x2` и `ac_doc --check` не меняют ни один выход и CHECKPOINT (sha до и после); мутант — копия модуля,
пишущая файл в блоке `if __name__ == "__main__"` ПОСЛЕ проверки (внутренний хэш `check()` его не видит), — обязан давать изменение снимка. Пути — переменные окружения AC_CKPT, AC_REP, AC_TRIALS; боевые файлы не пишутся. Для `ac_run --check*`
аналог — `test_s18_ac_run.py::test_check_inputs_cli_reads_only_and_mutation_that_writes_is_caught` (общий блок `--check` / `--check-inputs`)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

import s18_ac_eval_helpers as H
from models_v2.s18 import ac_doc as DOC
from models_v2.s18 import ac_eval as E

ROOT = E.ROOT


def snap(tp):
    return {str(p): H.sha(p) for p in sorted(Path(tp).rglob("*")) if p.is_file()}


def run(script, args, tp, c, rep):
    env = dict(os.environ, AC_CKPT=str(c), AC_REP=str(rep), AC_TRIALS=str(Path(tp) / "ALL_TRIALS.csv"), PYTHONPATH=str(ROOT))
    if script is None:
        return None
    cmd = [sys.executable, "-W", "ignore", *script, *args]
    return subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)


def stage(tp, with_report=False):
    c, rep = H.checkpoint(tp, "0d")
    E.write(rep, c)
    if with_report:
        (rep / DOC.REPORT).write_text(DOC.current(rep, c, trials=Path(tp) / "ALL_TRIALS.csv"), encoding="utf-8")
    return c, rep


def mutant_script(mod, tmp, marker, add):
    src = Path(mod.__file__).read_text(encoding="utf-8")
    assert src.count(marker) == 1, marker
    p = Path(tmp) / "mut_main.py"
    p.write_text(src.replace(marker, marker + add), encoding="utf-8")
    return [str(p)]


@pytest.mark.parametrize("flag", ["--check", "--check-2x2"])
def test_ac_eval_cli_check_reads_only_and_mutation_that_writes_is_caught(tmp_path, flag):
    c, rep = stage(tmp_path / "w")
    before = snap(tmp_path / "w")
    p = run(["-m", "models_v2.s18.ac_eval"], [flag], tmp_path / "w", c, rep)
    assert p.returncode == 0 and "ok" in p.stdout, p.stdout + p.stderr
    assert snap(tmp_path / "w") == before
    marker = '        b = check() if a == ["--check"] else check_2x2()\n'
    q = run(mutant_script(E, tmp_path, marker, '        (REP / "S_AC_DEC.csv").write_text("x", encoding="utf-8")\n'), [flag], tmp_path / "w", c, rep)
    assert q.returncode in (0, 1) and snap(tmp_path / "w") != before                        # мутант изменил выход — тест ловит


def test_ac_doc_cli_check_reads_only_and_mutation_that_writes_is_caught(tmp_path):
    c, rep = stage(tmp_path / "w", with_report=True)
    before = snap(tmp_path / "w")
    p = run(["-m", "models_v2.s18.ac_doc"], ["--check"], tmp_path / "w", c, rep)
    assert p.returncode == 0 and "ok" in p.stdout, p.stdout + p.stderr
    assert snap(tmp_path / "w") == before
    marker = '        b = {"--check": K.check, "--check-phrase": K.check_phrase, "--check-limits": K.check_limits}[a[0]]()\n'
    q = run(mutant_script(DOC, tmp_path, marker, '        (REP / REPORT).write_text("x", encoding="utf-8")\n'), ["--check"], tmp_path / "w", c, rep)
    assert snap(tmp_path / "w") != before
