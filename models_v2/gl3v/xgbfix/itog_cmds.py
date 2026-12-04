"""KOMANDY.md и proverka.sh: перечень проверок листов XGBoost и один итог «XGB ПРОВЕРКА: ЗЕЛЁНАЯ / КРАСНАЯ». Выводятся кодом из состава файлов."""
from __future__ import annotations

from pathlib import Path

from .itog_base import ROOT

OUT = ROOT / "docs/plany/xgb/itog"
PKG = "models_v2.gl3v.xgbfix"
CHECKS = (("h5", f"{PKG}.h5_main"), ("h22", f"{PKG}.h22_run"), ("spec", f"{PKG}.spec_run"), ("razl", f"{PKG}.razl_run"),
          ("tabl28", f"{PKG}.tabl28_run"), ("итог", f"{PKG}.itog_run"), ("лестница XL6", "models_v2.gl3v.lest_xg5.run"))
PYTEST_GLOBS = ("tests/test_gl3v_xgbfix_*.py", "tests/test_gl3v_lest_xg5_*.py")
ENV = "OMP_NUM_THREADS=2"
RUN = "python3 -W ignore"


def commands() -> list[tuple[str, str]]:
    return [(label, f"{ENV} {RUN} -m {mod} --check") for label, mod in CHECKS]


def tests(root: Path = ROOT) -> list[str]:
    found = sorted({p.relative_to(root).as_posix() for g in PYTEST_GLOBS for p in root.glob(g)})
    return found


def pytest_command(root: Path = ROOT) -> str:
    return f"{ENV} {RUN} -m pytest -q -p no:cacheprovider " + " ".join(tests(root))


def komandy_md(root: Path = ROOT) -> str:
    lines = ["# Команды проверки XGBoost", "",
             "Все команды запускаются из корня копии; только чтение, ничего не пишут. Одна команда на всё — `bash docs/plany/xgb/itog/proverka.sh` (печатает последней строкой «XGB ПРОВЕРКА: ЗЕЛЁНАЯ» или «КРАСНАЯ», код возврата 0 или 1).", "",
             "## `--check` модулей", ""]
    lines += [f"- {label}: `{cmd}`" for label, cmd in commands()]
    lines += ["", "## pytest (явный список файлов)", "", "```", pytest_command(root), "```", "", f"Файлов тестов в списке: {len(tests(root))}."]
    return "\n".join(lines) + "\n"


def proverka_sh(root: Path = ROOT) -> str:
    body = ['#!/bin/bash', '# Сгенерировано itog_cmds.py; правка — через генератор.', 'cd "$(dirname "$0")/../../../.." || exit 2', "bad=0"]
    for label, cmd in commands():
        body += [f'echo "== {label}"', f'{cmd} || {{ echo "КРАСНОЕ: {label}"; bad=1; }}']
    body += ['echo "== pytest"', f'{pytest_command(root)} || {{ echo "КРАСНОЕ: pytest"; bad=1; }}',
             'if [ "$bad" -eq 0 ]; then echo "XGB ПРОВЕРКА: ЗЕЛЁНАЯ"; exit 0; fi', 'echo "XGB ПРОВЕРКА: КРАСНАЯ"', "exit 1"]
    return "\n".join(body) + "\n"


def targets(root: Path = ROOT) -> dict[Path, str]:
    return {OUT / "KOMANDY.md": komandy_md(root), OUT / "proverka.sh": proverka_sh(root)}
