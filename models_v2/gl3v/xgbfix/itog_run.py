"""Итоговый отчёт XGBoost: `--write` пишет OTCHET_XGB.md, KOMANDY.md, proverka.sh; `--check` сверяет файлы с пересборкой и ничего не пишет.
Неизвестный флаг — код 2 без записи."""
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

from . import itog_build, itog_cmds, itog_scan
from .itog_base import Data, goal_problems


def outputs(D: Data | None = None, report_path: Path = itog_build.REPORT) -> dict[Path, str]:
    D = D or Data()
    out = {report_path: itog_build.build(D)}
    out.update(itog_cmds.targets())
    return out


def problems(D: Data | None = None) -> list[str]:
    D = D or Data()
    return goal_problems(D) + itog_scan.scan_all()


def check(files: dict[Path, str] | None = None) -> list[str]:
    files = files if files is not None else outputs()
    bad = []
    for p, text in files.items():
        if not p.exists():
            bad.append(f"{p.name}: файла нет")
        elif p.read_text(encoding="utf-8") != text:
            bad.append(f"{p.name}: расходится с пересборкой из csv листов")
    return bad + problems()


def write() -> int:
    D = Data()
    probs = problems(D)
    if probs:
        print("\n".join(probs), file=sys.stderr)
        return 1
    for p, text in outputs(D).items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        if p.suffix == ".sh":
            os.chmod(p, p.stat().st_mode | stat.S_IXUSR)
    return 0


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print("использование: --write | --check", file=sys.stderr)
        return 2
    if argv[0] == "--write":
        return write()
    bad = check()
    print("\n".join(bad) if bad else "check: ok")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
