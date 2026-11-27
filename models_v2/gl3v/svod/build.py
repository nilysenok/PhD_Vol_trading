"""CLI: `python3 -W ignore -m models_v2.gl3v.svod.build --write|--check|--check-known`."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from . import data, render

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "docs/otchety/gl3v/SVOD"
M17_ALL = ROOT / "docs/otchety/gl3v/M17/M17_ALL.csv"
OUT = SRC / "SVOD.md"


def collect(src: Path = SRC, m17_path: Path = M17_ALL) -> tuple[str | None, list]:
    """Собрать документ без времени; (None, отказы), если источники не проходят правила."""
    probs: list = []
    parts = {}
    for name in ("TSELI", "STATUSY", "OCHERED"):
        parts[name], p = data.read_csv(src / f"{name}.csv", name)
        probs += p
    if not m17_path.exists():
        return None, probs + [f"нет файла {m17_path.name}"]
    lines, och, p = data.assemble(parts["TSELI"], parts["STATUSY"], parts["OCHERED"], data.read_m17(m17_path))
    probs += p
    return (None if probs else render.document(lines, och, "{время}")), probs


def _stamp() -> str:
    return subprocess.run(["date", "+%d.%m.%Y %H:%M"], capture_output=True, text=True, check=True).stdout.strip()


def cmd_write() -> int:
    text, probs = collect()
    if text is None:
        print("ОТКАЗ: " + "; ".join(probs))
        return 1
    OUT.write_text(text.replace("{время}", _stamp()), encoding="utf-8")
    print(f"записан {OUT.relative_to(ROOT)}")
    return 0


def cmd_check() -> int:
    text, probs = collect()
    if text is None:
        print("ОТКАЗ: " + "; ".join(probs))
        return 1
    if not OUT.exists():
        print(f"ОТКАЗ: нет файла {OUT.relative_to(ROOT)}")
        return 1
    if render.normalize(OUT.read_text(encoding="utf-8")) != render.normalize(text):
        print("ОТКАЗ: SVOD.md расходится с пересборкой из источников (строка времени не сравнивается)")
        return 1
    print("сверка ок")
    return 0


def cmd_known() -> int:
    from .known import run
    return run()


def main(argv: list) -> int:
    cmds = {"--write": cmd_write, "--check": cmd_check, "--check-known": cmd_known}
    if len(argv) != 1 or argv[0] not in cmds:
        print(f"использование: python3 -W ignore -m models_v2.gl3v.svod.build {' | '.join(cmds)} (неизвестный аргумент: {argv})",
              file=sys.stderr)
        return 2
    return cmds[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
