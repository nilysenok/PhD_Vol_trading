"""Архив входов закрытого выпуска OTD: `OTD/PLAN.md`, `OTD/AGENTY.csv` -> `OTD/arhiv/R<n>/OTD/` (классы № 178 / 215).

Кто и когда пишет: дирижёр (или лист закрытия) один раз, когда выпуск R<n> закрывается (выходит R<n+1>), до правки живых PLAN.md и AGENTY.csv под следующий цикл.
Запуск: `python3 -W ignore -m models_v2.gl3v.otd.arhiv_write <n> [<коммит>]` — файлы берутся из коммита, где записан `OTCHET_R<n>.md` (последний, по `git log`), или из названного. Существующий архив не перезаписывается.
`Src(closed=n).real()` читает эти копии вместо живых; после записи пересборка отчёта должна совпасть с ним побайтно (`otchet --check`).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from .src import ROOT, P, OtdError

FILES = ("OTD/PLAN.md", "OTD/AGENTY.csv", "VERIFY_STATUS_ITOG.csv", "STAT/SLOZHNOST_V2.csv")


def _git(root: Path, *a: str) -> bytes:
    r = subprocess.run(["git", "-C", str(root), *a], capture_output=True)
    if r.returncode != 0:
        raise OtdError(f"git {' '.join(a)}: {r.stderr.decode('utf-8', 'replace').strip()}")
    return r.stdout


def write_arhiv(n: int, rev: str | None = None, root: Path = ROOT) -> list:
    """Копирует входы из коммита `rev` (по умолчанию — последний коммит с `OTCHET_R<n>.md`) в архив выпуска; существующий файл — отказ."""
    root = Path(root)
    if rev is None:
        rev = _git(root, "log", "-1", "--format=%H", "--", f"{P}OTCHET_R{n}.md").decode().strip()
        if not rev:
            raise OtdError(f"нет коммита с {P}OTCHET_R{n}.md")
    done = []
    for rel in FILES:
        dst = root / P / f"OTD/arhiv/R{n}" / rel
        if dst.exists():
            raise OtdError(f"архив уже есть: {dst.relative_to(root)}")
    for rel in FILES:
        data = _git(root, "show", f"{rev}:{P}{rel}")
        dst = root / P / f"OTD/arhiv/R{n}" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        done.append(str(dst.relative_to(root)))
    return done


if __name__ == "__main__":
    try:
        print("\n".join(write_arhiv(int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None)))
    except (OtdError, ValueError, IndexError) as e:
        print(f"ОТКАЗ: {e}")
        sys.exit(1)
