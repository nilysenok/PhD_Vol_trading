"""CLI: `python3 -W ignore -m models_v2.gl3v.svod.build --write|--check|--check-known`."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from . import data, render

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "docs/otchety/gl3v/SVOD"
M17_ALL = ROOT / "docs/otchety/gl3v/M17/M17_ALL.csv"
TAB_CELLS = ROOT / "docs/otchety/gl3v/TAB/TAB_CELLS.csv"
U_TABLE = ROOT / "docs/otchety/gl3v/U/U_TABLE.csv"
ZAPUSKI = ROOT / "docs/otchety/gl3v/ZAPUSKI.csv"  # журнал запусков (Р3-ЖЗ); живой — в `--check` не сравнивается и не входит в «новее SVOD.md»
OUT = SRC / "SVOD.md"


OWNER = (("GARCH", "GJR-GARCH"), ("GJR", "GJR-GARCH"), ("LSTM", "LSTM"), ("GRU", "GRU"), ("HAR", "HAR-J"), ("XGB", "XGBoost"),
         ("LGB", "LightGBM"), ("LIGHT", "LightGBM"), ("HYB", "Гибрид"), ("T4", "Гибрид"))  # поле `model` журнала -> модель сводки (по вхождению)


def owner(model: str) -> str | None:
    up = model.upper()
    return next((m for k, m in OWNER if k in up), None)


def active(path: Path = ZAPUSKI, alive=None) -> tuple[dict | None, str]:
    """Активные расчёты из `ZAPUSKI.csv` (последняя строка по task_id = running): (модель -> текст, строка о незакреплённых). Нет файла — (None, "")."""
    if not path.exists():
        return None, ""
    from ..common import zapusk
    alive = alive or zapusk.alive
    by: dict = {}
    other = []
    for r in zapusk.latest(zapusk.read(path)).values():
        if r["status"] != "running":
            continue
        txt = f"{r['task_id']} (pid {r['pid']}, h={r['h']}{'' if alive(int(r['pid'])) else '; процесс пропал'})"
        m = owner(r["model"])
        (by.setdefault(m, []) if m else other).append(txt)
    out = {m: "; ".join(v) for m, v in by.items()}
    return out, ("Не привязанные к модели активные расчёты (снимок журнала): " + "; ".join(other) if other else "")


def collect(src: Path = SRC, m17_path: Path = M17_ALL, tab: Path = TAB_CELLS, utab: Path = U_TABLE,
            root: Path = ROOT) -> tuple[str | None, list, list]:
    """Документ без времени (None, если источники не проходят правила), отказы и список файлов-входов (для проверки «новее SVOD.md»)."""
    probs: list = []
    parts = {}
    for name in ("TSELI", "STATUSY", "OCHERED"):
        parts[name], p = data.read_csv(src / f"{name}.csv", name)
        probs += p
    need = [m17_path, tab, utab]
    probs += [f"нет файла {p.name}" for p in need if not p.exists()]
    if probs:
        return None, probs, []
    d = {"m17": data.read_m17(m17_path), "printed": data.read_print(tab), "utab": data.read_utable(utab)}
    lines, och, p = data.assemble(parts["TSELI"], parts["STATUSY"], parts["OCHERED"], d, lambda rel: (root / rel).is_file())
    probs += p
    ins = [src / f"{n}.csv" for n in parts] + need + [root / data.evidence_path(r["ссылка на доказательство"]) for r in parts["STATUSY"]
                                                      if data.evidence_path(r["ссылка на доказательство"]) != data.DASH]
    act, extra = active()
    return (None if probs else render.document(lines, och, "{время}", act, extra)), probs, ins


def _stamp() -> str:
    return subprocess.run(["date", "+%d.%m.%Y %H:%M"], capture_output=True, text=True, check=True).stdout.strip()


def late(mtimes: dict, t_out: float) -> list:
    """Имена входов, изменённых строго позже `SVOD.md` (равное время — не позже): сводка устарела, нужен `--write`."""
    return sorted(n for n, t in mtimes.items() if t > t_out)


def newer(inputs: list, out: Path = OUT) -> list:
    return late({str(p.relative_to(ROOT)): p.stat().st_mtime for p in inputs if p.exists()}, out.stat().st_mtime)


def cmd_write() -> int:
    text, probs, _ = collect()
    if text is None:
        print("ОТКАЗ: " + "; ".join(probs))
        return 1
    OUT.write_text(text.replace("{время}", _stamp()), encoding="utf-8")
    print(f"записан {OUT.relative_to(ROOT)}")
    return 0


def cmd_check() -> int:
    text, probs, ins = collect()
    if text is None:
        print("ОТКАЗ: " + "; ".join(probs))
        return 1
    if not OUT.exists():
        print(f"ОТКАЗ: нет файла {OUT.relative_to(ROOT)}")
        return 1
    if render.normalize(OUT.read_text(encoding="utf-8")) != render.normalize(text):
        print("ОТКАЗ: SVOD.md расходится с пересборкой из источников (строка времени не сравнивается)")
        return 1
    late = newer(ins)
    if late:
        print("ОТКАЗ: входы новее SVOD.md (нужен --write): " + "; ".join(late))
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
