"""CLI: `python3 -W ignore -m models_v2.gl3v.svod.build --write|--check|--check-known`."""

from __future__ import annotations

import functools
import subprocess
import sys
from pathlib import Path

from . import cur as one_cell
from . import data, ext, ext_ver, frz, hyb, m7t, povtor, render, sections, vrf

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "docs/otchety/gl3v/SVOD"
KAL3_OSN = ROOT / "docs/otchety/gl3v/KAL/KAL3_OSN.csv"  # выбор калибровки простых версий по (37); нет файла — только KAL_OSN
KAL_OSN = ROOT / "docs/otchety/gl3v/KAL/KAL_OSN.csv"  # основная спецификация по (30); живой — входит в «новее SVOD.md»
M17_ALL = ROOT / "docs/otchety/gl3v/M17/M17_ALL.csv"
TAB_CELLS = ROOT / "docs/otchety/gl3v/TAB/TAB_CELLS.csv"
U_TABLE = ROOT / "docs/otchety/gl3v/U/U_TABLE.csv"
ZAPUSKI = ROOT / "docs/otchety/gl3v/ZAPUSKI.csv"  # журнал запусков (Р3-ЖЗ); живой — в `--check` не сравнивается и не входит в «новее SVOD.md»
OUT = SRC / "SVOD.md"


OWNER = (("GARCH", "GJR-GARCH"), ("GJR", "GJR-GARCH"), ("LSTM", "LSTM"), ("GRU", "GRU"), ("HAR", "HAR-J"), ("XGB", "XGBoost"),
         ("LGB", "LightGBM"), ("LIGHT", "LightGBM"), ("HYB", "Гибрид"), ("T4", "Гибрид"))  # поле `model` журнала -> модель сводки (по вхождению)


EXACT = {"T1": "HAR-J", "T2": "XGBoost", "T3": "LightGBM"}  # поле `model` журнала целиком (пакеты T1…T3; «T4» уже в OWNER)


def owner(model: str) -> str | None:
    up = model.upper()
    return EXACT.get(up) or next((m for k, m in OWNER if k in up), None)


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


@functools.lru_cache(maxsize=4)
def _cells(root: Path = ROOT) -> tuple:
    """Ячейки главной таблицы `cov/cells.py` (одна сборка на процесс и корень): для столбца S и для таблицы «одна клетка — одно число». Отказ cov — SystemExit."""
    from ..cov import cells
    return tuple(cells.build(root))


def _smap(root: Path = ROOT) -> tuple[dict, list, list]:
    """Столбец S из главной таблицы `cov/cells.py` ((модель, h) -> текст); отказ cov — в замечания сводки."""
    from ..cov import src as csrc
    try:
        cs = _cells(root)
    except SystemExit as e:
        return {}, [f"S: {e}"], []
    f = lambda c: "— (резерв)" if c.model == "Гибрид" and c.rec_id.startswith("резерв") else DASH_S if c.s is None else f"{c.s:.1f}".replace(".", ",")
    return {(c.model, c.h): f(c) for c in cs}, [], [root / p for p in csrc.CLOSED + csrc.LIVE]


DASH_S = "—"


def collect(src: Path = SRC, m17_path: Path = M17_ALL, tab: Path = TAB_CELLS, utab: Path = U_TABLE,
            root: Path = ROOT, kal: Path = KAL_OSN, wave: str | None = None, kal3: Path = KAL3_OSN) -> tuple[str | None, list, list]:
    """Документ без времени (None, если источники не проходят правила), отказы и список файлов-входов (для проверки «новее SVOD.md»)."""
    probs: list = []
    parts = {}
    for name in ("TSELI", "STATUSY", "OCHERED"):
        parts[name], p = data.read_csv(src / f"{name}.csv", name)
        probs += p
    need = [m17_path, tab, utab, kal]
    probs += [f"нет файла {p.name}" for p in need if not p.exists()]
    if probs:
        return None, probs, []
    d = {"m17": data.read_m17(m17_path), "printed": data.read_print(tab), "utab": data.read_utable(utab)}
    d["kal"], p = ext.read_kal(kal)
    d["kal3"], d["ref3"], p3 = ext_ver.read_kal3(kal3, ext.Cal, ext._num)
    d["fix"], p2, fixfiles = ext.read_fix(root)
    d["sverify"], _ = ext.read_simple_verify(root)
    d["frz"], pf, ffiles = frz.read_manifests(root)
    d["verify"], vfiles = vrf.read_verify(root, d["frz"])
    d["hyb"], ph, hfiles = hyb.read(root)
    d["m7t"], tfiles = m7t.read(root)
    d["nn"], pn, nnfiles = povtor.read_nn(root)
    smap, ps, sfiles = _smap(root)
    probs += p + p2 + p3 + pf + ph + pn + ps
    lines, och, p =data.assemble(parts["TSELI"], parts["STATUSY"], parts["OCHERED"], d, lambda rel: (root / rel).is_file())
    probs += p
    cod, p, _ = sections.agenty(root / sections.AGENTY_REL, sections.AGENTY_REL, wave)  # Р7-SVOD10: задачи агентов — из журнала `OTD/AGENTY.csv`, не из зашитого файла заданий 27.11
    probs += p
    one = []  # таблица берёт те же ячейки, что столбец S; отказ cov уже назван замечанием «S: …»
    if not ps:
        try:
            one = one_cell.section(list(_cells(root)), och, root)
        except SystemExit as e:
            probs.append(f"одна клетка — одно число: {e}")
    secs = sections.closed(lines, sections.freeze_names(root)) + sections.processes(ZAPUSKI) + cod
    ins = [src / f"{n}.csv" for n in parts] + need + ([kal3] if kal3.is_file() else []) + fixfiles + ffiles + vfiles + hfiles + tfiles + nnfiles + sfiles + [root / ext.SIMPLE_VERIFY] + [root / data.evidence_path(r["ссылка на доказательство"]) for r in parts["STATUSY"]
                                                      if data.evidence_path(r["ссылка на доказательство"]) != data.DASH]
    act, extra = active()
    return (None if probs else render.document(lines, och, "{время}", act, extra, secs, smap, one)), probs, ins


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
    if not OUT.exists():
        print(f"ОТКАЗ: нет файла {OUT.relative_to(ROOT)}")
        return 1
    snap = sections.snapshot_of(OUT.read_text(encoding="utf-8"))
    if snap is None:
        print("ОТКАЗ: в SVOD.md нет строки «Снимок файла заданий» (нужен --write)")
        return 1
    text, probs, ins = collect(wave=snap[0])  # раздел «Чем заняты кодеры» — по волне снимка, не по последней в файле заданий
    if text is None:
        print("ОТКАЗ: " + "; ".join(probs))
        return 1
    if (cur := sections.snapshot_of(text)) and cur[1] != snap[1]:
        print(f"ОТКАЗ: блок волны «{snap[0]}» в `OTD/AGENTY.csv` изменён после сборки SVOD.md (нужен --write)")
        return 1
    if render.normalize(OUT.read_text(encoding="utf-8")) != render.normalize(text):
        print("ОТКАЗ: SVOD.md расходится с пересборкой из источников (строка времени не сравнивается)")
        return 1
    late = newer(ins)
    if late:
        print("ОТКАЗ: входы новее SVOD.md (нужен --write): " + "; ".join(late))
        return 1
    last = sections.agenty(ROOT / sections.AGENTY_REL)[2]
    if last != snap[0]:
        print(f"ПРЕДУПРЕЖДЕНИЕ: сводка собрана на волне «{snap[0]}», текущая «{last}»")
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
