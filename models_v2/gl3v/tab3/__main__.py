"""`python3 -m models_v2.gl3v.tab3 --write | --check`: таблицы главы 3 из сохранённых рядов (Р4-TAB3). Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import sys

from . import chk, render, snap as S, spec
from .readers import Inputs


def _write() -> int:
    snap = S.build()
    out = render.build(snap, Inputs())
    S.write(snap)
    for name, text in out.items():
        (spec.TAB / name).write_text(text, encoding="utf-8")
    print(f"записано файлов: {len(out)} + снимок {spec.SNAPSHOT.name}")
    return 0


TOL_CHECK = 0.0  # допуск сверки: файлы `TAB_ITOG_*` совпадают с пересборкой текстом побитно (числа напечатаны с 4–6 знаками); М17 канала гибрида против манифеста — до 4-го знака (`calc.per_h`)


def _check() -> int:
    """R14: основание «ок» — пересборка таблиц 3.1–3.9 из рядов по живым манифестам FIX и живым входным таблицам (`S.build()` + `render.build`), а не по записанному снимку.
    Снимок `TAB3_SNAPSHOT.json` — журнал входов: он сверяется с пересобранным и с sha входов, но сам «ок» не даёт (согласованная подмена снимка и таблиц краснеет)."""
    bad = chk.scan_package()
    stored = S.read()
    bad += S.verify(stored)
    fresh = S.build()
    bad += [f"снимок {spec.SNAPSHOT.name} расходится с живыми манифестами и входами (журнал входов устарел; сначала --write): {d}" for d in S.diff(stored, S.normalized(fresh))]
    for name, text in render.build(fresh, Inputs()).items():
        p = spec.TAB / name
        if not p.exists() or p.read_text(encoding="utf-8") != text:
            bad.append(f"расходится с пересборкой: {name}")
    print("\n".join(bad) if bad else "OK: выходы совпали с пересборкой из рядов по живым манифестам (допуск 0)")
    return 1 if bad else 0


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print(f"отказ: ожидается ровно один флаг --write или --check, получено {argv}; ничего не записано")
        return 2
    return _write() if argv[0] == "--write" else _check()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
