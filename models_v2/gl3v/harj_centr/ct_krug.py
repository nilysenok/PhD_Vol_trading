"""HARJ-CENTR: порядок круга `--krug N --all`: карточка (git) → регистрация (`--reg`, отдельно и раньше) → контроль K11.Jl15 → dev (`DEV.csv` + sha256) → full и тест 2019 (числа через реестр) → выходы круга. Выполненные шаги пропускаются;
число, уже записанное в реестр, повторно не считается новым. Весь счёт идёт под аудитом открытий: запрещённый путь — отказ. Ряды хранятся только у клеток с D ≤ 3 % и у клетки по умолчанию (у остальных — sha в `STUPENI.csv`)."""
from __future__ import annotations

import json

from . import ct_ohrana as OH, ct_reestr as RE, ct_reg as R, ct_shagi as SH, ct_spec as S, ct_vyhody as VY

KEEP_D = 3.0  # ряды хранятся при D ≤ 3 %


def seen0(n: int) -> set:
    """Ряды теста, уже встречавшиеся: базовая K11.Jl15 и результаты кругов до n (повтор ряда — акт без новой информации)."""
    return SH.base_test_sha() | RE.seen_test([r for r in RE.read() if int(r["krug"]) < n])


def numbers(n: int, cells, record: bool = True, store: bool = True) -> tuple:
    """([строки STUPENI допущенных клеток], [id недопущенных]); числа full и теста — через реестр (`record`), ряды — по правилу хранения."""
    seen = seen0(n) | (RE.seen_test([r for r in RE.read() if int(r["krug"]) == n]) if record else set())  # возобновление: числа круга, уже записанные, повторно «новыми» не считаются
    rows, bad = [], []
    for c in cells:
        num = SH.cell_numbers(n, c, seen, record)
        if not num["adm"]:
            bad.append(f"{c.id} ({num['error']})")
            continue
        row = VY.stupen_row(c, num)
        rows.append(row)
        if store and (row["D_%"] <= KEEP_D + 1e-9 or c.key == S.BASE_KEY):
            SH.store_series(n, c, num)
    return rows, bad


def cmd_all(n: int, cells) -> list:
    R.need_registered(n, cells)
    d = S.docs(n)
    out = []
    for name, fn in (("контроль", lambda: SH.cmd_control(n)), ("dev", lambda: SH.cmd_dev(n, cells))):
        out += [f"== {name}"] + fn()
    SH.dev_gate(n)
    if (d / "REZULTAT.md").exists():
        return out + ["выходы круга уже записаны"]
    OH.start()
    with OH.patches():
        rows, bad = numbers(n, cells)
    OH.stop()
    rep = OH.report()
    (d / "OHRANA.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    if rep["n_forbidden"]:
        S.die(f"открыты запрещённые пути: {rep['forbidden']}")
    RE.write_schet()
    b = VY.build(n, cells, rows, bad, VY.schet_now())
    for name in VY.TEXTS:
        (d / name).write_text(b[name], encoding="utf-8")
    (d / "GATES.md").write_text(VY.gates_md(n, cells, VY.schet_now()), encoding="utf-8")
    return out + [b["REZULTAT.md"].splitlines()[0]]
