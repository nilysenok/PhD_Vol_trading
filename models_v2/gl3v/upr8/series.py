"""UPR8: запись рядов принятой ступени HAR-J на диск (Р9-N1; HAR-J h22 `UPR8.HJ22.N1`, КЛ0). Тот же движок `harj.series_of` и та же спецификация `lad.merged`, что дали числа решения; новой спецификации нет.
Файлы — как у `T1c10.J1b`: `UPR8.<клетка>.<шаг>_dev.parquet` (dev) и `UPR8.<клетка>.<шаг>_full.parquet` (full, оба окна читаются из него); рядом `.json` с id, sha кода и спецификацией.
`--write CELL STEP` (до записи: ступень зарегистрирована, принята решением, КЛ0, готовый файл не перезаписывается), `--check CELL STEP` (только чтение: числа ряда против решения до 1e-6).
Потоки: `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2` задаёт вызывающий."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict

import pandas as pd

from . import harj, lad, spec as S

TOL = 1e-6
STAGES = ("dev", "full")


def path(cell: str, k: str, stage: str):
    return S.OUT / f"{S.rid(cell, k)}_{stage}.parquet"


def _step(cell: str, k: str) -> dict:
    d = json.loads(lad.dec_path(cell).read_text())
    return next(s for s in d["steps"] if s["id"] == S.rid(cell, k))


def _guard(cell: str, k: str) -> dict:
    if S.CELLS[cell][0] != "harj":
        raise SystemExit(f"{cell}: ряды бустингов пишет `run --dev/--full` (по зёрнам)")
    lad.need_registered(cell, k)
    st = _step(cell, k)
    if not st["verdict"]["accepted"]:
        raise SystemExit(f"{S.rid(cell, k)} не принята решением (42): ряд не пишется")
    if st["kl"] != "KL0":
        raise SystemExit(f"{S.rid(cell, k)}: КЛ {st['kl']} — этот писатель только для КЛ0 (калибровка не применяется)")
    return st


def write(cell: str, k: str) -> list:
    st = _guard(cell, k)
    ps = [path(cell, k, s) for s in STAGES]
    if any(p.exists() for p in ps):
        raise SystemExit(f"ряд {S.rid(cell, k)} уже записан: {[p.name for p in ps if p.exists()]} (не перезаписывается)")
    cfg = lad.merged(cell, st["steps"])
    S.OUT.mkdir(parents=True, exist_ok=True)
    fr = {s: harj.series_of(cfg, s) for s in STAGES}  # оба расчёта до первой записи
    meta = {"id": S.rid(cell, k), "code_sha": S.code_sha(), "cfg": asdict(cfg), "kl": "KL0", "note": "HAR-J без калибровки (КЛ0): прогноз как есть; окно dev — до 2021, full — 2017–2025"}
    for s, p in zip(STAGES, ps):
        fr[s].to_parquet(p, index=False)
        p.with_suffix(".json").write_text(json.dumps({**meta, "stage": s, "n_rows": len(fr[s])}, indent=1, sort_keys=True, ensure_ascii=False))
    return [str(p) for p in ps]


def check(cell: str, k: str) -> list:
    from models_v2.gl3v.common import fix_h_s2 as S2  # noqa: PLC0415
    from models_v2.gl3v.stat import series as sser  # noqa: PLC0415

    bad = []
    ps = {s: path(cell, k, s) for s in STAGES}
    if not all(p.exists() for p in ps.values()):
        return [f"нет файла {p.name}" for p in ps.values() if not p.exists()]
    dec, h = json.loads(lad.dec_path(cell).read_text()), S.cell_h(cell)
    want = {"dev": _step(cell, k)["m17_dev"], "full": dec["full"]["m17_cand"]}
    for s, p in ps.items():
        m = S2._checks([sser.read_frame(p)], h, "KL0")[s]["M17"]
        if abs(m - want[s]) > TOL:
            bad.append(f"{p.name}: М17 {s} {m:.6f} против решения {want[s]:.6f}")
    return bad


def main(argv: list) -> int:
    if len(argv) == 3 and argv[0] in ("--write", "--check") and argv[1] in S.CELLS and argv[2] in S.CAND[argv[1]]:
        if argv[0] == "--write":
            print("\n".join(write(argv[1], argv[2])))
            return 0
        bad = check(argv[1], argv[2])
        print("\n".join(bad) if bad else f"{S.rid(argv[1], argv[2])}: ряды dev и full на диске, М17 по решению до {TOL}: ok")
        return 1 if bad else 0
    print("использование: --write|--check CELL STEP", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
