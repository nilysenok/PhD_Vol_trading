"""python3 -m models_v2.gl3v.lgbm_nht order | check | h5 | h1h22 | reads  [--data-root …]. Один процесс обучения, потоков 2."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_nht import h5run as R, spec, tables
from models_v2.gl3v.lgbm_t19 import cut


def _log_write(log: list, name: str) -> None:
    R.DATA.mkdir(parents=True, exist_ok=True)
    (R.DATA / name).write_text(json.dumps({"reads": log}, default=str) + "\n", encoding="utf-8")


def cmd_order() -> int:
    card = (R.DOC / "KARTOCHKI.md").stat().st_mtime
    files = [p for p in R.DATA.glob("*.parquet")] + [p for p in R.DATA.glob("*.csv")]
    first = min((p.stat().st_mtime for p in files), default=None)
    ok = len(spec.grid()) <= 27 and (first is None or card < first)
    print(f"сетка {len(spec.grid())} точек; карточка раньше первого ряда: {ok}")
    return 0 if ok else 1


def cmd_check(ext: Path) -> int:
    log: list = []
    res = R.known_answer(R.prepare(ext, log))
    print({s: v for s, v in res.items()})
    _log_write(log, "READS_check.json")
    return 0 if all(d == 0.0 and n == cut.N_TEST for d, n in res.values()) else 1


def cmd_h5(ext: Path) -> int:
    log: list = []
    prep = R.prepare(ext, log)
    grid = R.val_stage(prep, spec.grid())  # только валидация 2018
    chosen = spec.select(dict(zip(grid["point"], grid["val_G"])))
    grid["chosen"] = grid["point"] == chosen.name
    R.DOC.mkdir(parents=True, exist_ok=True)
    grid.to_csv(R.DOC / "T19_NH_H5_GRID.csv", index=False)  # записана до открытия теста
    print(grid.to_string(), "\nвыбрана:", chosen)
    (R.DATA / "OPENINGS.jsonl").unlink(missing_ok=True)
    todo = [(chosen, "выбор по валидации 2018")]
    if chosen.key != spec.BASE_KEY:
        todo.append((spec.base_point(), "действующие параметры, исправленное окно"))
    rows, series = [], {}
    for p, what in todo:
        (g, f1, f0), frames, cs = R.open_test(prep, p, what, R.DATA / "OPENINGS.jsonl")
        v = grid[grid["point"] == p.name].iloc[0]
        rows.append({"row": what, "point": p.name, "leaves": p.leaves, "lr": p.lr, "trees": p.trees, "val_G": v["val_G"], "test_G": g, "test_F_kl1": f1, "test_raw": f0, "c_kl1": json.dumps(cs), "goal": spec.GOAL_H5})
        series[p.name] = frames
    if chosen.key == spec.BASE_KEY:
        rows.append({**rows[0], "row": "действующие параметры, исправленное окно (та же точка)"})
    tables.write_h5(rows, series, grid)
    _log_write(log, "READS_h5.json")
    print(pd.DataFrame(rows).to_string())
    return 0


def cmd_h1h22(ext: Path) -> int:
    from models_v2.gl3v.lgbm_nht import h1h22
    return h1h22.main(ext)


def cmd_reads() -> int:
    bad, n = [], 0
    for p in R.DATA.glob("READS_*.json"):
        log = json.loads(p.read_text())["reads"]
        n += len(log)
        bad += cut.reads_problems([tuple(r) if isinstance(r, list) else r for r in log])
    print(f"чтений {n}; нарушений {len(bad)}", bad)
    return 0 if not bad and n else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="lgbm_nht")
    ap.add_argument("cmd", choices=("order", "check", "h5", "h1h22", "reads"))
    ap.add_argument("--data-root", default=str(cut.EXT))
    a = ap.parse_args(argv)
    ext = Path(a.data_root)
    return {"order": cmd_order, "reads": cmd_reads}.get(a.cmd, lambda: {"check": cmd_check, "h5": cmd_h5, "h1h22": cmd_h1h22}[a.cmd](ext))()


if __name__ == "__main__":
    raise SystemExit(main())
