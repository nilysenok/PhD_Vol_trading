"""python3 -m models_v2.gl3v.lgbm_nhv order | --val18 --h N [--views N,P,O,PO] [--data-root P] | reads | table.

`--val18` считает валидацию 2018 прогона теста 2019 (виды N, P, O, PO; N — справка и известный ответ); теста 2019 не открывает, команд `--t19` пакетов круга 2 не вызывает.
Результат вида — `data/regen/gl3v_lgbm/nh/val18/VAL18_h{h}_{вид}.json` (М17, строк, по зёрнам, журнал чтений).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from models_v2.gl3v.lgbm_nhv import guard, spec, tables


def cmd_order() -> int:
    card = (spec.DOC / "KARTOCHKA.md").stat().st_mtime
    files = [p for p in spec.OUT.glob("*") if p.is_file()]
    first = min((p.stat().st_mtime for p in files), default=None)
    ok = first is None or card < first
    print(f"карточка раньше первого файла счёта: {ok}")
    return 0 if ok else 1


def cmd_val18(h: int, views: tuple, ext: Path) -> int:
    if h == 5:
        from models_v2.gl3v.lgbm_nhv import h5v as M
    elif h == 1:
        from models_v2.gl3v.lgbm_nhv import h1v as M
    else:
        from models_v2.gl3v.lgbm_nhv import h22v as M
    log: list = []
    t0 = time.time()
    W = M.load(ext, log) if h != 22 else M.load_inputs(ext, log)
    spec.OUT.mkdir(parents=True, exist_ok=True)
    for v in views:
        t1 = time.time()
        res = M.run_view(v, W) if h == 22 else M.run_view(W, v)
        s = res if h == 22 else M.summarize(res)
        s = {k: x for k, x in s.items() if k not in ("meta",)}
        s |= {"h": h, "view": v, "seconds": round(time.time() - t1, 1), "written": time.strftime("%d.%m.%Y %H:%M:%S")}
        spec.part_path(h, v).write_text(json.dumps(s, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f"h{h} {v}: М17 валидации 2018 {s['m17']:.6f}, строк {s['rows']}, по зёрнам {s['by_seed']}, {s['seconds']} с", flush=True)
    (spec.OUT / f"READS_h{h}.json").write_text(json.dumps({"reads": log, "seconds": round(time.time() - t0, 1)}, default=str) + "\n", encoding="utf-8")
    return 0


def cmd_reads() -> int:
    bad, n = [], 0
    for p in sorted(spec.OUT.glob("READS_h*.json")):
        log = json.loads(p.read_text())["reads"]
        n += len(log)
        bad += guard.reads_problems(log)
    print(f"чтений {n}; нарушений {len(bad)}", *bad, sep="\n  ")
    return 0 if not bad and n else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="lgbm_nhv")
    ap.add_argument("cmd", nargs="?", choices=("order", "reads", "table"))
    ap.add_argument("--val18", action="store_true")
    ap.add_argument("--h", type=int, choices=spec.HORIZONS)
    ap.add_argument("--views", default=",".join(spec.VIEWS))
    ap.add_argument("--data-root", default=str(spec.EXT))
    a = ap.parse_args(argv)
    if a.val18:
        views = tuple(a.views.split(","))
        if a.h is None or any(v not in spec.ALL_VIEWS for v in views):
            ap.error("--val18 требует --h и виды из N,P,O,PO")
        return cmd_val18(a.h, views, Path(a.data_root))
    return {"order": cmd_order, "reads": cmd_reads, "table": tables.main}.get(a.cmd or "", lambda: ap.error("команда?"))()


if __name__ == "__main__":
    raise SystemExit(main())
