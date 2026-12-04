"""Запуск листа В9-T19.

  python3 -m models_v2.gl3v.lgbm_t19 train --h h1 --cand H1-5.VOL [--seeds 42 43 44]   # обучения (с возобновлением: готовое зерно не пересчитывается)
  python3 -m models_v2.gl3v.lgbm_t19 train --h h5 | h22
  python3 -m models_v2.gl3v.lgbm_t19 report [--data-root …]                              # T19.csv / T19.md, проверки известного ответа
Каждая команда укладывается в 10 минут; потоки ≤ 3; один процесс обучения.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from models_v2.gl3v.lgbm_t19 import cut, h1, h5, h22


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="lgbm_t19")
    ap.add_argument("cmd", choices=("train", "report"))
    ap.add_argument("--h", choices=("h1", "h5", "h22"))
    ap.add_argument("--cand", default="H1-5.VOL")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(cut.SEEDS))
    ap.add_argument("--data-root", default=str(cut.EXT))
    a = ap.parse_args(argv)
    ext, log, t0 = Path(a.data_root), [], time.time()
    if a.cmd == "report":
        from models_v2.gl3v.lgbm_t19 import report
        return report.main(ext)
    if a.h == "h1":
        c = h1.cand(a.cand)
        prep = None if all(h1.path_of(c, s).exists() for s in a.seeds) else h1.prepare(c, ext, log)
        res = {s: h1.train_seed(c, s, ext, prep=prep, log=log) for s in a.seeds}
    elif a.h == "h5":
        prep = None if all((h5.OUT / f"{h5.ID}.t19.s{s}.parquet").exists() for s in a.seeds) else h5.prepare(ext, log)
        res = {s: h5.train_seed(s, ext, prep=prep, log=log) for s in a.seeds}
    else:
        prep = None if all((h22.OUT / f"h22.t19.s{s}.parquet").exists() for s in a.seeds) else h22.prepare_models(ext, log)
        res = {s: h22.train_seed(s, ext, prep=prep, log=log) for s in a.seeds}
    h1.OUT.mkdir(parents=True, exist_ok=True)
    with (h1.OUT / "READS.jsonl").open("a") as f:
        f.write(json.dumps({"cmd": f"train {a.h} {a.cand if a.h == 'h1' else ''}", "seeds": res, "wall_s": round(time.time() - t0, 1), "reads": log}, default=str) + "\n")
    print(res, f"{time.time() - t0:.0f} с")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
