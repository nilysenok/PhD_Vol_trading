"""`--dev-equal`: весь конвейер на окне dev (шаги ≤ 2021, данные ≤ 31.12.2021) и побитная сверка S1, S2, S3 с проверенными рядами `lgbm_h22a`.

Читает только dev-вход (предикат даты ≤ 31.12.2021). При max |Δ ln F| = 0 пишет отметку успеха с sha замыкания кода — без неё `--gate` отказывает.
"""
from __future__ import annotations

import json
import os
import time

import pandas as pd

from models_v2.gl3v.lgbm_h22f import closure, frame, run
from models_v2.gl3v.lgbm_h22f import window as W


def write_marker(paths: W.Paths, sha: str, mx: float, rows: int, sec: float) -> None:
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    m = {"status": "OK", "code_sha256": sha, "max_abs_dlnF": mx, "rows": rows, "series": sorted(W.REF_NAMES), "seconds": round(sec, 1),
         "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    tmp = paths.marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, paths.marker)


def main(root, paths: W.Paths) -> int:
    t0, sha = time.time(), closure.code_sha()
    D = frame.build(root, W.DEV)
    out = run.stages_of(D)
    worst, exact = 0.0, True
    for k, name in W.REF_NAMES.items():
        ref = pd.read_parquet(paths.ref_dir / name)
        mx, eq = run.dev_diff(D, out[k], ref, same_keys=True)
        print(f"{k}: строк {len(ref)}, max |Δ ln F| = {mx!r}, побитно: {'да' if eq else 'НЕТ'}")
        worst, exact = max(worst, mx), exact and eq
    print(f"dev-equal: max |Δ ln F| = {worst!r}; sha кода {sha}")
    if worst != 0.0 or not exact:
        print("отказ: dev-часть не равна проверенным рядам; отметка не записана")
        return 1
    write_marker(paths, sha, worst, len(D), time.time() - t0)
    print(f"отметка записана: {paths.marker}")
    return 0
