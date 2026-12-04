"""`--dev-equal`: весь конвейер кандидата на окне dev (шаги ≤ 2021, данные ≤ 31.12.2021) и побитная сверка с проверенными рядами `lgbm_h22a` / `lgbm_h22c`.

Читает только dev-вход (предикат даты ≤ 31.12.2021). При max |Δ ln F| = 0 и М17 dev как в отчёте H22C пишет отметку успеха с sha замыкания кода — без неё `--gate` отказывает.
"""
from __future__ import annotations

import json
import os
import time

from models_v2.gl3v.lgbm_h22g import closure, frame, run
from models_v2.gl3v.lgbm_h22g import window as W

M17_TOL = 6e-7  # отчёт H22C печатает М17 dev с шестью знаками


def write_marker(paths: W.Paths, sha: str, mx: float, rows: int, m17_dev: float, sec: float) -> None:
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    m = {"status": "OK", "candidate": paths.cand.name, "code_sha256": sha, "max_abs_dlnF": mx, "rows": rows, "m17_dev": m17_dev,
         "series": [lb for lb, _, _ in paths.cand.refs], "seconds": round(sec, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    tmp = paths.marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, paths.marker)


def main(root, paths: W.Paths) -> int:
    t0, sha, cand = time.time(), closure.code_sha(), paths.cand
    e = frame.build(root, W.DEV, cand)
    S = run.series_of(cand, e)
    rows, worst = run.compare_refs(paths, e.D, S, same_keys=True)
    for label, n, mx, eq in rows:
        print(f"{cand.name} {label}: строк {n}, max |Δ ln F| = {mx!r}, побитно: {'да' if eq else 'НЕТ'}")
    q = run.m17_of(e.D, S[cand.final], run.YEARS_DEV)
    print(f"dev-equal {cand.name}: max |Δ ln F| = {worst!r}; М17 dev {q:.6f} (отчёт H22C {cand.m17_dev:.6f}); sha кода {sha}")
    if worst != 0.0 or not all(eq for *_, eq in rows):
        print("отказ: dev-часть не равна проверенным рядам; отметка не записана")
        return 1
    if abs(q - cand.m17_dev) > M17_TOL:
        print("отказ: М17 dev не совпал с отчётом H22C; отметка не записана")
        return 1
    write_marker(paths, sha, worst, len(e.D), q, time.time() - t0)
    print(f"отметка записана: {paths.marker}")
    return 0
