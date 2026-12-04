"""`--dev-equal`: весь конвейер кандидата на окне dev (данные ≤ 31.12.2021, свод и бары < 2022-01-01) и побитная сверка: база — с проверенными рядами `lgbm_h22a` / `lgbm_h22c`,
база + K1 — с dev-рядом листа H22K (его пишет `--dev`). При max |Δ ln F| = 0 пишет отметку с sha замыкания кода — без неё `--gate` отказывает. После отметки код не правится.
"""
from __future__ import annotations

import json
import os
import time

import pandas as pd

from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22k import closure, pipeline
from models_v2.gl3v.lgbm_h22k import window as W

M17_TOL = 6e-7  # отчёт H22C печатает М17 dev с шестью знаками


def write_marker(paths: W.Paths, sha: str, mx: float, rows: int, m17_dev: float, sec: float) -> None:
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    m = {"status": "OK", "candidate": paths.cand.name, "code_sha256": sha, "max_abs_dlnF": mx, "rows": rows, "m17_dev": m17_dev,
         "series": [lb for lb, _, _ in paths.cand.refs] + [paths.cand.name], "seconds": round(sec, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    tmp = paths.marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, paths.marker)


def main(root, paths: W.Paths) -> int:
    t0, sha, cand = time.time(), closure.code_sha(), paths.cand
    if not paths.dev_series.exists():
        print(f"отказ: нет dev-ряда листа {paths.dev_series.name} (сначала --dev); отметка не записана")
        return 1
    o = pipeline.build(root, W.DEV, cand)
    D = o["e"].D
    rows, worst = run.compare_refs(paths, D, o["S"], same_keys=True)
    for label, n, mx, eq in rows:
        print(f"{cand.name} {label}: строк {n}, max |Δ ln F| = {mx!r}, побитно: {'да' if eq else 'НЕТ'}")
    mk, eqk = run.dev_diff(D, o["f"], pd.read_parquet(paths.dev_series), same_keys=True)
    print(f"{cand.name} K1 против dev-ряда листа: строк {len(D)}, max |Δ ln F| = {mk!r}, побитно: {'да' if eqk else 'НЕТ'}")
    worst = max(worst, mk)
    q, qb = run.m17_of(D, o["f"], run.YEARS_DEV), run.m17_of(D, o["S"][cand.base.final], run.YEARS_DEV)
    print(f"dev-equal {cand.name}: max |Δ ln F| = {worst!r}; М17 dev базы {qb:.6f} (отчёт H22C {cand.m17_base_dev:.6f}), с K1 {q:.6f}; sha кода {sha}")
    if worst != 0.0 or not eqk or not all(eq for *_, eq in rows):
        print("отказ: dev-часть не равна проверенным рядам; отметка не записана")
        return 1
    if abs(qb - cand.m17_base_dev) > M17_TOL:
        print("отказ: М17 dev базы не совпал с отчётом H22C; отметка не записана")
        return 1
    write_marker(paths, sha, worst, len(D), q, time.time() - t0)
    print(f"отметка записана: {paths.marker}")
    return 0
