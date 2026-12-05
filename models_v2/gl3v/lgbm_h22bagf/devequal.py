"""`--dev-equal`: dev-часть пути ворот равна проверенному dev-ряду версии (`data/regen/gl3v_lgbm/h22bag/BAG_ALL.h22.dev.parquet`, `BAGK1_ALL…`, записанному `lgbm_h22bag --table`).

Путь тот же, что у ворот, на окне dev: матрица обучения окна (`panelwin`, сверяется с матрицей листа В17-BAG побитно), среда слоёв `.K` (`series.world`), строки теста шагов, сборка 480 готовых рядов,
среднее по b и зёрнам, ансамбль, слои, для BAGK1 — слой K1. Читает только dev (предикат даты при чтении). При max |Δ ln F| ≤ 1e-12 и М17 dev = записанному (допуск 6e-7) пишет отметку с sha замыкания кода;
без неё `--gate` отказывает. После отметки код не правится.
"""
from __future__ import annotations

import json
import os
import time

import pandas as pd

from models_v2.gl3v.lgbm_h22bag import store
from models_v2.gl3v.lgbm_h22bagf import closure, members, panelwin, series, vorota, window as W
from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22n import panel as PN


def write_marker(paths: W.Paths, sha: str, mx: float, rows: int, m17: float, sec: float) -> None:
    paths.gate_dir.mkdir(parents=True, exist_ok=True)
    m = {"status": "OK", "candidate": paths.cand.name, "code_sha256": sha, "max_abs_dlnF": mx, "rows": rows, "m17_dev": m17, "m17_dev_expected": paths.cand.m17_dev,
         "dev_ref": paths.dev_ref.name, "dev_ref_sha256": vorota.file_sha(paths.dev_ref), "seconds": round(sec, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    tmp = paths.marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, paths.marker)


def main(root, paths: W.Paths, matrix_fn=None) -> int:
    t0, sha, cand = time.time(), closure.code_sha(), paths.cand
    if not paths.dev_ref.exists():
        print(f"отказ: нет проверенного dev-ряда {paths.dev_ref.name}; отметка не записана")
        return 1
    matrix = (matrix_fn or panelwin.build_matrix)(root, "dev")
    if matrix_fn is None and not panelwin.same_as_dev_matrix(root, matrix):
        print("отказ: матрица обучения окна dev ≠ матрице листа В17-BAG побитно; отметка не записана")
        return 1
    o = series.world(root, "dev", cand, paths.cal_file)
    D = o["e"].D
    keys = members.KeysF(matrix[0], D, W.YEARS_DEV, exact=True)
    dsha, code = PN.data_sha(root), store.code_sha()
    mem = members.member_dict(keys, members.build_cache(keys, "dev", paths, dsha, code))
    f, fs = series.final(o, mem, cand.k1)
    mx, eq = run.dev_diff(D, f, pd.read_parquet(paths.dev_ref), same_keys=True)
    q = run.m17_of(D, f, run.YEARS_DEV)
    print(f"dev-equal {cand.name}: строк {len(D)}, max |Δ ln F| = {mx!r}, побитно: {'да' if eq else 'НЕТ'}; М17 dev {q:.6f} (записано {cand.m17_dev:.6f}); "
          f"по зёрнам " + ", ".join(f"{s}: {run.m17_of(D, v, run.YEARS_DEV):.6f}" for s, v in fs.items()) + f"; sha кода {sha}")
    if not (mx <= W.DEV_TOL and abs(q - cand.m17_dev) <= W.M17_TOL):
        print("отказ: dev-часть не равна проверенному dev-ряду или М17 dev не совпал с записанным; отметка не записана")
        return 1
    write_marker(paths, sha, mx, len(D), q, time.time() - t0)
    print(f"отметка записана: {paths.marker}")
    return 0
