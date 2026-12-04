"""`--nest` и `--dev-equal`: вложение и побитная сверка dev-части версии `.K`.

`--nest`: код версии с ПРЕЖНИМ календарём (`torgovye_dni_moex.csv`, год виден с 1 января) даёт прежние dev-ряды побитно: базу — проверенному ряду `lgbm_h22c` (`MON_ALL`),
финальный ряд — прежнему dev-ряду версии (`H22-11.ENS` = тот же `MON_ALL`; `H22-18.ENSK1` = dev-ряд листа H22K); М17 dev = записанному (0,434459; 0,417269). Ничего не пишет.
`--dev-equal`: вложение + код с ИСПРАВЛЕННЫМ календарём воспроизводит записанный dev-ряд версии (`--dev`) побитно. При max |Δ ln F| = 0 пишет отметку успеха с sha замыкания кода;
без неё `--gate` отказывает. После отметки код не правится.
"""
from __future__ import annotations

import json
import os
import time

import pandas as pd

from models_v2.gl3v.lgbm_h22f import frame as F
from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22m import closure, pipeline
from models_v2.gl3v.lgbm_h22m import window as W

M17_TOL = 6e-7  # прежние отчёты печатают М17 dev с шестью знаками


def write_marker(paths: W.Paths, sha: str, mx: float, rows: int, m17_dev: float, sec: float) -> None:
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    m = {"status": "OK", "candidate": paths.cand.name, "code_sha256": sha, "max_abs_dlnF": mx, "rows": rows, "m17_dev": m17_dev, "m17_old_dev": paths.cand.m17_old_dev,
         "series": [lb for lb, _, _ in paths.cand.refs] + [paths.cand.old, paths.cand.name], "seconds": round(sec, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    tmp = paths.marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, paths.marker)


def nest(root, paths: W.Paths, P=None, F3=None) -> tuple:
    """(max |Δ ln F|, все ли побитно, М17 dev прежний): прежний календарь + новый код против прежних dev-рядов; печатает строки сверки."""
    cand = paths.cand
    o = pipeline.build(root, W.DEV, cand, "old", P=P, F3=F3)
    D = o["e"].D
    rows, worst = run.compare_refs(paths, D, o["S"], same_keys=True)
    for label, n, mx, eq in rows:
        print(f"{cand.name} [прежний календарь] {label}: строк {n}, max |Δ ln F| = {mx!r}, побитно: {'да' if eq else 'НЕТ'}")
    mk, eqk = run.dev_diff(D, o["f"], pd.read_parquet(paths.old_dev_ref), same_keys=True)
    q = run.m17_of(D, o["f"], run.YEARS_DEV)
    print(f"{cand.name} [прежний календарь] финальный ряд против прежнего dev-ряда {cand.old}: строк {len(D)}, max |Δ ln F| = {mk!r}, побитно: {'да' if eqk else 'НЕТ'}; М17 dev {q:.6f} (прежний {cand.m17_old_dev:.6f})")
    ok = worst == 0.0 and mk == 0.0 and eqk and all(eq for *_, eq in rows) and abs(q - cand.m17_old_dev) <= M17_TOL
    return max(worst, mk), ok, q


def main_nest(root, paths: W.Paths) -> int:
    mx, ok, _ = nest(root, paths)
    print(f"nest {paths.cand.name}: max |Δ ln F| = {mx!r}; {'вложение выполнено' if ok else 'ВЛОЖЕНИЕ НЕ ВЫПОЛНЕНО'}")
    return 0 if ok else 1


def main(root, paths: W.Paths) -> int:
    t0, sha, cand = time.time(), closure.code_sha(), paths.cand
    if not paths.dev_series.exists():
        print(f"отказ: нет dev-ряда версии {paths.dev_series.name} (сначала --dev); отметка не записана")
        return 1
    P, F3 = F.read_panel(root, W.DEV), F.read_f3(root, W.DEV)
    mx_old, ok_old, q_old = nest(root, paths, P, F3)
    o = pipeline.build(root, W.DEV, cand, "pit", P=P, F3=F3, cal_file=paths.cal_file)
    mx_new, eq_new = run.dev_diff(o["e"].D, o["f"], pd.read_parquet(paths.dev_series), same_keys=True)
    q = run.m17_of(o["e"].D, o["f"], run.YEARS_DEV)
    print(f"{cand.name} [исправленный календарь] против записанного dev-ряда: строк {len(o['e'].D)}, max |Δ ln F| = {mx_new!r}, побитно: {'да' if eq_new else 'НЕТ'}")
    worst = max(mx_old, mx_new)
    print(f"dev-equal {cand.name}: max |Δ ln F| = {worst!r}; М17 dev исправленный {q:.6f}, прежний {q_old:.6f}; sha кода {sha}")
    if not ok_old or not eq_new or worst != 0.0:
        print("отказ: вложение или воспроизведение dev-ряда не выполнено; отметка не записана")
        return 1
    write_marker(paths, sha, worst, len(o["e"].D), q, time.time() - t0)
    print(f"отметка записана: {paths.marker}")
    return 0
