"""`--gate`: единственная команда, читающая 2022–2025. Открывает дирижёр после строки в VOROTA.csv; повтор — только `--check`. Лист В10-KALK её не запускал.

Порядок: предусловия (до чтения данных и до записи: строка ворот со статусом и sha, нет результата / замка, отметка dev-equal с тем же sha, есть dev-ряд версии, sha файла календаря) →
sha256 файлов MON по байтам → замок «ворота начаты» → чтение (предикат даты < 2026-03-02 в панели, ряде, календаре, своде и барах) → сверка базы F3 (М17 full 0,928004) →
dev-часть полного прогона побитно равна dev-ряду версии → запись ряда full, VOROTA_REZULTAT.csv и .md. Сбой после замка замок оставляет: ворота не повторяются без решения дирижёра.
"""
from __future__ import annotations

import time

import pandas as pd

from models_v2.gl3v.lgbm_h22g import frame as Fr, gate as G, run, vorota as V
from models_v2.gl3v.lgbm_h22m import closure, frame, pipeline, results
from models_v2.gl3v.lgbm_h22m import window as W


def preconditions(paths: W.Paths, sha: str) -> list:
    """Причины отказа до чтения данных (пусто — ворота можно открывать): предусловия ворот H22G + dev-ряд версии + sha календаря."""
    bad = V.preconditions(paths, sha)
    if not paths.dev_series.exists():
        bad.append(f"нет dev-ряда версии {paths.dev_series.name} (сначала --dev)")
    if not paths.cal_file.exists():
        bad.append(f"нет файла календаря {paths.cal_file.name}")
    else:
        try:
            frame.check_cal_sha(paths.cal_file)
        except SystemExit as e:
            bad.append(str(e))
    return bad


def main(root, paths: W.Paths) -> int:
    sha, cand = closure.code_sha(), paths.cand
    if (bad := preconditions(paths, sha)):
        print("отказ --gate (данные не читались, ничего не записано):", *bad, sep="\n  - ")
        return 3
    if cand.needs_mon:
        Fr.check_mon_sha(root, W.FULL)  # по байтам; несовпадение — отказ без замка и без чтения строк
    t0, cal_sha = time.time(), frame.check_cal_sha(paths.cal_file)
    G.start_lock(paths, sha)
    o = pipeline.build(root, W.FULL, cand, "pit", cal_file=paths.cal_file)
    D = o["e"].D
    base = G.check_base(D)
    if not run.dev_diff(D, o["f"], pd.read_parquet(paths.dev_series), same_keys=False)[1]:
        raise SystemExit("отказ: dev-часть полного прогона не равна dev-ряду версии побитно — результат не записан; замок оставлен")
    res = results.collect(cand, D, o["f"], run.final_rows(paths, D), sha, results.write_series(paths, D, o["f"], o["tcal"], o["tp"], o["g2"]), time.time() - t0, repr(base),
                          o["tcal"], o["tp"], o["g2"], cal_sha)
    results.write(paths, res)
    print(results.line(res))
    return 0
