"""`--gate`: единственная команда, читающая 2022–2025. Открывает дирижёр после строки в VOROTA.csv; повтор — только `--check`.

Порядок: предусловия (до чтения и до записи) → замок «ворота начаты» → чтение (предикат даты < 2026-03-02) → сверка базы F3 (М17 full 0,928004)
→ расчёт S3 → побитная сверка dev-части с проверенным рядом → запись ряда full, VOROTA_REZULTAT.csv и .md. Ничего другого не пишется.
Сбой после замка (база не сошлась, dev-часть расходится) замок оставляет: ворота не повторяются без решения дирижёра.
"""
from __future__ import annotations

import hashlib
import os
import time

import pandas as pd

from models_v2.gl3v.lgbm_h22f import closure, frame, results, run, vorota
from models_v2.gl3v.lgbm_h22f import window as W


def start_lock(paths: W.Paths, sha: str) -> None:
    """Замок «ворота начаты»; существующий замок — отказ (O_EXCL). Пишется ДО чтения данных."""
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(paths.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w") as fh:
        fh.write(f"ворота {W.CANDIDATE} начаты {time.strftime('%Y-%m-%d %H:%M:%S')}; sha кода {sha}\n")


def check_base(D: pd.DataFrame) -> float:
    """Базовый ряд F3 full, прочитанный теми же функциями, обязан дать известный М17 full (допуск 5e-7)."""
    base = run.m17_of(D, D["f3"].to_numpy())
    if abs(base - W.BASE_M17_FULL) > W.BASE_TOL:
        raise SystemExit(f"отказ: база F3 full {base:.6f} ≠ известной {W.BASE_M17_FULL} — расчёт кандидата не выполнялся; замок оставлен")
    return base


def write_series(paths: W.Paths, D: pd.DataFrame, f) -> str:
    df = D[["date", "ticker", "rv"]].assign(f=f)
    tmp = paths.series.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, paths.series)
    return hashlib.sha256(paths.series.read_bytes()).hexdigest()


def main(root, paths: W.Paths) -> int:
    sha = closure.code_sha()
    if (bad := vorota.preconditions(paths, sha)):
        print("отказ --gate (данные не читались, ничего не записано):", *bad, sep="\n  - ")
        return 3
    t0 = time.time()
    start_lock(paths, sha)
    log: list = []
    D = frame.build(root, W.FULL, log)
    base = check_base(D)
    S3 = run.stages_of(D)["S3"]
    ref = pd.read_parquet(paths.ref_dir / W.REF_NAMES["S3"])
    mx, eq = run.dev_diff(D, S3, ref, same_keys=False)
    if not eq:
        raise SystemExit("отказ: dev-часть полного прогона не равна проверенному ряду побитно — результат не записан; замок оставлен")
    m = run.dev_rows(D, ref)
    res = results.collect(D, S3, m, sha, write_series(paths, D, S3), time.time() - t0, repr(base))
    results.write(paths, res)
    print(results.line(res))
    return 0
