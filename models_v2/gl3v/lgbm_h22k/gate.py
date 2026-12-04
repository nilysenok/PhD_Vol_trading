"""`--gate`: единственная команда, читающая 2022–2025. Открывает дирижёр после строки в VOROTA.csv; повтор — только `--check`. Лист В7-H22K её не запускал.

Порядок: предусловия (до чтения и до записи) → sha256 файлов MON по байтам (значения не читаются) → замок «ворота начаты» → чтение (предикат даты < 2026-03-02 в панели, ряде, календаре,
своде, сверке и барах) → сверка базы F3 (М17 full 0,928004) → базовый ряд кандидата БЕЗ слоя K1, пересчитанный этим кодом, побитно равен сохранённому ряду H22G (max |Δ ln F| = 0) →
слой K1 → dev-часть побитно равна dev-ряду листа H22K → запись ряда full (с g²), VOROTA_REZULTAT.csv и .md. Сбой после замка замок оставляет: ворота не повторяются без решения дирижёра.
"""
from __future__ import annotations

import hashlib
import os
import time

import pandas as pd

from models_v2.gl3v.lgbm_h22g import frame, run, vorota
from models_v2.gl3v.lgbm_h22k import closure, pipeline, results
from models_v2.gl3v.lgbm_h22k import window as W


def start_lock(paths: W.Paths, sha: str) -> None:
    """Замок «ворота начаты»; существующий замок — отказ (O_EXCL). Пишется ДО чтения данных."""
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(paths.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w") as fh:
        fh.write(f"ворота {paths.cand.name} начаты {time.strftime('%Y-%m-%d %H:%M:%S')}; sha кода {sha}\n")


def check_base(D: pd.DataFrame) -> float:
    """Базовый ряд F3 full, прочитанный теми же функциями, обязан дать известный М17 full (допуск 5e-7)."""
    base = run.m17_of(D, D["f3"].to_numpy())
    if abs(base - W.BASE_M17_FULL) > W.BASE_TOL:
        raise SystemExit(f"отказ: база F3 full {base:.6f} ≠ известной {W.BASE_M17_FULL} — расчёт кандидата не выполнялся; замок оставлен")
    return base


def check_base_series(paths: W.Paths, D: pd.DataFrame, f_base) -> float:
    """Базовый ряд (до K1), пересчитанный этим кодом, побитно равен сохранённому ряду H22G; иначе отказ (замок оставлен)."""
    if not paths.base_full.exists():
        raise SystemExit(f"отказ: нет сохранённого ряда базы {paths.base_full.name}; замок оставлен")
    mx, eq = run.dev_diff(D, f_base, pd.read_parquet(paths.base_full), same_keys=True)
    if not eq:
        raise SystemExit(f"отказ: база {paths.cand.base.name} без K1 ≠ сохранённому ряду H22G (max |Δ ln F| = {mx!r}); замок оставлен")
    return mx


def write_series(paths: W.Paths, D: pd.DataFrame, f, g2) -> str:
    df = D[["date", "ticker", "rv"]].assign(f=f, g2=g2)
    tmp = paths.series.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, paths.series)
    return hashlib.sha256(paths.series.read_bytes()).hexdigest()


def main(root, paths: W.Paths) -> int:
    sha, cand = closure.code_sha(), paths.cand
    bad = vorota.preconditions(paths, sha)
    if not paths.base_full.exists():  # без сохранённого ряда базы сверка невозможна: отказ до замка, ворота не тратятся
        bad.append(f"нет сохранённого ряда базы {paths.base_full.name} (сверка базы без слоя K1)")
    if bad:
        print("отказ --gate (данные не читались, ничего не записано):", *bad, sep="\n  - ")
        return 3
    if cand.base.needs_mon:
        frame.check_mon_sha(root, W.FULL)  # по байтам; несовпадение — отказ без замка и без чтения строк
    t0 = time.time()
    start_lock(paths, sha)
    log: list = []
    o = pipeline.build(root, W.FULL, cand, log)
    D, k = o["e"].D, o["k"]
    base = check_base(D)
    dl = check_base_series(paths, D, o["S"][cand.base.final])
    if not paths.dev_series.exists() or not run.dev_diff(D, o["f"], pd.read_parquet(paths.dev_series), same_keys=False)[1]:
        raise SystemExit("отказ: dev-часть полного прогона не равна dev-ряду листа H22K побитно — результат не записан; замок оставлен")
    rows, _ = run.compare_refs(paths, D, o["S"], same_keys=False)
    if not all(eq for *_, eq in rows):
        raise SystemExit("отказ: dev-часть базы не равна проверенным рядам побитно — результат не записан; замок оставлен")
    res = results.collect(cand, D, o["f"], k["g2"], run.final_rows(paths, D), sha, write_series(paths, D, o["f"], k["g2"]), time.time() - t0, repr(base), repr(dl), k["counts"], k["target_counts"])
    results.write(paths, res)
    print(results.line(res))
    return 0
