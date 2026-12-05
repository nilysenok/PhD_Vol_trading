"""`--gate`: единственная команда, читающая окно после 2021 (ряды `_add_`). Открывает дирижёр после строки в `docs/plany/lgbm/VOROTA.csv`; повтор — только `--check`. Лист В13-H5A её не запускал.

Порядок: предусловия (до чтения данных и до записи: строка ворот со статусом «разрешено» и sha кода = текущему, нет результата / ряда / замка, отметка dev-equal с тем же sha и max |Δ ln F| ≤ 1e-12,
есть dev-ряд версии) → замок «ворота начаты» → чтение (предикат даты < 2026-03-02 при чтении; вторая страховка после чтения) → база GF175 full = известному ответу (0,625726; ДО расчёта версии) →
срез по зёрнам → dev-часть полного прогона = dev-ряду версии (ln G до 1e-12) → запись ряда full, VOROTA_REZULTAT.csv и .md. Сбой после замка замок оставляет: ворота не повторяются без решения дирижёра.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h5a import closure, dev, frames, read, results, score, spec

ALLOWED = "разрешено"


def last_row(path: Path, candidate: str = spec.NAME) -> dict | None:
    """Последняя строка кандидата в VOROTA.csv (файл только дополняется) или None."""
    if not Path(path).exists():
        return None
    with open(path, encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames is None or any(c not in rd.fieldnames for c in ("candidate", "status", "code_sha256")):
            return None
        rows = [r for r in rd if (r.get("candidate") or "").strip() == candidate]
    return rows[-1] if rows else None


def marker_problem(paths: spec.Paths, sha: str) -> str | None:
    if not paths.marker.exists():
        return "нет отметки dev-equal (запустить --dev-equal на этом коде)"
    try:
        m = json.loads(paths.marker.read_text(encoding="utf-8"))
    except ValueError:
        return "отметка dev-equal нечитаема"
    if m.get("code_sha256") != sha:
        return "отметка dev-equal записана для другого sha кода"
    if m.get("status") != "OK" or not (m.get("max_abs_dlnF") is not None and m["max_abs_dlnF"] <= spec.DEV_TOL):
        return "отметка dev-equal без max |Δ ln F| ≤ 1e-12"
    if paths.dev_series.exists() and m.get("dev_series_sha256") != hashlib.sha256(paths.dev_series.read_bytes()).hexdigest():
        return "dev-ряд версии изменён после dev-equal (sha256 ≠ записанному в отметке)"
    return None


def preconditions(paths: spec.Paths, sha: str) -> list:
    """Причины отказа (пусто — ворота можно открывать). Данные не читает, ничего не пишет."""
    bad, row = [], last_row(paths.vorota_csv)
    if row is None:
        bad.append(f"нет строки {spec.NAME} в {paths.vorota_csv.name}")
    else:
        if (row.get("status") or "").strip() != ALLOWED:
            bad.append(f"статус строки {spec.NAME} не «{ALLOWED}»")
        if (row.get("code_sha256") or "").strip().lower() != sha:
            bad.append("sha256 замыкания кода в строке ворот не совпадает с текущим")
    for p in (paths.result_md, paths.result_csv, paths.full_series):
        if p.exists():
            bad.append(f"ворота уже открывались: есть {p.name} (повтор — только --check)")
    if paths.lock.exists():
        bad.append(f"ворота уже начаты: есть замок {paths.lock.name}")
    if (why := marker_problem(paths, sha)) is not None:
        bad.append(why)
    if not paths.dev_series.exists():
        bad.append(f"нет dev-ряда версии {paths.dev_series.name} (сначала --dev-equal)")
    inputs = [paths.panel()] + [paths.series(part, s) for part in ("dev", "add") for s in spec.SEEDS]  # только наличие: данные до замка не читаются
    bad += [f"нет входа {p}" for p in inputs if not p.exists()]
    return bad


def start_lock(paths: spec.Paths, sha: str) -> None:
    """Замок «ворота начаты»; существующий — отказ (O_EXCL). Пишется ДО чтения данных."""
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(paths.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w") as fh:
        fh.write(f"ворота {spec.NAME} начаты {time.strftime('%Y-%m-%d %H:%M:%S')}; sha кода {sha}\n")


def check_base(fr: list) -> float:
    """База GF175 full, посчитанная теми же функциями, обязана дать известный М17 full (допуск 5e-7) ДО расчёта версии."""
    base = score.m17_frames(fr, "F", spec.FIRST, spec.LAST, results.YEARS)
    if not abs(base - spec.BASE_M17_FULL) <= spec.BASE_TOL:
        raise SystemExit(f"отказ: база GF175 full {base:.6f} ≠ известной {spec.BASE_M17_FULL} — расчёт версии не выполнялся; замок оставлен")
    return base


def dev_part_diff(S: pd.DataFrame, D: pd.DataFrame) -> tuple:
    """(max |Δ ln G| по зёрнам, ключи равны) для строк полного прогона с датой ≤ последней даты dev-ряда против dev-ряда версии."""
    part = S[S["date"] <= D["date"].max()].reset_index(drop=True)
    if len(part) != len(D) or not ((part["date"].to_numpy() == D["date"].to_numpy()).all() and (part["ticker"].to_numpy() == D["ticker"].to_numpy()).all()):
        return float("nan"), False
    return max(dev.lnmax(part[f"G_s{s}"].to_numpy(), D[f"G_s{s}"].to_numpy()) for s in spec.SEEDS), True


def main(paths: spec.Paths, sha: str | None = None) -> int:
    sha = sha or closure.code_sha()
    if (bad := preconditions(paths, sha)):
        print("отказ --gate (данные не читались, ничего не записано):", *bad, sep="\n  - ")
        return 3
    t0 = time.time()
    start_lock(paths, sha)
    log: list = []
    W = frames.full_frames(paths, log)
    base = check_base(W.frames)
    G = dev.staged(W.frames)
    S = dev.series_of(G)
    mx, keys = dev_part_diff(S, pd.read_parquet(paths.dev_series))
    if not (keys and mx <= spec.DEV_TOL):
        raise SystemExit(f"отказ: dev-часть полного прогона не равна dev-ряду версии (ключи равны: {keys}, max |Δ ln G| = {mx!r}) — результат не записан; замок оставлен")
    if pd.to_datetime(S["date"]).max() >= read.forbidden_from():
        raise SystemExit("отказ: в ряду full есть дата ≥ 2026-03-02 — результат не записан; замок оставлен")
    dev.write_parquet(S, paths.full_series)
    res = results.collect(S, sha, hashlib.sha256(paths.full_series.read_bytes()).hexdigest(), time.time() - t0)
    paths.doc_dir.mkdir(parents=True, exist_ok=True)
    paths.result_csv.write_text(results.to_csv(res), encoding="utf-8")
    paths.result_md.write_text(results.render(res), encoding="utf-8")
    print(f"база GF175 full {base:.6f} (известный ответ {spec.BASE_M17_FULL}); dev-часть = dev-ряду версии, max |Δ ln G| = {mx!r}; чтений {len(log)}")
    print(results.line(res))
    return 0
