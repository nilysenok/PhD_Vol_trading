"""Предусловия ворот версии, замок и отметка отказа. Строку версии в `docs/plany/lgbm/VOROTA.csv` (формат — `lgbm_h22f.vorota`, заголовок `candidate,status,code_sha256,date,note`) вписывает дирижёр; здесь файл только читается.

Проверки идут до чтения данных и до любой записи. Замок «ворота начаты» (O_EXCL) пишется до первого чтения; ворота ВОЗОБНОВЛЯЕМЫ: замок с тем же sha кода, без результата и без отметки отказа
означает прерванный запуск (обучения продолжаются с готовых моделей); повтор после результата или после отказа — только `--check` / решение дирижёра.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time

from models_v2.gl3v.lgbm_h22bagf import members, window as W
from models_v2.gl3v.lgbm_h22f import vorota as V
from models_v2.gl3v.lgbm_h22m import frame

ALLOWED = V.ALLOWED


def marker_problem(paths: W.Paths, sha: str) -> str | None:
    """None, если отметка dev-equal есть, с тем же sha кода, max |Δ ln F| ≤ 1e-12, и проверенный dev-ряд версии с тех пор не менялся; иначе причина."""
    if not paths.marker.exists():
        return "нет отметки dev-equal (запустить --dev-equal на этом коде)"
    try:
        m = json.loads(paths.marker.read_text(encoding="utf-8"))
    except ValueError:
        return "отметка dev-equal нечитаема"
    if m.get("code_sha256") != sha:
        return "отметка dev-equal записана для другого sha кода"
    if m.get("status") != "OK" or not (m.get("max_abs_dlnF") is not None and m["max_abs_dlnF"] <= W.DEV_TOL):
        return "отметка dev-equal без max |Δ ln F| ≤ 1e-12"
    if paths.dev_ref.exists() and m.get("dev_ref_sha256") != file_sha(paths.dev_ref):
        return "проверенный dev-ряд версии изменён после dev-equal (sha256 ≠ записанному в отметке)"
    return None


def file_sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock_resumable(paths: W.Paths, sha: str) -> bool:
    """Замок существует, записан для того же sha кода (прерванный запуск того же кода)."""
    try:
        return f"sha кода {sha}" in paths.lock.read_text(encoding="utf-8")
    except OSError:
        return False


def preconditions(paths: W.Paths, sha: str) -> list:
    """Причины отказа (пусто — ворота можно открывать или возобновить). Данные не читает, ничего не пишет."""
    name, bad, row = paths.cand.name, [], V.last_row(paths.vorota_csv, paths.cand.name)
    if row is None:
        bad.append(f"нет строки {name} в {paths.vorota_csv.name}")
    else:
        if (row.get("status") or "").strip() != ALLOWED:
            bad.append(f"статус строки {name} не «{ALLOWED}»")
        if (row.get("code_sha256") or "").strip().lower() != sha:
            bad.append("sha256 замыкания кода в строке ворот не совпадает с текущим")
    bad += [f"ворота уже открывались: есть {p.name} (повтор — только --check)" for p in (paths.result_md, paths.result_csv, paths.series) if p.exists()]
    if paths.failed.exists():
        bad.append(f"ворота завершились отказом ({paths.failed.name}); без решения дирижёра не повторяются")
    if paths.lock.exists() and not lock_resumable(paths, sha):
        bad.append(f"замок {paths.lock.name} записан для другого sha кода")
    if (why := marker_problem(paths, sha)) is not None:
        bad.append(why)
    if not paths.dev_ref.exists():
        bad.append(f"нет проверенного dev-ряда версии {paths.dev_ref.name}")
    if not paths.cal_file.exists():
        bad.append(f"нет файла календаря {paths.cal_file.name}")
    else:
        try:
            frame.check_cal_sha(paths.cal_file)
        except SystemExit as e:
            bad.append(str(e))
    if paths.cand.k1:
        other = dataclasses.replace(paths, cand=W.CANDS["H22-60.BAG"])
        if other.failed.exists():
            bad.append(f"ворота H22-60.BAG завершились отказом ({other.failed.name}): члены full не принимаются")
        if (why := members.members_problem(paths, sha)) is not None:
            bad.append(why)
    return bad


def start_lock(paths: W.Paths, sha: str) -> bool:
    """Ставит замок до чтения данных; True — новый, False — возобновление прерванного запуска того же кода (замок уже был)."""
    paths.gate_dir.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(paths.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        if lock_resumable(paths, sha):
            return False
        raise SystemExit(f"отказ: замок {paths.lock.name} записан для другого sha кода")
    with os.fdopen(fd, "w") as fh:
        fh.write(f"ворота {paths.cand.name} начаты {time.strftime('%Y-%m-%d %H:%M:%S')}; sha кода {sha}\n")
    return True


def mark_failed(paths: W.Paths, why: str) -> None:
    """Отметка отказа после замка: ворота не повторяются без решения дирижёра (замок остаётся)."""
    paths.gate_dir.mkdir(parents=True, exist_ok=True)
    paths.failed.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')}: {why}\n", encoding="utf-8")
