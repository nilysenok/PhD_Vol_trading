"""Предусловия ворот: строка в `docs/plany/lgbm/VOROTA.csv`, отсутствие результата и замка, отметка dev-equal с тем же sha кода.

Формат VOROTA.csv (запятая, заголовок обязателен; последняя строка кандидата побеждает, файл только дополняется):
  candidate,status,code_sha256,date,note
  H22-2.S3,разрешено,<64 hex sha из `--sha`>,2026-12-04,ворота № 1
Проверки выполняются до чтения данных и до любой записи.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from models_v2.gl3v.lgbm_h22f import window as W

ALLOWED = "разрешено"
COLUMNS = ("candidate", "status", "code_sha256", "date", "note")


def last_row(path: Path, candidate: str = W.CANDIDATE) -> dict | None:
    """Последняя строка кандидата или None (нет файла / нет строки / не тот заголовок)."""
    if not Path(path).exists():
        return None
    with open(path, encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames is None or any(c not in rd.fieldnames for c in COLUMNS[:3]):
            return None
        rows = [r for r in rd if (r.get("candidate") or "").strip() == candidate]
    return rows[-1] if rows else None


def marker_ok(paths: W.Paths, sha: str) -> str | None:
    """None, если отметка dev-equal есть, с тем же sha кода и нулевым max |Δ ln F|; иначе причина."""
    if not paths.marker.exists():
        return "нет отметки dev-equal (запустить --dev-equal на этом коде)"
    try:
        m = json.loads(paths.marker.read_text(encoding="utf-8"))
    except ValueError:
        return "отметка dev-equal нечитаема"
    if m.get("code_sha256") != sha:
        return "отметка dev-equal записана для другого sha кода"
    if m.get("max_abs_dlnF") != 0.0 or m.get("status") != "OK":
        return "отметка dev-equal без нулевого max |Δ ln F|"
    return None


def preconditions(paths: W.Paths, sha: str) -> list:
    """Список причин отказа (пусто — ворота можно открывать). Ничего не читает из данных и не пишет."""
    bad, row = [], last_row(paths.vorota_csv)
    if row is None:
        bad.append(f"нет строки {W.CANDIDATE} в {paths.vorota_csv.name}")
    else:
        if (row.get("status") or "").strip() != ALLOWED:
            bad.append(f"статус строки {W.CANDIDATE} не «{ALLOWED}»")
        if (row.get("code_sha256") or "").strip().lower() != sha:
            bad.append("sha256 замыкания кода в строке ворот не совпадает с текущим")
    for p in (paths.result_md, paths.result_csv, paths.series):
        if p.exists():
            bad.append(f"ворота уже открывались: есть {p.name} (повтор — только --check)")
    if paths.lock.exists():
        bad.append(f"ворота уже начаты: есть замок {paths.lock.name}")
    if (why := marker_ok(paths, sha)) is not None:
        bad.append(why)
    return bad
