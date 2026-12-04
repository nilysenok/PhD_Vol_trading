"""Условия открытия ворот (проверяются ДО чтения любых данных): строка кандидата в `docs/plany/lgbm/VOROTA.csv`, результат ещё не записан, отметка dev-equal.

Формат `VOROTA.csv` (пишет дирижёр; только дополняется): `candidate,status,code_sha256,date,note`. Решает ПОСЛЕДНЯЯ строка кандидата:
статус «разрешено» и sha256 замыкания кода (`--sha`) равен текущему. Отзыв — новая строка с другим статусом.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from models_v2.gl3v.lgbm_h1f import spec

HEADER = "candidate,status,code_sha256,date,note"


class Refusal(Exception):
    """Ворота не открываются; ничего не прочитано и не записано."""


def last_row(name: str, path: Path) -> dict | None:
    if not Path(path).is_file():
        return None
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8", newline="")) if r.get("candidate") == name]
    return rows[-1] if rows else None


def check_row(name: str, sha: str, path: Path) -> None:
    r = last_row(name, path)
    if r is None:
        raise Refusal(f"нет строки кандидата {name} в {path}")
    if r.get("status") != spec.READY:
        raise Refusal(f"{name}: статус «{r.get('status')}», нужен «{spec.READY}»")
    if r.get("code_sha256") != sha:
        raise Refusal(f"{name}: sha кода в VOROTA.csv {r.get('code_sha256')} ≠ текущий {sha}")


def check_fresh(p: dict) -> None:
    """Ворота открываются один раз: ни результата, ни замка, ни ряда, ни записи об отказе после начала (повтор — только `--check`)."""
    have = [str(p[k]) for k in ("res_md", "res_csv", "lock", "series", "meta", "abort") if Path(p[k]).exists()]
    if have:
        raise Refusal(f"ворота уже открывались (есть {have}); повтор — только --check")


def check_mark(p: dict, name: str, sha: str) -> None:
    """`--dev-equal` на этом же коде записал отметку успеха."""
    m = Path(p["mark"])
    if not m.is_file():
        raise Refusal(f"нет отметки --dev-equal {m}")
    d = json.loads(m.read_text(encoding="utf-8"))
    if d.get("candidate") != name or d.get("code_sha256") != sha or d.get("ok") is not True:
        raise Refusal(f"отметка --dev-equal не для этого кода или не успешна: {d.get('code_sha256')} ≠ {sha}, ok={d.get('ok')}")


def check_all(name: str, sha: str, p: dict, vorota: Path) -> None:
    check_row(name, sha, vorota)
    check_fresh(p)
    check_mark(p, name, sha)
