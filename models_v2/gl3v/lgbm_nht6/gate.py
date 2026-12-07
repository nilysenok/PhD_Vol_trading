"""Ворота `--t19` (идентификатор `H5-T3.P.A.t19`): одноразовые, с замком; отказ до чтения данных без строки «разрешено» в `docs/plany/lgbm/VOROTA.csv` или при чужом sha.

Порядок: предусловия (данные не читаются, ничего не пишется) → замок O_EXCL → чтение → счёт → запись ряда и результата → журнал открытий `OPENINGS_T3.jsonl`.
Сбой после замка замок оставляет: повтор — только решением дирижёра. sha = файлы пакета `lgbm_nht6` + `lgbm_nh5.vorota.code_sha()` (замыкание ворот круга 3).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from models_v2.gl3v.lgbm_nh5 import vorota
from models_v2.gl3v.lgbm_nht6 import spec

LOCK_NAME = f"GATE_STARTED.{spec.GATE_ID}.lock"


@dataclass(frozen=True)
class Paths:
    vorota_csv: Path = spec.VOROTA
    out: Path = spec.OUT

    @property
    def lock(self) -> Path:
        return self.out / LOCK_NAME

    @property
    def result(self) -> Path:
        return self.out / "T19R_P.json"

    @property
    def series(self) -> Path:
        return self.out / "T19R_P.parquet"

    @property
    def openings(self) -> Path:
        return self.out / "OPENINGS_T3.jsonl"


def code_sha() -> str:
    h = hashlib.sha256(vorota.code_sha().encode())
    root = spec.REPO / "models_v2/gl3v"
    for p in sorted((root / "lgbm_nht6").glob("*.py")):
        h.update(str(p.relative_to(root)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def preconditions(P: Paths, sha: str) -> list:
    """Причины отказа (пусто — можно открывать). Данные не читает, ничего не пишет."""
    bad, row = [], vorota.last_row(P.vorota_csv, spec.GATE_ID)
    if row is None:
        bad.append(f"нет строки {spec.GATE_ID} в {Path(P.vorota_csv).name}")
    else:
        if (row.get("status") or "").strip() != vorota.ALLOWED:
            bad.append(f"статус строки {spec.GATE_ID} не «{vorota.ALLOWED}»")
        if (row.get("code_sha256") or "").strip().lower() != sha:
            bad.append("sha256 кода в строке ворот не совпадает с текущим")
    for p in (P.result, P.series):
        if p.exists():
            bad.append(f"ворота уже открывались: есть {p.name}")
    if P.lock.exists():
        bad.append(f"ворота уже начаты: есть замок {P.lock.name}")
    return bad


def start_lock(P: Paths, sha: str) -> None:
    P.out.mkdir(parents=True, exist_ok=True)
    fd = os.open(P.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w") as fh:
        fh.write(f"ворота {spec.GATE_ID} начаты {time.strftime('%Y-%m-%d %H:%M:%S')}; sha кода {sha}\n")


def write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)
