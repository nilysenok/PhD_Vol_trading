"""Файлы ячеек и ключ кэша. Ячейка = parquet со строками прогноза + json с мета; json пишется последним (признак готовности).

Ключ = sha256(sha матрицы, sha сетки, sha кода ячейки, параметры ступени, ячейка). Подмена любого входа при том же ключе
невозможна: готовой считается только ячейка, чей json содержит текущий ключ.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from .consts import CELLS

CODE_FILES = ("cell.py", "windows.py", "consts.py", "grid.py")


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_sha(pkg: Path | None = None) -> str:
    """sha256 кода, определяющего результат ячейки (расчёт, окна, константы, сетка)."""
    pkg = pkg or Path(__file__).resolve().parent
    h = hashlib.sha256()
    for name in CODE_FILES:
        h.update(name.encode() + (pkg / name).read_bytes())
    return h.hexdigest()


def cell_key(matrix_sha: str, setka_sha: str, code: str, spec: dict, ticker: str, h: int, year: int) -> str:
    body = {"matrix": matrix_sha, "setka": setka_sha, "code": code, "spec": spec, "ticker": ticker, "h": h, "year": year}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def paths(stage: str, ticker: str, h: int, year: int, root: Path = CELLS) -> tuple:
    base = root / stage / f"{ticker}_h{h}_{year}"
    return base.with_suffix(".parquet"), base.with_suffix(".json")


def is_done(stage: str, ticker: str, h: int, year: int, key: str, root: Path = CELLS) -> bool:
    """Готова ли ячейка с ЭТИМ ключом (иной ключ — промах: пересчёт)."""
    pq, js = paths(stage, ticker, h, year, root)
    if not (pq.exists() and js.exists()):
        return False
    return json.loads(js.read_text()).get("key") == key


def save(rows: pd.DataFrame, meta: dict, key: str, root: Path = CELLS) -> None:
    pq, js = paths(meta["stage"], meta["ticker"], meta["h"], meta["year"], root)
    pq.parent.mkdir(parents=True, exist_ok=True)
    js.unlink(missing_ok=True)  # пока пишется parquet, ячейка не считается готовой
    rows.to_parquet(pq, index=False)
    tmp = js.with_suffix(".tmp")
    tmp.write_text(json.dumps({**meta, "key": key}, ensure_ascii=False))
    tmp.replace(js)
