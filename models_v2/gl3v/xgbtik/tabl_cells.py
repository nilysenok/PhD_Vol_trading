"""Чтение меты ячеек версии: только json (параметры, число деревьев, коэффициенты опоры); прогнозы (parquet) и метрики не читаются."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import store
from .consts import ANCHORS, CELLS, HORIZONS


def load(stage: str, root: Path = CELLS, tickers=None, anchors=ANCHORS, horizons=HORIZONS) -> dict:
    """{(h, якорь): {бумага: мета}} по всем бумагам; нет хотя бы одной ячейки — FileNotFoundError (неполная версия в проект не попадает)."""
    names = tuple(tickers or data.TICKERS)
    out, missing = {}, []
    for h in horizons:
        for y in anchors:
            row = {}
            for t in names:
                js = store.paths(stage, t, h, y, root)[1]
                if js.exists():
                    row[t] = json.loads(js.read_text())
                else:
                    missing.append(js.name)
            out[(h, y)] = row
    if missing:
        raise FileNotFoundError(f"{stage}: нет {len(missing)} ячеек (первая: {missing[0]})")
    for (h, y), row in out.items():
        for t, m in row.items():
            if (m.get("stage"), m.get("ticker"), m.get("h"), m.get("year")) != (stage, t, h, y):
                raise ValueError(f"{stage} {t} h{h} {y}: мета не той ячейки")
    return out


def keys_digest(cells: dict) -> str:
    """sha256 сводки ключей ячеек (бумага, h, якорь, ключ) — отпечаток входов проекта."""
    lines = sorted(f"{t}:{h}:{y}:{m.get('key')}" for (h, y), row in cells.items() for t, m in row.items())
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def all_meta(cells: dict):
    for row in cells.values():
        yield from row.values()


def is_common(cells: dict) -> bool:
    """Точка сетки общая для бумаг (признак `common` в мете всех ячеек)."""
    return all(m.get("common") is True for m in all_meta(cells))
