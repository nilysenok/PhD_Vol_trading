"""Ступени листа Т-ступени-3 (карточка, запись 04.12.2026 16:08 «до счёта Т4а и Т8»): скользящее окно W = 2, 3, 4 года.

Т4а_W — 23 собственных признака, Т4б_W — 122, Т4_W — 234; на каждой ячейке своя настройка (K = 8, `SETKA.csv`), итоговая модель якоря Y
обучается на строках с датой прогноза не раньше 1 января года Y−W и t⁺ раньше года Y (`windows.split`). Т6_4х_W — общий выбор точки сетки
по кривым валидации ступени Т4х_W (тот же W), итоговые модели — с окном W. Файлы ключа кэша прежних ступеней (cell/windows/consts/grid/
store/run) и st2_* не меняются: новые ступени вызывают их с другими аргументами, имена вносятся в `consts.STAGES` только в процессе (`register`).
Ключ = sha матрицы, sha SETKA.csv, sha кода (прежние четыре файла + st3_stages/st3_cell/st2_cell), параметры ступени, сводка ключей источника.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import consts, store

WINDOWS = (2, 3, 4)
ST3: dict = {}  # ступень -> (набор входов, окно W, источник кривых валидации или None — своя настройка)
for sfx, kind in (("a", "OWN"), ("b", "X122"), ("", "ALL")):
    for w in WINDOWS:
        ST3[f"T4{sfx}_{w}"] = (kind, w, None)
        ST3[f"T6_4{sfx}_{w}"] = (kind, w, f"T4{sfx}_{w}")
CODE_FILES = ("st3_stages.py", "st3_cell.py", "st2_cell.py")


def register() -> None:
    """Вносит имена новых ступеней (и ступеней листа 2) в общие словари проекта в ТЕКУЩЕМ процессе; файлы не меняются."""
    from . import st2_stages
    st2_stages.register()
    for s, (kind, w, _) in ST3.items():
        consts.STAGES[s] = (kind, False, w)


def code_sha() -> str:
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256(store.code_sha(pkg).encode())
    for n in CODE_FILES:
        h.update(n.encode() + (pkg / n).read_bytes())
    return h.hexdigest()


def source_digest(stage: str, h: int, year: int, root: Path = consts.CELLS):
    """Сводка ключей 17 ячеек источника (h, Y); None, если хоть одна не готова (общий выбор не считается)."""
    from models_v2.gl3v.common import data
    parts = []
    for t in data.TICKERS:
        pq, js = store.paths(ST3[stage][2], t, h, year, root)
        if not (pq.exists() and js.exists()):
            return None
        parts.append(f"{t}:{json.loads(js.read_text()).get('key')}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def spec(stage: str, all_cols: list, h: int, year: int, root: Path = consts.CELLS) -> dict:
    kind, w, src = ST3[stage]
    return {"stage": stage, "kind": kind, "window": w, "cols": consts.stage_cols(stage, all_cols), "grid": "K8", "source": src,
            "source_digest": source_digest(stage, h, year, root) if src else None}


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = consts.CELLS) -> str:
    """Ключ ячейки; ctx: matrix (sha), grid (sha SETKA.csv), code (sha), cols (234). Нужен вызов `register()` до."""
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grid"], code, spec(stage, ctx["cols"], h, year, root), ticker, h, year)


def make_ctx(all_cols: list) -> dict:
    return {"matrix": store.sha_file(consts.MATRIX), "grid": store.sha_file(consts.SETKA), "code": code_sha(), "cols": all_cols}
