"""Ступени листа Т-ступени-5 (карточка, запись 04.12.2026 17:50 «до счёта Т10, Т5б/Т6-5б»): усреднение зёрен и сетка Т5 на 122 / 234 признаках.

Т5б / Т5в — своя настройка на сетке Т5 (34 точки), набор 122 / 234; Т6_5б / Т6_5в — общий выбор по кривым Т5б / Т5в; Т10_а / Т10_б / Т10_в —
усреднение пяти зёрен (42–46) в общей точке (h, якорь) ступени Т6_5а / Т6_5б / Т6_5в. Имена латиницей: T5b, T5v, T6_5b, T6_5v, T10_a, T10_b, T10_v.
Файлы ключа кэша прежних ступеней (cell/windows/consts/grid/store/run, st2_*, st3_*, st4_*) не меняются: Т5б/Т6_5б считаются кодом st2_cell
после внесения имён в словарь `st2_stages.ST2` ТОЛЬКО в процессе (`inject`); их ключ — `st2_stages.key`. Ключ Т10 = sha матрицы, sha SETKA_T5.csv,
sha кода (прежние четыре файла + st5_stages/st5_cell), параметры (входы, зёрна, источник, сводка ключей 17 ячеек источника).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import consts, st2_stages as S2, store

SEEDS = (42, 43, 44, 45, 46)
KINDS = {"a": "OWN", "b": "X122", "v": "ALL"}
# ступени, считаемые кодом st2_cell (своя настройка / общий выбор): имя -> (набор, сетка, источник кривых)
ST2_EXTRA = {"T5b": ("X122", "K34", None), "T5v": ("ALL", "K34", None),
             "T6_5b": ("X122", "K34", "T5b"), "T6_5v": ("ALL", "K34", "T5v")}
# усреднение зёрен: имя -> (набор, сетка, источник точки — ступень общего выбора)
ST5 = {f"T10_{s}": (k, "K34", f"T6_5{s}") for s, k in KINDS.items()}
CODE_FILES = ("st5_stages.py", "st5_cell.py")


def inject() -> None:
    """Вносит Т5б/Т5в/Т6_5б/Т6_5в в `st2_stages.ST2` в ТЕКУЩЕМ процессе (файл st2_stages.py не меняется)."""
    for s, v in ST2_EXTRA.items():
        S2.ST2.setdefault(s, v)


def register() -> None:
    """Имена ступеней листов 2–5 и четвёртая форма — в общие словари процесса: единые команды оценки и отчёта видят новые имена."""
    inject()
    from . import st3_forms, st4_stages
    st4_stages.register()
    for s, (kind, _, _) in {**ST2_EXTRA, **ST5}.items():
        consts.STAGES[s] = (kind, False, None)
    st3_forms.enable()


def stages_for(nabor: str) -> list:
    """Порядок запуска набора: a — T10_a; b — T5b, T6_5b, T10_b; v — T5v, T6_5v, T10_v."""
    return [f"T10_{nabor}"] if nabor == "a" else [f"T5{nabor}", f"T6_5{nabor}", f"T10_{nabor}"]


def cols_of(stage: str, all_cols: list) -> list:
    return consts.stage_cols({"OWN": "T3a", "X122": "T3b", "ALL": "T1"}[ST5[stage][0]], all_cols)


def code_sha() -> str:
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256(store.code_sha(pkg).encode())
    for n in CODE_FILES:
        h.update(n.encode() + (pkg / n).read_bytes())
    return h.hexdigest()


def source_digest(stage: str, h: int, year: int, root: Path = consts.CELLS):
    """Сводка ключей 17 ячеек источника точки (h, Y); None, если хоть одна не готова."""
    from models_v2.gl3v.common import data
    parts = []
    for t in data.TICKERS:
        pq, js = store.paths(ST5[stage][2], t, h, year, root)
        if not (pq.exists() and js.exists()):
            return None
        parts.append(f"{t}:{json.loads(js.read_text()).get('key')}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def spec(stage: str, all_cols: list, h: int, year: int, root: Path = consts.CELLS) -> dict:
    kind, gname, src = ST5[stage]
    return {"stage": stage, "kind": kind, "cols": cols_of(stage, all_cols), "grid": gname, "seeds": list(SEEDS), "source": src,
            "source_digest": source_digest(stage, h, year, root)}


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = consts.CELLS) -> str:
    """Ключ ячейки любой ступени листа: Т10 — свой, Т5б/Т6_5б (и «в») — как у `st2_run`. ctx — `st2_stages.make_ctx` (matrix, grids, code, cols)."""
    if stage in ST2_EXTRA:
        return S2.key(ctx, stage, ticker, h, year, root)
    code = hashlib.sha256((store.code_sha() + code_sha()).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grids"][ST5[stage][1]], code, spec(stage, ctx["cols"], h, year, root), ticker, h, year)


def source_of(stage: str) -> str | None:
    """Ступень, чьи 17 ячеек должны быть готовы до старта (None — своя настройка)."""
    return ST5[stage][2] if stage in ST5 else S2.ST2[stage][2]
