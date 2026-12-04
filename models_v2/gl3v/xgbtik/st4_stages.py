"""Ступени листа Т-ступени-4 (карточка, запись 04.12.2026 17:08 «до счёта Т9»): опорный уровень (base_margin).

Т9д / Т9н / Т9м — base_margin строки = ln(x_t), x = rv_d / rv_w / rv_m своей бумаги на день t. Если x_t ≤ 0 или пропуск — следующий по списку
rv_d → rv_w → rv_m → среднее ln RV обучающей части ячейки (Т9н начинает с rv_w, Т9м — с rv_m). Опорный признак остаётся среди входов.
Имена: T9{d,n,m}_{a,b,v} — своя настройка (K = 8, SETKA.csv), T6_9{d,n,m}_{a,b,v} — общий выбор точки сетки по кривым ступени T9х_х;
суффикс набора: a — 23 собственных, b — 122, v — 234. Файлы ключа кэша прежних ступеней и st2_/st3_ не меняются; имена вносятся в
`consts.STAGES` только в процессе (`register`). Ключ = sha матрицы, sha SETKA.csv, sha кода (прежние четыре файла + st4_stages/st4_cell/st2_cell),
параметры ступени (входы, опора, цепочка замены, источник, сводка ключей источника).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import consts, store

CHAINS = {"d": ("rv_d", "rv_w", "rv_m"), "n": ("rv_w", "rv_m"), "m": ("rv_m",)}
KINDS = {"a": "OWN", "b": "X122", "v": "ALL"}
ST4: dict = {}  # ступень -> (набор входов, опора d/n/m, источник кривых валидации или None — своя настройка)
for _o in CHAINS:
    for _s, _k in KINDS.items():
        ST4[f"T9{_o}_{_s}"] = (_k, _o, None)
        ST4[f"T6_9{_o}_{_s}"] = (_k, _o, f"T9{_o}_{_s}")
CODE_FILES = ("st4_stages.py", "st4_cell.py", "st2_cell.py")
BASE_STAGE = {"OWN": "T3a", "X122": "T3b", "ALL": "T1"}  # набор входов берётся тем же правилом, что у ступеней-основ


def register() -> None:
    """Вносит имена ступеней листов 2, 3 и 4 в общие словари проекта в ТЕКУЩЕМ процессе; файлы не меняются."""
    from . import st3_stages
    st3_stages.register()
    for s, (kind, _, _) in ST4.items():
        consts.STAGES[s] = (kind, False, None)


def cols_of(stage: str, all_cols: list) -> list:
    return consts.stage_cols(BASE_STAGE[ST4[stage][0]], all_cols)


def stages_for(nabor: str, opory: str = "n,d,m") -> list:
    """Порядок запуска набора: сначала свои настройки T9х, затем общие выборы T6_9х (например, nabor='b' → T9n_b,T9d_b,T9m_b,T6_9n_b,…)."""
    os_ = opory.split(",")
    return [f"T9{o}_{nabor}" for o in os_] + [f"T6_9{o}_{nabor}" for o in os_]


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
        pq, js = store.paths(ST4[stage][2], t, h, year, root)
        if not (pq.exists() and js.exists()):
            return None
        parts.append(f"{t}:{json.loads(js.read_text()).get('key')}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def spec(stage: str, all_cols: list, h: int, year: int, root: Path = consts.CELLS) -> dict:
    kind, o, src = ST4[stage]
    return {"stage": stage, "kind": kind, "opora": o, "chain": CHAINS[o], "cols": cols_of(stage, all_cols), "grid": "K8",
            "source": src, "base_score": 0.0, "source_digest": source_digest(stage, h, year, root) if src else None}


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = consts.CELLS) -> str:
    """Ключ ячейки; ctx: matrix (sha), grid (sha SETKA.csv), code (sha), cols (234)."""
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grid"], code, spec(stage, ctx["cols"], h, year, root), ticker, h, year)


def make_ctx(all_cols: list) -> dict:
    return {"matrix": store.sha_file(consts.MATRIX), "grid": store.sha_file(consts.SETKA), "code": code_sha(), "cols": all_cols}
