"""Ступени листа Т-ступени-2 (карточка, запись 04.12.2026 «до счёта Т5–Т7»): определения, сетка Т5, наборы входов, ключ кэша.

Файлы ключа кэша прежних ступеней (cell/windows/consts/grid/store/run) не меняются: новые ступени вызывают их функции с другими
аргументами. Набор входов задаётся списком столбцов (`run_cell` берёт из него собственные признаки), сетка — файлом.
Ключ новых ступеней = sha матрицы, sha файла своей сетки, sha кода (прежние четыре файла + st2_stages.py + st2_cell.py),
параметры ступени (набор входов, источник, сводка ключей ячеек источника).
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from . import consts, grid, store

SETKA_T5 = consts.DOC / "SETKA_T5.csv"
T5_SEED, T5_LHS = 2812, 32
HAR = ("rv_d", "rv_w", "rv_m", "jump")  # 4 входа Т7 (как XL6)
# явные точки Т5 (карточка): самая регуляризованная и середина диапазонов (глубина 5,5 → 6: как середина страты LHS)
EXPLICIT = ({"max_depth": 3, "learning_rate": 0.01, "subsample": 0.7, "colsample_bytree": 0.5, "min_child_weight": 50.0,
             "reg_alpha": 1.0, "reg_lambda": 5.0},
            {"max_depth": 6, "learning_rate": 0.055, "subsample": 0.8, "colsample_bytree": 0.65, "min_child_weight": 27.5,
             "reg_alpha": 0.5, "reg_lambda": 2.5})
# ступень -> (набор входов, файл сетки, источник кривых валидации или None — своя настройка)
ST2 = {"T7": ("HAR", "K8", None), "T5a": ("OWN", "K34", None), "T6a": ("OWN", "K8", "T3a"), "T6b": ("X122", "K8", "T3b"),
       "T6v": ("ALL", "K8", "T1"), "T7_6": ("HAR", "K8", "T7"), "T6_5a": ("OWN", "K34", "T5a")}
GRID_FILE = {"K8": consts.SETKA, "K34": SETKA_T5}
CODE_FILES = ("st2_stages.py", "st2_cell.py")


def cols_of(stage: str, all_cols: list) -> list:
    """Столбцы входов ступени из списка 234 (порядок файла); Т7 — ровно HAR."""
    kind = ST2[stage][0]
    if kind == "HAR":
        missing = [c for c in HAR if c not in all_cols]
        if missing:
            raise ValueError(f"нет входов HAR: {missing}")
        return list(HAR)
    return consts.stage_cols({"OWN": "T3a", "X122": "T3b", "ALL": "T1"}[kind], all_cols)


def register() -> None:
    """Вносит новые ступени в общие словари проекта в ТЕКУЩЕМ процессе (файлы не меняются): оценка и отчёт видят их имена."""
    from . import otchet_vybor
    for s, (kind, _, _) in ST2.items():
        consts.STAGES[s] = (kind, False, None)
    otchet_vybor.N_BY_KIND.setdefault("HAR", len(HAR))


def lhs_t5() -> list:
    """34 точки Т5: 32 LHS (зерно 2812) + 2 явные."""
    pts = grid.lhs_points(T5_LHS, T5_SEED) + [dict(p) for p in EXPLICIT]
    for p in pts:
        grid.check_params(p, max(consts.NS))
    return pts


def write_setka_t5(path: Path = SETKA_T5) -> None:
    """Пишет SETKA_T5.csv один раз (существующий файл не перезаписывается)."""
    if path.exists():
        raise FileExistsError(path)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["point"] + list(consts.GRID_PARAMS))
        for i, p in enumerate(lhs_t5()):
            w.writerow([i] + [p[n] for n in consts.GRID_PARAMS])


def code_sha() -> str:
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256(store.code_sha(pkg).encode())
    for n in CODE_FILES:
        h.update(n.encode() + (pkg / n).read_bytes())
    return h.hexdigest()


def source_digest(stage: str, h: int, year: int, root: Path = consts.CELLS):
    """Сводка ключей 17 ячеек источника (stage, h, год); None, если хоть одна не готова (ступень Т6 не считается)."""
    from models_v2.gl3v.common import data
    src = ST2[stage][2]
    parts = []
    for t in data.TICKERS:
        pq, js = store.paths(src, t, h, year, root)
        if not (pq.exists() and js.exists()):
            return None
        parts.append(f"{t}:{json.loads(js.read_text()).get('key')}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def spec(stage: str, all_cols: list, h: int, year: int, root: Path = consts.CELLS) -> dict:
    kind, gname, src = ST2[stage]
    return {"stage": stage, "kind": kind, "cols": cols_of(stage, all_cols), "grid": gname, "source": src,
            "source_digest": source_digest(stage, h, year, root) if src else None}


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = consts.CELLS) -> str:
    """Ключ ячейки новой ступени; ctx: matrix (sha), grids {имя: sha}, code (sha), cols (234)."""
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grids"][ST2[stage][1]], code, spec(stage, ctx["cols"], h, year, root), ticker, h, year)


def make_ctx(all_cols: list) -> dict:
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols,
            "grids": {k: store.sha_file(p) for k, p in GRID_FILE.items() if p.exists()}}


if __name__ == "__main__":  # python3 -m models_v2.gl3v.xgbtik.st2_stages  — записать SETKA_T5.csv
    write_setka_t5()
    print(SETKA_T5, store.sha_file(SETKA_T5))
