"""Ступени круга 7, лист Л1 (карточка, запись «блок X-021 … до счёта круга 7»): Т19у (усадка поправки деревьев) и Т19о (ансамбль с общей моделью). Без нового выбора.

Имена в коде латиницей: T19u25, T19u50, T19u75 (в карточке — Т19у25…), T19o25, T19o50 (Т19о25, Т19о50). Основа всех — `T12_18gp12` (SOURCE): её ячейки, точка (точка сетки, число деревьев,
параметры) и коэффициенты опоры берутся из json ячейки источника.
  u: ŷ = опора + w·(ŷ деревьев − опора), w = 0,25; 0,50; 0,75; s² (обуч., вал.) и остатки Т2в — от усаженного ŷ; для этого деревья ячейки источника переобучаются в той же точке.
  o: ln F = (1 − w)·ln F версии по тикерам + w·ln F общей модели (h5 — LAD.XG5.XL6.К1, h22 — UPR8.XG22.L6; среднее геометрическое её зёрен), w = 0,25; 0,50.
Ключ ячейки = sha матрицы, sha SETKA_T5.csv, sha кода (прежние четыре файла + CODE_FILES), параметры ступени (w, источник, ключ ячейки источника, у o — сводка ряда общей модели).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import consts, store
from .consts import CELLS
from .st2_stages import SETKA_T5

SOURCE = "T12_18gp12"
ZERO = "T18gp_0"  # справка: опора без деревьев (проверка w = 0 у Т19у)
HS = (5, 22)
ST15 = {f"T19u{int(w * 100)}": {"kind": "u", "w": w} for w in (0.25, 0.50, 0.75)}
ST15.update({f"T19o{int(w * 100)}": {"kind": "o", "w": w} for w in (0.25, 0.50)})
ORDER = tuple(ST15)
CODE_FILES = ("st15_stages.py", "st15_cell.py", "st15_gen.py", "st14_stages.py", "st14_cell.py", "st14_har.py", "st12_cell.py", "st12_har.py", "st10_har.py", "st7_har.py",
              "st7_cell.py", "st2_cell.py", "st6_pick.py", "st6_ostatki.py", "st6_stages.py")


def register() -> None:
    """Имена ступеней круга 7 Л1 (и прежних) — в словари ТЕКУЩЕГО процесса; формы включает st14_forms в команде, ПОСЛЕ этого вызова."""
    from . import st14_stages
    st14_stages.register()
    for s in ST15:
        consts.STAGES[s] = ("P14", False, None)


def code_sha() -> str:
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256(store.code_sha(pkg).encode())
    for n in CODE_FILES:
        h.update(n.encode() + (pkg / n).read_bytes())
    return h.hexdigest()


def source_key(h: int, year: int, ticker: str, root: Path = CELLS):
    """Ключ ячейки источника (бумага, h, якорь); None, если ячейка не готова."""
    pq, js = store.paths(SOURCE, ticker, h, year, root)
    return json.loads(js.read_text()).get("key") if pq.exists() and js.exists() else None


def spec(stage: str, h: int, year: int, ticker: str, gen_digest: str | None, root: Path = CELLS):
    """Параметры ключа; None, если источник не готов. gen_digest — сводка ряда общей модели (только у o; у u — None)."""
    sk = source_key(h, year, ticker, root)
    if sk is None:
        return None
    sp = ST15[stage]
    return {"stage": stage, "kind": sp["kind"], "w": sp["w"], "source": SOURCE, "source_key": sk, "gen": gen_digest if sp["kind"] == "o" else None,
            "retrain": "деревья источника в точке его json переобучены для строк final_train и валидации" if sp["kind"] == "u" else None}


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ ячейки; ctx: matrix, grid, code, gen (словарь h -> сводка общей модели). None — источник не готов."""
    sp = spec(stage, h, year, ticker, ctx["gen"].get(h), root)
    if sp is None:
        return None
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grid"], code, sp, ticker, h, year)


def make_ctx(all_cols: list, gen: dict | None = None) -> dict:
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols, "grid": store.sha_file(SETKA_T5), "gen": gen or {}}
