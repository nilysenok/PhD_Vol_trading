"""Ступени круга 4 (карточка, запись «до счёта круга 4 (Т16, формы Т2с15, Т2с20)»): опора Т15 плюс один регрессор — q: ln q0 (среднее rv за 66 дней),
s: доля отрицательной полудисперсии дня t, r: ln RV индекса IMOEX дня t.

Имена в коде латиницей: T16q, T16s, T16r (в карточке — Т16к, Т16с, Т16р). T16x_0 — одна опора без деревьев (справка, в выбор картин не входит). T16x_5 — деревья,
сетка Т5 (34 точки, кривые на ячейке). T12_16x — общий выбор по кривым T16x_5 якорей 2017…Y (как T12_15). Деревья: q — 23 собственных + w0 + m0 + q0 (26 входов);
s, r — 23 + w0 + m0 (25 входов, как у Т15). base_score = 0. Ключ ячейки = sha матрицы, sha SETKA_T5.csv, sha кода (прежние четыре файла + CODE_FILES), параметры
ступени (входы, опора, окна, столбец рынка, источник и сводка ключей ячеек источника). Файлы прежних ступеней не меняются.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import consts, store
from .consts import CELLS
from .st2_stages import SETKA_T5
from .st11_har import MKT_COL, Q_DAYS, SN_FALLBACK
from .st10_har import M_DAYS, W_DAYS

VARS = ("q", "s", "r")
TREE_EXTRA = {"q": ("w0", "m0", "q0"), "s": ("w0", "m0"), "r": ("w0", "m0")}  # добавка к 23 собственным входам деревьев
ST11: dict = {}
for _v in VARS:
    ST11[f"T16{_v}_0"] = {"kind": "zero", "var": _v, "source": None}
    ST11[f"T16{_v}_5"] = {"kind": "tune", "var": _v, "source": None}
    ST11[f"T12_16{_v}"] = {"kind": "multi", "var": _v, "source": f"T16{_v}_5"}
CHAINS = {v: (f"T16{v}_0", f"T16{v}_5", f"T12_16{v}") for v in VARS}
ORDER = tuple(s for v in VARS for s in CHAINS[v])
FIRST = 2017
CODE_FILES = ("st11_stages.py", "st11_cell.py", "st11_har.py", "st10_har.py", "st7_har.py", "st7_cell.py", "st2_cell.py", "st6_pick.py", "st6_ostatki.py")


def n_inputs(var: str) -> int:
    return 23 + len(TREE_EXTRA[var])


def register() -> None:
    """Имена ступеней круга 4 (и прежних листов, круга 3) — в словари ТЕКУЩЕГО процесса; формы включает st11_forms в команде, ПОСЛЕ этого вызова."""
    from . import otchet_vybor, st10_stages
    st10_stages.register()
    for v in VARS:
        otchet_vybor.N_BY_KIND.setdefault(f"P{n_inputs(v)}", n_inputs(v))
    for s, sp in ST11.items():
        consts.STAGES[s] = (f"P{n_inputs(sp['var'])}", False, None)


def cols_of(var: str, all_cols: list) -> list:
    """Входы деревьев: 23 собственных (порядок файла признаков) + добавка варианта."""
    own = consts.stage_cols("T3a", all_cols)
    extra = TREE_EXTRA[var]
    bad = [c for c in extra if c in all_cols]
    if bad:
        raise ValueError(f"имена {bad} уже есть среди признаков матрицы")
    return own + list(extra)


def code_sha() -> str:
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256(store.code_sha(pkg).encode())
    for n in CODE_FILES:
        h.update(n.encode() + (pkg / n).read_bytes())
    return h.hexdigest()


def source_digest(stage: str, h: int, year: int, root: Path = CELLS):
    """Сводка ключей ячеек источника (17 бумаг, якоря 2017…Y); None, если хоть одна не готова."""
    parts = []
    for a in range(FIRST, year + 1):
        for t in data.TICKERS:
            pq, js = store.paths(ST11[stage]["source"], t, h, a, root)
            if not (pq.exists() and js.exists()):
                return None
            parts.append(f"{a}:{t}:{json.loads(js.read_text()).get('key')}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def spec(stage: str, all_cols: list, h: int, year: int, root: Path = CELLS):
    """Параметры ключа; None, если источник не готов."""
    sp = ST11[stage]
    dg = source_digest(stage, h, year, root) if sp["source"] else None
    if sp["source"] and dg is None:
        return None
    return {"stage": stage, "kind": sp["kind"], "cols": cols_of(sp["var"], all_cols), "grid": "K34", "var": sp["var"], "base": ["d0", "w0", "m0", sp["var"]],
            "windows": [1, W_DAYS, M_DAYS, Q_DAYS], "sn_fallback": SN_FALLBACK, "mkt_col": MKT_COL, "base_score": 0.0, "source": sp["source"],
            "source_digest": dg}


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ ячейки; ctx: matrix, grid (sha SETKA_T5.csv), code, cols (234). None — источник не готов."""
    sp = spec(stage, ctx["cols"], h, year, root)
    if sp is None:
        return None
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grid"], code, sp, ticker, h, year)


def make_ctx(all_cols: list) -> dict:
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols, "grid": store.sha_file(SETKA_T5)}
