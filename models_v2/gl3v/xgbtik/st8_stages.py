"""Ступени круга 2 (карточка, записи «блок владельца X-011; до счёта круга 2 (Т14)» и «уточнение X-012»): шестнадцать ступеней вокруг опоры Т13.

Т14<в> — настройка на ячейке (сетка K = 8, кривые валидации); Т6_14<в> — общий выбор точки по кривым ТОЙ ЖЕ Т14<в> года Y−1 (открываются на full только они).
в: j — опора со скачком j_t = jump_t / rv_d_t; o2/o3/o4 — регрессия опоры по последним W годам (деревья — на расширяющемся окне); u50/u75 — base_margin =
α·опора + (1−α)·среднее ln RV обучающих строк ячейки; p4 — деревья на (rv_d, rv_w, rv_m, jump); p122 — деревья на 122 (собственные + рыночные).
Остальное — как Т13 (23 собственных у деревьев, МНК по строкам обучения модели, base_score = 0). Файлы прежних ступеней не меняются.
Ключ ячейки = sha матрицы, sha SETKA.csv, sha кода (прежние четыре файла + CODE_FILES), параметры ступени, сводка ключей кривых источника (общий выбор).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import consts, store
from .consts import CELLS

BASE = {"jump": False, "W": None, "alpha": None, "cols": "OWN"}
VARIANTS = {"j": {"jump": True}, "o2": {"W": 2}, "o3": {"W": 3}, "o4": {"W": 4}, "u50": {"alpha": 0.50}, "u75": {"alpha": 0.75},
            "p4": {"cols": "P4"}, "p122": {"cols": "X122"}}
P4 = ("rv_d", "rv_w", "rv_m", "jump")
ST8: dict = {}
for _v, _kw in VARIANTS.items():
    ST8["T14" + _v] = {**BASE, **_kw, "kind": "tune", "source": None}
    ST8["T6_14" + _v] = {**BASE, **_kw, "kind": "common", "source": "T14" + _v}
ORDER = tuple(f"{p}14{v}" for v in ("u75", "u50", "o3", "j", "p4", "o2", "o4", "p122") for p in ("T", "T6_"))
CODE_FILES = ("st8_stages.py", "st8_cell.py", "st8_har.py", "st7_har.py", "st7_cell.py", "st2_cell.py", "st6_ostatki.py")


def register() -> None:
    """Имена ступеней круга 2 (и прежних листов) и пять форм — в словари ТЕКУЩЕГО процесса (файлы прежних модулей не меняются)."""
    from . import otchet_vybor, st7_stages
    st7_stages.register()
    otchet_vybor.N_BY_KIND.setdefault("P4", len(P4))
    for s, sp in ST8.items():
        consts.STAGES[s] = (sp["cols"], False, None)


def cols_of(stage: str, all_cols: list) -> list:
    """Входы деревьев: 23 собственных / 4 (P4, в порядке P4) / 122 (собственные + рыночные); порядок — как в файле признаков."""
    kind = ST8[stage]["cols"]
    if kind == "P4":
        miss = [c for c in P4 if c not in all_cols]
        if miss:
            raise ValueError(f"нет признаков {miss}")
        return list(P4)
    return consts.stage_cols("T3a" if kind == "OWN" else "T3b", all_cols)


def code_sha() -> str:
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256(store.code_sha(pkg).encode())
    for n in CODE_FILES:
        h.update(n.encode() + (pkg / n).read_bytes())
    return h.hexdigest()


def source_digest(stage: str, h: int, year: int, root: Path = CELLS):
    """Сводка ключей ячеек источника (17 бумаг, якорь Y); None, если хоть одна не готова."""
    parts = []
    for t in data.TICKERS:
        pq, js = store.paths(ST8[stage]["source"], t, h, year, root)
        if not (pq.exists() and js.exists()):
            return None
        parts.append(f"{year}:{t}:{json.loads(js.read_text()).get('key')}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def spec(stage: str, all_cols: list, h: int, year: int, root: Path = CELLS):
    """Параметры ключа; None, если источник не готов."""
    sp = ST8[stage]
    dg = source_digest(stage, h, year, root) if sp["source"] else None
    if sp["source"] and dg is None:
        return None
    return {"stage": stage, "kind": sp["kind"], "cols": cols_of(stage, all_cols), "grid": "K8", "jump": sp["jump"], "W": sp["W"],
            "alpha": sp["alpha"], "base_score": 0.0, "source": sp["source"], "source_digest": dg}


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ ячейки; ctx: matrix, grid (sha SETKA.csv), code, cols (234). None — источник не готов."""
    sp = spec(stage, ctx["cols"], h, year, root)
    if sp is None:
        return None
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grid"], code, sp, ticker, h, year)


def make_ctx(all_cols: list) -> dict:
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols, "grid": store.sha_file(consts.SETKA)}
