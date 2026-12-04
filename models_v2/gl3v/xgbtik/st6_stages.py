"""Ступени листа Т-ступени-6 (карточка, запись 04.12.2026 18:03 «до счёта Т12, форма Т2в, Т11»): Т12_a, Т11_8, Т11_12; ключ кэша.

Т12_a — как T6_5a (23 собственных, сетка Т5, модели по тикеру), но общая точка (h, якорь Y) — минимум среднего по бумагам и по валидационным
годам QLIKE по кривым ячеек T5a якорей 2017…Y (равные веса годов). Т11_k — входы якоря Y: k признаков из 23 с наибольшим средним по бумагам
total_gain итоговых моделей T6_5a якоря Y−1 (якорь 2017 — все 23); кривые валидации на отобранном наборе считаются заново (сетка Т5) для
каждого якоря; для якоря 2017 кривая — T5a (тот же набор, те же расчёты); общий выбор — как у Т12 по кривым якорей 2017…Y своей ступени.
Файлы прежних ступеней не меняются. Рядом с `cells/` лежат: `krivye/<ступень>/` (кривые Т11), `gains/` (total_gain T6_5a), `ostatki/<ступень>/`.
Ключ = sha матрицы, sha SETKA_T5.csv, sha кода (прежние четыре файла + st6_stages/st6_cell/st6_pick), параметры (входы, сводки ключей кривых и total_gain).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import consts, store
from .consts import CELLS
from .st2_stages import SETKA_T5
from .st6_pick import select_features

ST6 = {"T12_a": None, "T11_8": 8, "T11_12": 12}  # ступень -> k признаков (None — все 23)
SRC, GAIN_SRC, FIRST = "T5a", "T6_5a", 2017
CODE_FILES = ("st6_stages.py", "st6_cell.py", "st6_pick.py")


def side(root: Path, name: str) -> Path:
    return root.parent / name


def curve_path(stage: str, t: str, h: int, y: int, root: Path = CELLS) -> Path:
    return side(root, "krivye") / stage / f"{t}_h{h}_{y}.json"


def gain_path(t: str, h: int, y: int, root: Path = CELLS) -> Path:
    return side(root, "gains") / f"{t}_h{h}_{y}.json"


def jread(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def curve_source(stage: str, t: str, h: int, a: int, root: Path = CELLS) -> Path:
    """Файл кривой валидации бумаги для якоря a: Т12 и якорь 2017 — json ячейки T5a, иначе — кривая Т11 на отобранном наборе."""
    if ST6[stage] is None or a == FIRST:
        return store.paths(SRC, t, h, a, root)[1]
    return curve_path(stage, t, h, a, root)


def curves_digest(stage: str, h: int, year: int, root: Path = CELLS):
    """Сводка ключей кривых всех бумаг якорей 2017…year; None, если хоть одной нет."""
    parts = []
    for a in range(FIRST, year + 1):
        for t in data.TICKERS:
            m = jread(curve_source(stage, t, h, a, root))
            if m is None or "key" not in m:
                return None
            parts.append(f"{a}:{t}:{m['key']}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def load_per_year(stage: str, h: int, year: int, grid: list, root: Path = CELLS) -> dict:
    """{якорь: {"curves": {бумага: кривая}, "n_val": строк}} для якорей 2017…year включительно (будущих якорей нет)."""
    out = {}
    for a in range(FIRST, year + 1):
        curves, n_val = {}, 0
        for t in data.TICKERS:
            m = jread(curve_source(stage, t, h, a, root))
            if m is None:
                raise FileNotFoundError(f"нет кривой {stage} {t} h{h} Y{a}")
            assert (m["ticker"], m["h"], m["year"]) == (t, h, a), f"чужая кривая {t} h{h} Y{a}"
            if "params" in m:  # ячейка T5a хранит выбранную точку; кривая Т11 — только QLIKE по сетке
                assert m["params"] == grid[m["point"]], f"сетка иная: {t} h{h} Y{a}"
            curves[t], n_val = m["qlike_val"], n_val + int(m["n_val"])
        out[a] = {"curves": curves, "n_val": n_val}
    return out


def gains_digest(h: int, year: int, root: Path = CELLS):
    """Сводка ключей total_gain 17 моделей T6_5a якоря year−1; None, если хоть одной нет."""
    parts = []
    for t in data.TICKERS:
        m = jread(gain_path(t, h, year - 1, root))
        if m is None:
            return None
        parts.append(f"{t}:{m['key']}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def cols_for(stage: str, h: int, year: int, all_cols: list, root: Path = CELLS) -> list:
    """Входы якоря year: Т12 и якорь 2017 — 23 собственных; Т11 — k лучших по total_gain моделей T6_5a якоря year−1 (файлы gains)."""
    own, k = consts.stage_cols("T3a", all_cols), ST6[stage]
    if k is None or year == FIRST:
        return own
    gains = {t: jread(gain_path(t, h, year - 1, root))["gain"] for t in data.TICKERS}
    return select_features(gains, own, k)


def code_sha() -> str:
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256(store.code_sha(pkg).encode())
    for n in CODE_FILES:
        h.update(n.encode() + (pkg / n).read_bytes())
    return h.hexdigest()


def spec(stage: str, all_cols: list, h: int, year: int, root: Path = CELLS):
    """Параметры ключа ячейки; None, если входы (кривые, total_gain) ещё не готовы."""
    d = curves_digest(stage, h, year, root)
    g = gains_digest(h, year, root) if ST6[stage] is not None and year > FIRST else None
    if d is None or (ST6[stage] is not None and year > FIRST and g is None):
        return None
    return {"stage": stage, "k": ST6[stage], "cols": cols_for(stage, h, year, all_cols, root), "grid": "K34", "source": SRC,
            "curves_digest": d, "gains_digest": g}


def _code(ctx: dict) -> str:
    return hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ ячейки ступени; None, если входы не готовы."""
    sp = spec(stage, ctx["cols"], h, year, root)
    return None if sp is None else store.cell_key(ctx["matrix"], ctx["grids"]["K34"], _code(ctx), sp, ticker, h, year)


def curve_key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ кривой Т11 бумаги; None, если нет total_gain для набора."""
    if year > FIRST and gains_digest(h, year, root) is None:
        return None
    sp = {"stage": stage + "_kriv", "cols": cols_for(stage, h, year, ctx["cols"], root), "grid": "K34"}
    return store.cell_key(ctx["matrix"], ctx["grids"]["K34"], _code(ctx), sp, ticker, h, year)


def gain_key(ctx: dict, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ total_gain модели T6_5a (бумага, h, якорь year); None, если ячейка T6_5a не готова."""
    m = jread(store.paths(GAIN_SRC, ticker, h, year, root)[1])
    if m is None:
        return None
    sp = {"stage": "gain", "source": GAIN_SRC, "source_key": m["key"], "cols": consts.stage_cols("T3a", ctx["cols"])}
    return store.cell_key(ctx["matrix"], ctx["grids"]["K34"], _code(ctx), sp, ticker, h, year)


def make_ctx(all_cols: list) -> dict:
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols, "grids": {"K34": store.sha_file(SETKA_T5)}}


def register() -> None:
    """Имена ступеней листов 2–6 и ПЯТЬ форм — в общие словари процесса (файлы прежних модулей не меняются)."""
    from . import st5_stages, st6_forms
    st5_stages.register()
    for s in ST6:
        consts.STAGES[s] = ("OWN", False, None)
    st6_forms.enable()
