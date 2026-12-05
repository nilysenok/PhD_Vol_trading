"""Ступени круга 6 (карточка, запись «до счёта круга 6 (Т18)»): Т17о с границами объёма v0 строк валидации и прогноза.

Имена в коде латиницей: T18g, T18gp, T18g12, T18gp12 (в карточке — Т18г, Т18гп, Т18г12, Т18гп12). g — опора 1, ln d0, ln w0, ln m0, sn0, v0 с границами v0 [min, max]
обучающих строк модели (`st14_har`); gp — то же и пол Т17п; g12 / gp12 — те же опоры, но деревья получают K_SEL = 12 собственных признаков из 23 по правилу Т11 (наибольший
средний по бумагам total_gain моделей T6_5a якоря Y−1, `st6_pick.select_features`; для якоря 2017 — все 23) плюс w0 и m0 (14 входов; для 2017 — 25).
T18x_0 — одна опора без деревьев (справка; только g и gp; в выбор картин не входит). T18x_5 — деревья, сетка Т5, кривые на ячейке. T12_18x — общий выбор по кривым T18x_5
якорей 2017…Y (`st6_pick.pick_multi`). base_score = 0. Ключ ячейки = sha матрицы, sha SETKA_T5.csv, sha кода (прежние четыре файла + CODE_FILES), параметры ступени
(входы, опора, окна, пол, границы, источник и сводка ключей источника, сводка total_gain у g12 / gp12). Прежние файлы не меняются.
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
from .st6_stages import gain_path, gains_digest, jread
from .st10_har import M_DAYS, W_DAYS
from .st12_har import FLOOR_PCT, SN_FALLBACK, VOL_DAYS

TREE_EXTRA = ("w0", "m0")  # добавка к собственным входам деревьев
K_SEL = 12  # собственных признаков у g12 / gp12 (правило Т11-12)
BASE = ["d0", "w0", "m0", "sn0", "v0"]
FIRST = 2017
VARIANTS = {"g": "g", "gp": "gp", "g12": "g", "gp12": "gp"}  # имя ступени -> опора (st14_har.VARS)
SEL = ("g12", "gp12")  # варианты с отбором признаков деревьев
ST14: dict = {}
for _n, _var in VARIANTS.items():
    if _n not in SEL:
        ST14[f"T18{_n}_0"] = {"kind": "zero", "var": _var, "sel": False, "source": None}
    ST14[f"T18{_n}_5"] = {"kind": "tune", "var": _var, "sel": _n in SEL, "source": None}
    ST14[f"T12_18{_n}"] = {"kind": "multi", "var": _var, "sel": _n in SEL, "source": f"T18{_n}_5"}
CHAINS = {n: ((f"T18{n}_0",) if n not in SEL else ()) + (f"T18{n}_5", f"T12_18{n}") for n in VARIANTS}
ORDER = tuple(s for n in VARIANTS for s in CHAINS[n])
CODE_FILES = ("st14_stages.py", "st14_cell.py", "st14_har.py", "st12_cell.py", "st12_har.py", "st10_har.py", "st7_har.py", "st7_cell.py", "st2_cell.py",
              "st6_pick.py", "st6_ostatki.py", "st6_stages.py")


def register() -> None:
    """Имена ступеней круга 6 (и прежних) — в словари ТЕКУЩЕГО процесса; формы включает st14_forms в команде, ПОСЛЕ этого вызова."""
    from . import otchet_vybor, st12_stages
    st12_stages.register()
    otchet_vybor.N_BY_KIND.setdefault("P25", 25)
    otchet_vybor.N_BY_KIND.setdefault("P14", K_SEL + len(TREE_EXTRA))
    for s, sp in ST14.items():
        consts.STAGES[s] = ("P14" if sp["sel"] else "P25", False, None)


def cols_for(stage: str, h: int, year: int, all_cols: list, root: Path = CELLS) -> list:
    """Входы деревьев якоря year: 23 собственных (у g / gp) или K_SEL лучших по total_gain моделей T6_5a якоря year−1 (g12 / gp12; для 2017 — все 23) + w0 + m0."""
    own = consts.stage_cols("T3a", all_cols)
    bad = [c for c in TREE_EXTRA if c in all_cols]
    if bad:
        raise ValueError(f"имена {bad} уже есть среди признаков матрицы")
    if ST14[stage]["sel"] and year > FIRST:
        gains = {t: jread(gain_path(t, h, year - 1, root))["gain"] for t in data.TICKERS}
        own = select_features(gains, own, K_SEL)
    return own + list(TREE_EXTRA)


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
            pq, js = store.paths(ST14[stage]["source"], t, h, a, root)
            if not (pq.exists() and js.exists()):
                return None
            parts.append(f"{a}:{t}:{json.loads(js.read_text()).get('key')}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def spec(stage: str, all_cols: list, h: int, year: int, root: Path = CELLS):
    """Параметры ключа; None, если источник или total_gain (у g12 / gp12) не готовы."""
    sp = ST14[stage]
    dg = source_digest(stage, h, year, root) if sp["source"] else None
    gd = gains_digest(h, year, root) if sp["sel"] and year > FIRST else None
    if (sp["source"] and dg is None) or (sp["sel"] and year > FIRST and gd is None):
        return None
    floor = {"pct": FLOOR_PCT, "of": "d0 обучающих строк модели", "target": "ln(max(RV, пол) + EPS) только в оценке опоры"} if sp["var"] == "gp" else None
    bounds = "v0 строк валидации и прогноза ограничен [min, max] v0 обучающих строк модели (своя бумага, свой якорь); обучение не меняется"
    return {"stage": stage, "kind": sp["kind"], "cols": cols_for(stage, h, year, all_cols, root), "grid": "K34", "var": sp["var"], "base": BASE,
            "windows": [1, W_DAYS, M_DAYS, VOL_DAYS], "sn_fallback": SN_FALLBACK, "floor": floor, "v0_bounds": bounds, "base_score": 0.0,
            "k_sel": K_SEL if sp["sel"] else None, "gains_digest": gd, "source": sp["source"], "source_digest": dg}


def key(ctx: dict, stage: str, ticker: str, h: int, year: int, root: Path = CELLS):
    """Ключ ячейки; ctx: matrix, grid (sha SETKA_T5.csv), code, cols (234). None — источник или total_gain не готовы."""
    sp = spec(stage, ctx["cols"], h, year, root)
    if sp is None:
        return None
    code = hashlib.sha256((store.code_sha() + ctx["code"]).encode()).hexdigest()
    return store.cell_key(ctx["matrix"], ctx["grid"], code, sp, ticker, h, year)


def make_ctx(all_cols: list) -> dict:
    return {"matrix": store.sha_file(consts.MATRIX), "code": code_sha(), "cols": all_cols, "grid": store.sha_file(SETKA_T5)}
