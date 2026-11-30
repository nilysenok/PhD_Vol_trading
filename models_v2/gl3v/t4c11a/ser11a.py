"""Р7-K11A, K11A-3: ряды ступеней, контролей и абляций цикла 11А h1 на кадре `kadr11a.frame` (формулы карточки, разд. 3). Чистые функции на ln-рядах кадра; реестра и диска здесь нет.

Деревья: `walk11a.walk_gbm` (13 признаков HG; сетка {0; 200; 400; 800; 1600}); LIN — `walk10.walk_g(kind="lin")` без изменений (23 признака, λ ∈ `form10.LAMS`, θ = 0 — точка правила R, годовая).
HGN = ln HH½ + S(g) помесячно; HGt, HGtm, HGtS — абляции (без S годовая / без S помесячно / S годовая); INL = ln LIN + g_lin(23); A3 = ½ ln B0c8 + ½ ln INL; A3N = A3 + S(g) помесячно.
Плацебо — признаки сдвинуты на 252 сессии бумаги без переноса (`stupeni.shifted`, не `np.roll`): HGNp — 13 входов; INLp, A3p, A3Np — 23 и 13 входов (опора LIN, B0c8 не трогается). Годы 2017…конец окна; 2017 — g ≡ 0 побитно."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4c10 import feat10 as FE, walk10 as WK
from models_v2.gl3v.t4c11a import walk11a as W11
from models_v2.gl3v.t4c9 import stupeni as ST

SHIFT = 252
ALL = ("HGN", "HGNp", "HGt", "HGtm", "HGtS", "INL", "A3", "A3N", "INLp", "A3p", "A3Np")
DEPS = {"A3": ("INL",), "A3N": ("A3",), "A3p": ("INLp",), "A3Np": ("A3p",)}
TREE_RUNS = {                    # имя -> (опора: "hh" | "A3" | "A3p", плацебо, S, помесячная)
    "HGN": ("hh", False, True, True),
    "HGNp": ("hh", True, True, True),
    "HGt": ("hh", False, False, False),
    "HGtm": ("hh", False, False, True),
    "HGtS": ("hh", False, True, False),
    "A3N": ("A3", False, True, True),
    "A3Np": ("A3p", True, True, True),
}


def years_of(fr: dict) -> range:
    return range(2017, int(fr["key"]["date"].max().year) + 1)


def shift_cols(fr: dict, X) -> np.ndarray:
    """Все столбцы сдвинуты на 252 сессии бумаги без переноса; первые 252 строки бумаги — NaN."""
    return np.column_stack([ST.shifted(X[:, j], fr["tk"], fr["d"], SHIFT, fill=np.nan) for j in range(X.shape[1])])


def _need(want) -> set:
    need, todo = set(), list(want)
    while todo:
        n = todo.pop()
        if n not in need:
            need.add(n)
            todo += DEPS.get(n, ())
    return need


def _lin(fr: dict, X23) -> tuple:
    return WK.walk_g(fr["d"], fr["tp"], fr["tk"], fr["y"], fr["lin"], X23, 1, "lin", years_of(fr))


def _trees(fr: dict, off, X13, S: bool, monthly: bool) -> tuple:
    return W11.walk_gbm(fr["d"], fr["tp"], fr["tk"], fr["y"], off, X13, 1, years_of(fr), W11.TREES, S, monthly)


def h1_series(fr: dict, X=None, want=ALL) -> tuple:
    """-> ({имя: ln F}, {имя: [снимки годов]}); X — матрица 23 признаков кадра или её переставленная копия (к2); want — нужные ряды (с зависимостями)."""
    X = fr["X"] if X is None else X
    cols, need = fr["cols"], _need(want)
    ix13 = [cols.index(c) for c in FE.HG_COLS]
    ser, snaps = {"B0": fr["hg"], "HH": fr["hh"], "B0c8": fr["b0c8"], "LIN": fr["lin"], "K": fr["lk"]}, {}
    Xs = shift_cols(fr, X) if need & {"HGNp", "INLp", "A3Np"} else None
    if "INL" in need:
        ser["INL"], snaps["INL"] = _lin(fr, X)
    if "A3" in need:
        ser["A3"] = 0.5 * (fr["b0c8"] + ser["INL"])
    if "INLp" in need:
        ser["INLp"], snaps["INLp"] = _lin(fr, Xs)
    if "A3p" in need:
        ser["A3p"] = 0.5 * (fr["b0c8"] + ser["INLp"])
    for nm, (o, plc, S, mon) in TREE_RUNS.items():
        if nm in need:
            ser[nm], snaps[nm] = _trees(fr, ser["HH"] if o == "hh" else ser[o], (Xs if plc else X)[:, ix13], S, mon)
    return ser, snaps
