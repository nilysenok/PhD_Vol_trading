"""Р7-K10, K10-2: ряды ступеней, контролей и абляций цикла 10 на кадре `kadr10.frame` (формулы карточек, разд. 3). Чистые функции на ln-рядах кадра; реестра и диска здесь нет.

h1: INT (ядро + g_LIN по 23), INTn (21, без ℓ), INTl (ℓ, ANC), INTg (17, без G4), INTp (23 сдвинуты на 252), HG (HH½ + g_GBM по 13), HGp (13 сдвинуты), INT+ (ln INT + деревья по 23),
F1 = ½(ln INT + ln HG), F1p = ½(ln INTp + ln HGp), F1l = ½(ln INTl + ln HH½). h22: DIR22, HD22, HD22L, HD22p, к1 (`hd22`). Сдвиг везде — по строкам бумаги в порядке даты, без переноса (`stupeni.shifted`, не `np.roll`).
Переоценка раз в год (`walk10`), годы 2017…конец окна; 2017 и годы с коротким пулом — g ≡ 0 побитно."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4c10 import feat10 as FE, hd22 as HD, walk10 as WK
from models_v2.gl3v.t4c9 import stupeni as ST

SHIFT = 252
BASIC = {                                   # имя -> (опора: "k" ядро | "b0" база, столбцы, форма, сдвиг на 252)
    "INT": ("k", FE.INT_COLS, "lin", False),
    "INTn": ("k", FE.NEW, "lin", False),
    "INTl": ("k", FE.ELL, "lin", False),
    "INTg": ("k", [c for c in FE.INT_COLS if c not in FE.G4], "lin", False),
    "INTp": ("k", FE.INT_COLS, "lin", True),
    "HG": ("b0", FE.HG_COLS, "gbm", False),
    "HGp": ("b0", FE.HG_COLS, "gbm", True),
}
DEPS = {"INT+": ("INT",), "F1": ("INT", "HG"), "F1p": ("INTp", "HGp"), "F1l": ("INTl",)}
H1_ALL = tuple(BASIC) + ("INT+", "F1", "F1p", "F1l")


def years_of(fr: dict) -> range:
    return range(2017, int(fr["key"]["date"].max().year) + 1)


def shift_cols(fr: dict, X) -> np.ndarray:
    """Все столбцы сдвинуты на 252 сессии бумаги без переноса; первые 252 строки бумаги — NaN (после стандартизации — 0)."""
    return np.column_stack([ST.shifted(X[:, j], fr["tk"], fr["d"], SHIFT, fill=np.nan) for j in range(X.shape[1])])


def _need(want) -> set:
    need, todo = set(), list(want)
    while todo:
        n = todo.pop()
        if n not in need:
            need.add(n)
            todo += DEPS.get(n, ())
    return need


def _walk(fr: dict, off, X, kind: str) -> tuple:
    return WK.walk_g(fr["d"], fr["tp"], fr["tk"], fr["y"], off, X, fr["h"], kind, years_of(fr))


def h1_series(fr: dict, X=None, want=H1_ALL) -> tuple:
    """-> ({имя: ln F}, {имя: [снимки годов]}); X — матрица признаков кадра (23 столбца `INT_COLS`) или её переставленная копия (к2); want — нужные ряды (с зависимостями)."""
    X = fr["X"] if X is None else X
    cols, need = fr["cols"], _need(want)
    ix = lambda cs: [cols.index(c) for c in cs]  # noqa: E731
    ser, snaps = {"B0": fr["b0"], "K": fr["lk"]}, {}
    Xs = shift_cols(fr, X) if need & {"INTp", "HGp"} else None
    for nm, (o, cs, kind, sh) in BASIC.items():
        if nm in need:
            ser[nm], snaps[nm] = _walk(fr, fr["lk"] if o == "k" else fr["b0"], (Xs if sh else X)[:, ix(cs)], kind)
    if "INT+" in need:
        ser["INT+"], snaps["INT+"] = _walk(fr, ser["INT"], X, "gbm")
    if "F1" in need:
        ser["F1"] = 0.5 * (ser["INT"] + ser["HG"])
    if "F1p" in need:
        ser["F1p"] = 0.5 * (ser["INTp"] + ser["HGp"])
    if "F1l" in need:
        ser["F1l"] = 0.5 * (ser["INTl"] + fr["b0"])
    return ser, snaps


def h22_series(fr: dict, dirv=None, with_c1k: bool = True) -> dict:
    """-> {имя: ln F}: B0 = HS22, K, M22, DIR22, HD22, HD22L, HD22p (+ к1 `C1k`); `dirv` — подменённый ln DIR22 (к2)."""
    dirv = fr["dir"] if dirv is None else dirv
    ser = {"B0": fr["b0"], "K": fr["lk"], "M22": fr["m22"], "DIR22": dirv}
    ser["HD22"], k = HD.hd22(fr, dirv)
    ser["HD22L"] = HD.hd22l(fr, dirv, k)
    ser["HD22p"], _ = HD.hd22p(fr, dirv)
    if with_c1k:
        ci = HD.const_input(fr, years_of(fr))
        ser["C1k"] = HD.mix(fr["b0"], ci, HD.kappa(fr["d"], fr["tp"], fr["tk"], fr["y"], fr["b0"], ci))
    return ser
