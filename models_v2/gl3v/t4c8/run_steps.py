"""Р6-K8D, K8-4: ступени лестниц цикла 8 по h — формулы карточек C8 разд. 3 (только счёт, без записи и без реестра).

Вход ступени — словарь столбцов `col` (ln-ряды кадра `inputs.frame` + h1: `lgbm`) и контекст `c` (`tk` коды бумаг, `d`, `tp`, `y`, `h`). Столбцы можно подменить (к2: `perm`).
Все проходы — `anc2.anchor_walk` / `anc2_i.walk` с `RSpec(embargo=h)` явно (класс № 99); пулы без параметров — `anc2.pool`; плацебо — `anc2.shifted` (252 сессии бумаги, без переноса, не `np.roll`).
Ступень -> (ln F, снимки RFit в ряд | None, ln core | None). Ничего не пишет."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c7 import walk as W
from models_v2.gl3v.t4c8 import anc2 as A2, anc2_i as AI

CUT_2018 = np.datetime64("2018-02-01", "ns")


def spec(c) -> W.RSpec:
    return W.RSpec(embargo=c["h"])


def annual_refit(d) -> np.ndarray:
    """Первый торговый день каждого календарного года (ANC-Ly): одна переоценка в год."""
    u = np.unique(np.asarray(d, "datetime64[ns]"))
    y = u.astype("datetime64[Y]")
    return u[np.r_[True, y[1:] != y[:-1]]]


def sh(c, x, fill=0.0) -> np.ndarray:
    return A2.shifted(x, c["tk"], c["d"], fill=fill)


def anchor(c, core, ell, refit=None, mask=None, base=None) -> tuple:
    """Проход якоря: -> (ln F, RFit-ряд, core). `mask` — пул и вывод только на этих строках (остальные = `base`, по умолчанию core)."""
    core, ell = np.asarray(core, float), np.asarray(ell, float)
    m = np.ones(len(core), bool) if mask is None else mask
    rows = A2.anchor_rows(c["tk"][m], c["d"][m], c["tp"][m], c["y"][m], core[m], ell[m])
    lnf, snaps = A2.anchor_walk(rows, spec(c), refit)
    out = np.array(core if base is None else base, float)
    out[m] = lnf
    return out, pd.DataFrame([s.row() for s in snaps]), core


def hhi(c, parent_ln, core, ell, ref: str, pool_ln=None) -> tuple:
    rows = A2.anchor_rows(c["tk"], c["d"], c["tp"], c["y"], core, ell)
    lnf, snaps = AI.walk(rows, ref, pool_ln, spec(c))
    return lnf, pd.DataFrame([s.row() for s in snaps]), np.asarray(parent_ln, float)


def pool(a, b) -> tuple:
    return A2.pool(a, b), None, None


# ---------- h = 1: B0 (D1 над L) и LIN (C7 над HAR-J) ----------
def s1_h1(c, col: dict) -> dict:
    b, lin, f0 = col["lb0"], col["llin"], col["lf0"]
    pa = sh(c, lin - f0)                                                    # A_LIN со сдвигом −252, первые 252 сессии A = 1 (ln A = 0)
    return {"HH": lambda: anchor(c, b, lin - b), "HH½": lambda: pool(b, lin),
            "HHk": lambda: anchor(c, b, f0 - b), "HHk½": lambda: pool(b, f0),
            "HHp": lambda: anchor(c, b, f0 + pa - b), "HH½p": lambda: pool(b, f0 + pa)}


def s2_h1(c, col: dict, ser: dict, acc: str) -> dict:
    b, lin = col["lb0"], col["llin"]
    ref = "s1" if acc == "HH" else "half"
    return {"HHi": lambda: hhi(c, ser[acc], b, lin - b, ref, A2.pool(b, lin))}


def diag_h1(c, col: dict) -> dict:
    b = col["lb0"]
    return {"HHg": lambda: anchor(c, b, col["lgbm"] - b),
            "HH.2018": lambda: anchor(c, b, col["llin"] - b, mask=c["tp"] >= CUT_2018)}


# ---------- h = 5: B0 = ANC (C7), F⁰ = HAR-C, L = T3S2.R2 ----------
def s1_h5(c, col: dict) -> dict:
    f0, ll = col["lf0"], col["ll"]
    return {"ANC-L": lambda: anchor(c, f0, ll - f0), "ANC-Lp": lambda: anchor(c, f0, sh(c, ll - f0)),
            "ANC-Ly": lambda: anchor(c, f0, ll - f0, refit=annual_refit(c["d"])),
            "P5½": lambda: pool(f0, ll), "P5½p": lambda: pool(f0, sh(c, ll, f0))}


def diag_h5(c, col: dict) -> dict:
    return {"ANC-Lк": lambda: anchor(c, col["ll"], col["lf0"] - col["ll"])}


# ---------- h = 22: B0 = L, X = T2S2.K3, M = √(X·L) ----------
def s1_h22(c, col: dict) -> dict:
    lx, ll = col["lx"], col["ll"]
    xs = sh(c, lx, ll)                                                      # первые 252 сессии X := L
    return {"P22": lambda: anchor(c, ll, 0.5 * (lx - ll)), "P22p": lambda: anchor(c, ll, 0.5 * (xs - ll)),
            "M22": lambda: pool(lx, ll), "M22p": lambda: pool(xs, ll)}


def s2_h22(c, col: dict, ser: dict, acc: str) -> dict:
    p, f0 = ser[acc], col["lf0"]
    return {"HK22": lambda: anchor(c, p, f0 - p), "HK22p": lambda: anchor(c, p, sh(c, f0, p) - p)}


S1 = {1: s1_h1, 5: s1_h5, 22: s1_h22}
S2 = {1: s2_h1, 22: s2_h22}
DIAG = {1: diag_h1, 5: diag_h5}
# ступень -> (контроли R1 (е), порядок проверки правила карточки)
CTLS = {1: {"HH": ("HH½", "HHk", "HHp"), "HH½": ("HHk½", "HH½p"), "HHi": ()},
        5: {"ANC-L": ("ANC-Lp",), "ANC-Ly": ("ANC-Lp",), "P5½": ("P5½p",)},
        22: {"P22": ("M22", "P22p"), "M22": ("M22p",), "HK22": ("HK22p",)}}
# к2: столбец, блоки которого переставляются, и как собрать подменённый столбец (источник информации ступеней)
PERM = {1: ("llin", lambda col, p: col["lf0"] + p, lambda col: col["llin"] - col["lf0"]),            # ln A_LIN
        5: ("ll", lambda col, p: col["lf0"] + p, lambda col: col["ll"] - col["lf0"]),                # ln(L/F⁰)
        22: ("lx", lambda col, p: p, lambda col: col["lx"])}                                         # ln X
