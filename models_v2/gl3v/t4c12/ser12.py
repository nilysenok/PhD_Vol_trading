"""Р7-C12, K12-1: ряды ступеней, контролей и упрощений цикла 12 на кадре `kadr12.frame` (формулы карточки `C12_CARD.md`, разд. 3). Чистые функции на ln-рядах кадра; реестра и диска здесь нет.

h1 (деревья над HH½, `walk12.walk_g`, переоценка 1 января, R с эмбарго h = 1): HGT — 13 признаков HG + ℓ5; HGTp — ℓ5 сдвинут на 252 сессии бумаги без переноса (`stupeni.shifted`, не `np.roll`; первые 252 — NaN);
HGTL — ℓ5 → PIT-среднее ℓ5 бумаги за 252 прошлые строки (строки < d, минимум 60, иначе NaN); HGTMb — 6 монотонных признаков + ℓ5; HGMb — 6 монотонных без ℓ5; C1k (к1) — ℓ5 ≡ 0; HGr — только 13 признаков
(должен равняться B0 = HG побитно: вложение 1). Знаки монотонности объявлены до счёта по экономике, не по данным (`MONO`): падение цены (rn1, rn5, rn22) → −1, объём (vol22, vol250) и доля отрицательной полудисперсии
(neg_sh) → +1, ℓ5 без ограничения.
h5: F5s = ⅔(½ ln F⁰ + ½ ln L[S4.S1]) + ⅓ ln HH½(d) (`ST.f5c` от P5½s); F5r — то же с L[R2] (тождество с F5c).
h22: HS22s = ⅔(½ ln X[Kc] + ½ ln L[F3]) + ⅓ ln P5½(d); HS22ss — P5½(d) → P5½s(d); HS22r — X[K3] вместо Kc (тождество с HS22)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c10 import feat10 as FE
from models_v2.gl3v.t4c12 import walk12 as WK
from models_v2.gl3v.t4c9 import perm9 as P9, stupeni as ST

SHIFT, MINP = 252, 60
MONO = {"rn1": -1, "rn5": -1, "rn22": -1, "vol22": 1, "vol250": 1, "neg_sh": 1}
MB = list(MONO)


def shift_l5(fr: dict, l5=None) -> np.ndarray:
    """ℓ5, сдвинутый на 252 сессии бумаги без переноса (первые 252 строки бумаги — NaN)."""
    return ST.shifted(fr["l5"] if l5 is None else l5, fr["tk"], fr["d"], SHIFT, fill=np.nan)


def past_mean(x, tk, d, win: int = SHIFT, minp: int = MINP) -> np.ndarray:
    """PIT-среднее по `win` прошлым строкам бумаги (строки строго раньше d), не меньше `minp`, иначе NaN. y не используется."""
    x, out = np.asarray(x, float), np.full(len(x), np.nan)
    for i in ST.order_of(tk, d):
        out[i] = pd.Series(x[i]).shift(1).rolling(win, min_periods=minp).mean().to_numpy()
    return out


def x_cols(fr: dict, names) -> np.ndarray:
    return fr["x13"][:, [FE.HG_COLS.index(c) for c in names]]


def years_of(fr: dict) -> range:
    return range(2017, int(fr["key"]["date"].max().year) + 1)


def walk(fr: dict, X, mono=None) -> tuple:
    """Деревья над HH½ (init_score = ln HH½) на матрице X; mono — знаки `monotone_constraints` по столбцам (None — без ограничений)."""
    p = WK.GBM_P if mono is None else WK.GBM_P | {"monotone_constraints": list(mono)}
    return WK.walk_g(fr["d"], fr["tp"], fr["tk"], fr["y"], fr["b0"], X, fr["h"], years_of(fr), p)


def hgt(fr: dict, l5=None) -> tuple:
    """HGT: 13 признаков HG + ℓ5 (последний столбец); `l5` — подменённый вход (контроли, к2)."""
    return walk(fr, np.column_stack([fr["x13"], fr["l5"] if l5 is None else l5]))


def h1_series(fr: dict, want=("HGT", "HGTp", "HGTL", "HGTMb", "HGMb", "C1k", "HGr")) -> tuple:
    """-> ({имя: ln F}, {имя: [снимки годов]}); B0 = HG и HH½, F2f, K берутся из кадра."""
    ser, snaps = {"B0": fr.get("hg"), "HH½": fr["b0"], "F2f": fr["f2f"]}, {}
    mb = [MONO[c] for c in MB]
    jobs = {"HGT": lambda: hgt(fr), "HGTp": lambda: hgt(fr, shift_l5(fr)), "HGTL": lambda: hgt(fr, past_mean(fr["l5"], fr["tk"], fr["d"])),
            "HGTMb": lambda: walk(fr, np.column_stack([x_cols(fr, MB), fr["l5"]]), mb + [0]), "HGMb": lambda: walk(fr, x_cols(fr, MB), mb),
            "C1k": lambda: hgt(fr, np.zeros(len(fr["l5"]))), "HGr": lambda: walk(fr, fr["x13"])}
    for nm in want:
        ser[nm], snaps[nm] = jobs[nm]()
    return ser, snaps


def h5_series(fr: dict) -> dict:
    """B0 = F5c; F5s (L = S4.S1); F5r (L = R2: тождество с F5c до 1e-12)."""
    p5s = 0.5 * fr["f0"] + 0.5 * fr["l4"]
    return {"B0": fr["b0"], "P5½": fr["p5"], "F5s": ST.f5c(p5s, fr["hh"]), "F5r": ST.f5c(0.5 * fr["f0"] + 0.5 * fr["lr2"], fr["hh"])}


def h22_series(fr: dict) -> dict:
    """B0 = HS22; HS22s (X = Kc); HS22ss (и P5½s(d)); HS22r (X = K3: тождество с HS22 до 1e-12)."""
    m = lambda x: 0.5 * x + 0.5 * fr["lf3"]  # noqa: E731
    return {"B0": fr["b0"], "M22": fr["m22"], "HS22s": (2.0 * m(fr["xkc"]) + fr["p5"]) / 3.0, "HS22ss": (2.0 * m(fr["xkc"]) + fr["p5s"]) / 3.0, "HS22r": (2.0 * m(fr["xk3"]) + fr["p5"]) / 3.0}


def perm_l5(fr: dict, seed: int) -> np.ndarray:
    """к2: ℓ5, переставленный блоками по 22 сессии внутри бумаги (`perm9.perm_block`, seed бумаги = [seed, номер бумаги], без `np.roll`)."""
    return P9.perm_block(fr["l5"], fr["tk"], seed)
