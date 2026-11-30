"""Р8-ABL, лист ABL-2: ряды ln F вариантов абляции на кадре `frames.frame` (формулы карточки `ABL_CARD.md`, разд. 2). Чистые функции; реестра и диска здесь нет.

h1: деревья — `t4c12.ser12.walk` (годовая переоценка 1 января по закрытым парам t⁺ < 1.1.Y, R с эмбарго h, правило 2 из 3, ничья — меньше деревьев) над опорой варианта: вход ℓ5 = ln P5½ − ln опора считается
относительно ТОЙ ЖЕ опоры, что и init_score; выключенный вход — столбец удалён (не обнулён). BASE ≡ HGT цикла 12 (побитно), T0 ≡ HH½, L0 ≡ HG (побитно) — вложение, проверяется `calc`.
h5, h22: формулы без параметров; выключение компоненты сохраняет веса ветвей и перенормирует только внутреннюю смесь (⅔ P + ⅓ HH: убрать F⁰ — P := L; убрать HH½ — F := P).
Строки без значения компоненты (4 строки full: нет HH½ у h5, нет P5½s у h22) берут значение базы — вариант там равен базе (Д4: это не подстановка константы, а строка вне проверяемого эффекта; число строк печатается)."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4abl import ladder as LD
from models_v2.gl3v.t4c12 import ser12 as SE
from models_v2.gl3v.t4c9 import stupeni as ST


def anchors(fr: dict) -> dict:
    """Опоры h1: hh — HH½ (как в HGT), B — ln B0, N — ln LIN, L — ½ ln L + ½ ln LIN (слои D1 сняты), J — HAR-J FINAL + КЛ1."""
    return {"hh": fr["b0"], "B": fr["lb0"], "N": fr["llin"], "L": 0.5 * fr["f2f"] + 0.5 * fr["llin"], "J": fr["lk"]}


def h1_tree(fr: dict, anchor: str, drop, ell5: bool) -> tuple:
    """Деревья над опорой `anchor` без признаков `drop`; ℓ5 (если есть) — ln P5½ − ln опора. -> (ln F, снимки годов)."""
    off = anchors(fr)[anchor]
    cols = [c for c in LD.HG_COLS if c not in set(drop)]
    X = SE.x_cols(fr, cols) if cols else np.zeros((len(off), 0))
    if ell5:
        X = np.column_stack([X, fr["p5"] - off])
    if X.shape[1] == 0:
        return off.copy(), []
    return SE.walk(dict(fr, b0=off), X)


def h1_variant(fr: dict, vid: str, joint_drop: tuple = ()) -> tuple:
    v = LD.VARIANTS[1][vid]
    if not v["trees"]:
        return anchors(fr)[v["anchor"]].copy(), []
    drop = joint_drop if v["drop"] is None else v["drop"]
    return h1_tree(fr, v["anchor"], drop, v["ell5"])


def _fill(x, base):
    x = np.asarray(x, float)
    return np.where(np.isnan(x), base, x)


def h5_variant(fr: dict, vid: str) -> np.ndarray:
    f0, l4, hh = fr["f0"], fr["l4"], fr["hh"]
    p5s = 0.5 * f0 + 0.5 * l4
    alt = {"HH_B": fr["h1_lb0"], "HH_N": fr["h1_llin"], "HH_D": 0.5 * fr["h1_f2f"] + 0.5 * fr["h1_llin"], "HH_J": fr["h1_lk"]}
    if vid == "BASE":
        return ST.f5c(p5s, hh)
    if vid == "X_HH":
        return p5s.copy()
    if vid == "X_F0":
        return ST.f5c(l4, hh)
    if vid == "X_L":
        return ST.f5c(f0, hh)
    if vid == "KL_F0":
        return ST.f5c(0.5 * fr["f0raw"] + 0.5 * l4, hh)
    if vid == "KL_L":
        return ST.f5c(0.5 * f0 + 0.5 * fr["l4raw"], hh)
    if vid in alt:
        return ST.f5c(p5s, _fill(alt[vid], hh))
    raise KeyError(vid)


def h22_variant(fr: dict, vid: str) -> np.ndarray:
    xk, lf3, m22 = fr["xkc"], fr["lf3"], 0.5 * fr["xkc"] + 0.5 * fr["lf3"]
    base_p = fr["p5s"]
    p = {"BASE": base_p, "P_F0": _fill(fr["f0"], base_p), "P_L": _fill(fr["l4"], base_p),
         "KL_F0": _fill(0.5 * fr["f0raw"] + 0.5 * fr["l4"], base_p), "KL_L": _fill(0.5 * fr["f0"] + 0.5 * fr["l4raw"], base_p)}
    if vid in p:
        return (2.0 * m22 + p[vid]) / 3.0
    if vid == "X_P5":
        return m22.copy()
    if vid == "X_X":
        return (2.0 * lf3 + base_p) / 3.0
    if vid == "X_L":
        return (2.0 * xk + base_p) / 3.0
    raise KeyError(vid)


def variant(fr: dict, h: int, vid: str, joint_drop: tuple = ()) -> tuple:
    """-> (ln F, снимки годов деревьев)."""
    if h == 1:
        return h1_variant(fr, vid, joint_drop)
    return (h5_variant(fr, vid) if h == 5 else h22_variant(fr, vid)), []
