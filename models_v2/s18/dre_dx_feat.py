"""DRe, раздел DX (Ж-304; `docs/zadaniya/2026-11-21_dre_razbor_blok.md`): признаки T4, известные в момент выпуска d, — чистые функции на массивах, без чтения файлов.
Статус: разведочный разбор по сохранённым рядам, на изученной истории, выбор после просмотра. Ничего не обучает, реальную RV t⁺ в признаках не использует:
в признаках — только величины, известные к закрытию сессии d (RV сессий ≤ d, прогнозы дня d, потери закрытых пар t⁺ ≤ d, пороги по датам < d).
Объявленный список (ничего сверх): a знак поправки; b терциль |a| (расширяющееся окно); c1 согласие знаков a и b, c2 терциль |a − b|; d |z̃_d| ≥ 2; e знак ln(W9_d/RV_d);
f терциль RV_d; g знак суммы d_t по последним 20 закрытым парам; h день после неторгового разрыва.
Публичное API:
- `ztilde(d, tp, x) -> z`: z̃_d = clip((x_d − mean_T x)/sd_T x, ±4) по месяцу переоценки (T — закрытые пары t⁺ ≤ D вне маски, включение ≥ 630), как `wdr_walk.month`; вне активных месяцев — NaN.
- `features(A) -> dict`: A = d, tp (datetime64[ns]), rv, F0, Fe, Fr, x; результат — метки признаков `lab[имя]` (np.array из str) и служебные ряды."""
from __future__ import annotations

import numpy as np

MIN_POOL, ZCLIP, MINH, WIN, ZED = 630, 4.0, 60, 20, 2.0
FEATURES = ("a", "b", "c1", "c2", "d", "e", "f", "g", "h")
TER = ("низ", "сред", "верх")
LABELS = {
    "a": ("повышение (a>0)", "снижение (a<0)", "неактивно (a=0)"),
    "b": ("|a| низ", "|a| сред", "|a| верх", "неактивно (a=0)", "мало истории"),
    "c1": ("оба вверх", "оба вниз", "разные знаки", "один неактивен", "оба неактивны"),
    "c2": ("|a−b| низ", "|a−b| сред", "|a−b| верх", "оба неактивны", "мало истории"),
    "d": ("|z̃|≥2", "|z̃|<2", "нет z̃"),
    "e": ("W9 > RV_d", "W9 < RV_d", "нет RV_d"),
    "f": ("RV_d низ", "RV_d сред", "RV_d верх", "мало истории", "нет RV_d"),
    "g": ("сумма d>0", "сумма d<0", "сумма d=0", "мало пар"),
    "h": ("после разрыва", "без разрыва", "первая дата"),
}


def qlike(rv, F):
    r = np.asarray(rv, float) / np.asarray(F, float)
    return r - np.log(r) - 1.0


def month_starts(d) -> np.ndarray:
    ym = d.astype("datetime64[M]").astype(np.int64)
    return np.flatnonzero(np.r_[True, ym[1:] != ym[:-1]])


def ztilde(d, tp, x) -> np.ndarray:
    n, z = len(d), np.full(len(d), np.nan)
    ok = np.isfinite(x)
    st = month_starts(d)
    for a, b in zip(st, list(st[1:]) + [n]):
        P = np.arange(int(np.searchsorted(tp, d[a], side="right")))      # закрытые пары: t⁺ ≤ D (t⁺ возрастает)
        if len(P) < MIN_POOL:
            continue
        T = P[ok[P]]
        mu, sd = float(x[T].mean()), float(x[T].std(ddof=1))
        if sd > 0:
            z[a:b] = np.where(ok[a:b], np.clip((x[a:b] - mu) / sd, -ZCLIP, ZCLIP), np.nan)
        else:
            z[a:b] = np.where(ok[a:b], 0.0, np.nan)
    return z


def _ter(v, hist: np.ndarray, pre: str, short: str) -> str:
    """Терциль значения v по порогам из hist (даты строго до d) с префиксом pre, иначе метка short."""
    if len(hist) < MINH:
        return short
    q1, q2 = np.quantile(hist, [1 / 3, 2 / 3])
    return pre + (TER[0] if v <= q1 else (TER[1] if v <= q2 else TER[2]))


def _sgn(v: float) -> int:
    return int(v > 0) - int(v < 0)


def features(A: dict) -> dict:  # xtask: длинная — девять независимых признаков одним проходом по датам, один расширяющийся срез на дату
    d, tp, rv = A["d"], A["tp"], np.asarray(A["rv"], float)
    n = len(d)
    F0, Fe, Fr = (np.asarray(A[k], float) for k in ("F0", "Fe", "Fr"))
    a, b = np.log(Fe / F0), np.log(Fr / F0)
    sa, sb = np.sign(Fe - F0).astype(int), np.sign(Fr - F0).astype(int)
    z = ztilde(d, tp, np.asarray(A["x"], float))
    L0, Le = qlike(rv, F0), qlike(rv, Fe)          # потери пары i известны с t⁺_i; ниже используются только пары с t⁺ ≤ d
    dd = L0 - Le
    kk = np.searchsorted(tp, d, side="left")        # позиции t⁺ = d (RV сессии d) и t⁺ < d
    rvd = np.full(n, np.nan)
    for i in range(n):
        k = int(kk[i])
        if k < i and k < n and tp[k] == d[i]:
            rvd[i] = rv[k]
    lab = {f: np.empty(n, object) for f in FEATURES}
    va, vab = np.where(sa != 0, np.abs(a), np.nan), np.where((sa != 0) | (sb != 0), np.abs(a - b), np.nan)
    closed = np.searchsorted(tp, d, side="right")
    gap = np.r_[np.nan, np.diff(d.astype("datetime64[D]").astype(np.int64))]
    for i in range(n):
        lab["a"][i] = LABELS["a"][0] if sa[i] > 0 else (LABELS["a"][1] if sa[i] < 0 else LABELS["a"][2])
        if sa[i] == 0:
            lab["b"][i] = LABELS["b"][3]
        else:
            h = va[:i]
            lab["b"][i] = _ter(abs(a[i]), h[np.isfinite(h)], "|a| ", LABELS["b"][4])
        if sa[i] == 0 and sb[i] == 0:
            lab["c1"][i] = LABELS["c1"][4]
        elif sa[i] == 0 or sb[i] == 0:
            lab["c1"][i] = LABELS["c1"][3]
        else:
            lab["c1"][i] = LABELS["c1"][2] if sa[i] != sb[i] else (LABELS["c1"][0] if sa[i] > 0 else LABELS["c1"][1])
        if sa[i] == 0 and sb[i] == 0:
            lab["c2"][i] = LABELS["c2"][3]
        else:
            h = vab[:i]
            lab["c2"][i] = _ter(abs(a[i] - b[i]), h[np.isfinite(h)], "|a−b| ", LABELS["c2"][4])
        lab["d"][i] = LABELS["d"][2] if not np.isfinite(z[i]) else (LABELS["d"][0] if abs(z[i]) >= ZED else LABELS["d"][1])
        if not np.isfinite(rvd[i]):
            lab["e"][i], lab["f"][i] = LABELS["e"][2], LABELS["f"][4]
        else:
            lab["e"][i] = LABELS["e"][0] if F0[i] > rvd[i] else LABELS["e"][1]
            lab["f"][i] = _ter(rvd[i], rv[: int(kk[i])], "RV_d ", LABELS["f"][3])
        c = int(closed[i])
        s = float(dd[c - WIN:c].sum()) if c >= WIN else np.nan
        lab["g"][i] = LABELS["g"][3] if not np.isfinite(s) else (LABELS["g"][0] if s > 0 else (LABELS["g"][1] if s < 0 else LABELS["g"][2]))
        lab["h"][i] = LABELS["h"][2] if not np.isfinite(gap[i]) else (LABELS["h"][0] if gap[i] > 1 else LABELS["h"][1])
    return dict(lab=lab, a=a, b=b, z=z, rvd=rvd, sa=sa, sb=sb)
