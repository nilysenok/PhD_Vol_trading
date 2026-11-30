"""Р8-ABL, лист ABL-3: критерии устойчивости и решения по варианту абляции (карточка `ABL_CARD.md`, разд. 4; критерии 1–5 п. 11 блока Ж-324). Чистые функции на ln-рядах; реестра и диска здесь нет.

Критерий 1 — (42) (`t4c12.stat12.simp`: потеря М17 ≤ 0,5 % и верхняя граница 90 % ≤ 1,0 %). Критерий 2 — устойчивость: потеря М17 в каждом dev-году ≤ `YEAR_MAX`; потеря ≥ 14 из 17 бумаг не больше `TICK_MAX`.
Критерий 3 — кризис: потеря М17 за 01.02–30.04.2020 (dev; «историческая стресс-проверка (изученный период)») ≤ `CRISIS_MAX`; окно 01.02–31.03.2022 — справочно (full, вне окна выбора), в решение не входит.
Критерий 4 — реальное сокращение: атомов строго меньше, чем у базы (`ladder`). Критерий 5 — независимое воспроизведение: этим листом не выполняется, решение «кандидат» всегда с оговоркой «ждёт».
Дубли: центрированный по бумаге вклад варианта c = ln F_база − ln F_вариант; |corr| > `DUP` — пара вкладов дублирует друг друга (диагностика)."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4abl import ladder as LD
from models_v2.gl3v.t4c12 import stat12 as S

YEAR_MAX, TICK_MAX, TICK_MIN_OK, CRISIS_MAX, DUP = 1.0, 2.0, 14, 1.0, 0.95
CRISES = {"2020-02…04": ("2020-02-01", "2020-04-30", True), "2022-02…03": ("2022-02-01", "2022-03-31", False)}  # (с, по, входит в решение)
NEED, CAND, ROBUST_FAIL, SIG_FAIL = "необходима", "кандидат на исключение", "не принято: устойчивость", "не принято: значимость"


def q_of(y, lnf) -> np.ndarray:
    return S.qlike(y, lnf)


def m17_masked(tk, q, mask) -> float:
    """М17 по строкам маски: среднее по бумагам средней потери бумаги; бумаги без строк в маске не входят."""
    tk, q = np.asarray(tk)[mask], np.asarray(q)[mask]
    if len(tk) == 0:
        return float("nan")
    n = np.bincount(tk)
    ok = n > 0
    return float((np.bincount(tk, q)[ok] / n[ok]).mean())


def loss_pct(tk, qb, qv, mask=None) -> float:
    m = np.ones(len(tk), bool) if mask is None else mask
    return 100.0 * (m17_masked(tk, qv, m) / m17_masked(tk, qb, m) - 1.0)


def years_loss(fr: dict, qb, qv) -> dict:
    yr = np.asarray(fr["d"], "datetime64[ns]").astype("datetime64[Y]").astype(int) + 1970
    return {int(y): loss_pct(fr["tk"], qb, qv, yr == y) for y in sorted(set(yr.tolist()))}


def tickers_loss(fr: dict, qb, qv) -> np.ndarray:
    tk = np.asarray(fr["tk"])
    n = np.bincount(tk)
    return 100.0 * ((np.bincount(tk, qv) / n) / (np.bincount(tk, qb) / n) - 1.0)


def crisis_loss(fr: dict, qb, qv, lo: str, hi: str) -> float:
    d = np.asarray(fr["d"], "datetime64[ns]")
    m = (d >= np.datetime64(lo)) & (d <= np.datetime64(hi))
    return loss_pct(fr["tk"], qb, qv, m) if m.any() else float("nan")


def robust(fr: dict, ln_base, ln_var, scope: str = "dev") -> dict:
    """Критерии 2 и 3 по варианту; `ok` — по решающим показателям (годы dev, бумаги, кризис 2020); справочное окно 2022 печатается."""
    qb, qv = q_of(fr["y"], ln_base), q_of(fr["y"], ln_var)
    yl, tl = years_loss(fr, qb, qv), tickers_loss(fr, qb, qv)
    cr = {k: crisis_loss(fr, qb, qv, lo, hi) for k, (lo, hi, _) in CRISES.items()}
    dec = {k: v for k, v in cr.items() if CRISES[k][2] and not np.isnan(v)}
    ok_y = all(v <= YEAR_MAX for v in yl.values())
    ok_t = int((tl <= TICK_MAX).sum()) >= TICK_MIN_OK
    ok_c = all(v <= CRISIS_MAX for v in dec.values())
    return dict(years=yl, worst_year=max(yl.values()), tickers=[float(x) for x in tl], n_tick_ok=int((tl <= TICK_MAX).sum()), worst_tick=float(tl.max()), crisis=cr,
                ok_years=ok_y, ok_tickers=ok_t, ok_crisis=ok_c, ok=bool(ok_y and ok_t and ok_c))


def decide(simp_pass: bool, rob_ok: bool, fewer: bool) -> str:
    """Решение по dev: (42) не пройден — компонента необходима; пройден, но устойчивость нарушена — не принято; иначе кандидат (значимость и воспроизведение — следующие шаги)."""
    if not simp_pass:
        return NEED
    if not (rob_ok and fewer):
        return ROBUST_FAIL
    return CAND


def final_decision(dev_class: str, sig_ok: bool | None) -> str:
    """Итог после проверки значимости (ворота «не в ущерб статистическому превосходству», (131)): кандидат с ухудшением статуса — не принято."""
    if dev_class == CAND and sig_ok is False:
        return SIG_FAIL
    return dev_class


def contributions(fr: dict, ln_base, lns: dict) -> dict:
    """Центрированный по бумаге вклад c = ln F_база − ln F_вариант."""
    tk = np.asarray(fr["tk"])
    n = np.bincount(tk)
    out = {}
    for k, v in lns.items():
        c = np.asarray(ln_base, float) - np.asarray(v, float)
        out[k] = c - (np.bincount(tk, c) / n)[tk]
    return out


def dup_pairs(contr: dict, thr: float = DUP) -> list:
    """Пары вариантов с |corr| вкладов > thr: [(a, b, corr)]; константные вклады (sd < 1e-12) не входят."""
    ks = [k for k, c in contr.items() if np.nanstd(c) > 1e-12 and not np.isnan(c).all()]
    out = []
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            x, y = contr[a], contr[b]
            ok = ~(np.isnan(x) | np.isnan(y))
            r = float(np.corrcoef(x[ok], y[ok])[0, 1])
            if abs(r) > thr:
                out.append((a, b, r))
    return out


def input_corr(X, names, tk, thr: float = 0.9) -> list:
    """Дубли входов: пары признаков с |corr| > thr по строкам, центрированным по бумаге (цели не используются): [(a, b, corr)]."""
    X, tk = np.asarray(X, float), np.asarray(tk)
    n = np.bincount(tk)
    Xc = np.column_stack([np.nan_to_num(X[:, j] - (np.bincount(tk, np.nan_to_num(X[:, j])) / n)[tk]) for j in range(X.shape[1])])
    out = []
    for i in range(X.shape[1]):
        for j in range(i + 1, X.shape[1]):
            r = float(np.corrcoef(Xc[:, i], Xc[:, j])[0, 1])
            if abs(r) > thr:
                out.append((names[i], names[j], r))
    return out


def judge_variant(h: int, vid: str, fr: dict, ln_base, ln_var, key, n_dropped: int = 0) -> dict:
    """Строка решения варианта: (42), устойчивость, сложность, класс по dev."""
    s = S.simp(key, h, ln_base, ln_var)
    r = robust(fr, ln_base, ln_var)
    cb, cv = LD.complexity(h, "BASE"), LD.complexity(h, vid, n_dropped)
    fewer = cv["n_atoms"] < cb["n_atoms"] or cv.get("n_inputs", 0) < cb.get("n_inputs", 0)
    return dict(simp=s, rob=r, cx=cv, cx_base=cb, fewer=bool(fewer), dev_class=decide(bool(s["pass"]), r["ok"], bool(fewer)))
