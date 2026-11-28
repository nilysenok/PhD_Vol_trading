"""T3, цикл 9: контроль к2 (p по перестановкам), абляции AG и поправка мощности — части отчёта `report` (числа только из рядов)."""
from __future__ import annotations

import json
from statistics import NormalDist

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.t3 import post
from models_v2.gl3v.t3c3.report import CMP_HEAD, _f, _t, cmp_row
from models_v2.gl3v.t3c9 import feats, fit

YRS = range(2017, 2022)


def _rd(n):
    return pd.read_parquet(fit.OUT / f"{n}.parquet")


def ctrl_d1(step: str, cand42: pd.DataFrame):
    """(лаги, D1 реализаций, D1 кандидата на зерне 42): все реализации выровнены строго по строкам кандидата (`evalq.align`)."""
    c = fit.CTRL[step]
    meta = json.loads((fit.OUT / f"{c}.h22.s{fit.CTRL_SEED}.json").read_text())
    big = _rd(f"{c}.h22.s{fit.CTRL_SEED}")
    out = []
    for g in meta["lags"]:
        L = evalq.align({"c": cand42, "k": big[big["lag"] == g][["date", "ticker", "rv", "f"]]})
        out.append(float(evalq.d1(L, ["k"], years=YRS)["k"]))
    Lc = evalq.align({"c": cand42})
    return meta["lags"], out, float(evalq.d1(Lc, ["c"], years=YRS)["c"])


def p_ctrl(step: str, cand42: pd.DataFrame) -> tuple:
    """(k, p) контроля к2 ступени; p = (1 + k)/(n + 1), k — число реализаций с D1 не выше D1 кандидата."""
    _, d1k, d1c = ctrl_d1(step, cand42)
    return feats.p_perm(d1c, d1k)


def ctrl_block(step: str, cand42: pd.DataFrame) -> list:
    lg, d1k, d1c = ctrl_d1(step, cand42)
    k, p = feats.p_perm(d1c, d1k)
    rows = [["D1 кандидата, зерно 42", _f(d1c)], ["реализаций", len(d1k)], ["D1 реализаций: min / медиана / max", f"{_f(min(d1k))} / {_f(float(np.median(d1k)))} / {_f(max(d1k))}"],
            ["лаг 252 (первая реализация), D1", _f(d1k[0])], ["k (D1 реализации ≤ кандидата)", k], ["p по перестановкам = (1 + k)/(n + 1)", _f(p, 4)],
            ["(е) p < 0,10", "да" if p < 0.10 else "нет"]]
    return [f"Контроль к2 (механизм разрушен; каждая реализация переобучена на зерне 42; лаги {lg}):", ""] + _t(["показатель", "значение"], rows) + [""]


def power_line(m: dict) -> str:
    """SE = |Δ|/|z(1 − p)|, MDE = 2,12·SE (нормальное приближение `RAZBOR_8` разд. 2); при |z| < 0,05 — «≈ не оценивается»."""
    z = abs(NormalDist().inv_cdf(1 - min(max(m["dm_nw_p1"], 1e-9), 1 - 1e-9)))
    if z < 0.05:
        return f"Мощность после счёта: p ≈ 0,5, SE не восстанавливается (|z| = {z:.3f}); объявленный до счёта MDE ≈ 7–9 %."
    se = abs(m["gain_pct"]) / z
    return f"Мощность после счёта: SE ≈ {se:.1f} %, MDE ≈ {2.12 * se:.1f} % (по |Δ| = {abs(m['gain_pct']):.2f} %, p = {m['dm_nw_p1']:.3f}); объявлено до счёта: MDE ≈ 7–9 %."


def _parts(scope: str, col: str) -> dict:
    sfx = ".full" if scope == "full" else ""
    out = {}
    for s in fit.SEEDS:
        d = _rd(f"T3c9.AG{sfx}.h22.s{s}")
        out[s] = d[["date", "ticker", "rv"]].assign(f=d[col].to_numpy())
    return out


def ablation_ag(scope: str, base: dict, cand: dict) -> list:
    """Абляции AG (диагностика, не ворота): против T22 (обе части одной моделью на всё окно, `T3c6.T22`), дальний подотрезок отдельно, ближний отдельно."""
    t22 = {s: _rd(f"T3c6.T22.h22.s{s}") for s in fit.SEEDS}
    rows = []
    if scope == "dev":
        rows.append(cmp_row("AG против T22 (к-а: одна модель на всё окно, `T3c6.T22`)", post.compare(t22, cand, 22)))
        rows.append(cmp_row("T22 против NOES (справка цикла 6)", post.compare(base, t22, 22)))
    rows.append(cmp_row("FAR-only (только дальний подотрезок 6–22) против NOES", post.compare(base, _parts(scope, "ff"), 22) if scope == "dev" else _full_cmp(base, _parts(scope, "ff"))))
    rows.append(cmp_row("NEAR-only (только ближний подотрезок 1–5) против NOES", post.compare(base, _parts(scope, "fn"), 22) if scope == "dev" else _full_cmp(base, _parts(scope, "fn"))))
    return ["Абляции AG (диагностика, не ворота):", ""] + _t(CMP_HEAD, rows) + [""]


def _full_cmp(base, cand):
    from models_v2.gl3v.t3c3.report import cmp_years
    return cmp_years(base, cand, range(2017, 2026))
