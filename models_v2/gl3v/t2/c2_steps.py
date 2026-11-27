"""Шаг скользящего контроля T2 цикла 2: отбор/сжатие признаков (PIT), монотонность, регуляризация, цель, поправка уровня.

Всё — поверх `steps` цикла 1 (fit_es / fit_n / predict без изменений). Разбиение только `p1`: обучение блока Y−1 — пары
t⁺ ≤ 31.12.(Y−2), валидация Y−1 — пары t⁺ ≤ 31.12.(Y−1), без дообучения. Отбор признаков на шаге Y использует только блоки
ctx.blocks(Y) (модели блока b видят пары t⁺ ≤ 31.12.(b−1), валидация блока — ранняя остановка); колонки, PCA и стандартизация
считаются по обучающим парам блока, к остальным строкам применяются.
"""
from __future__ import annotations

import functools
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t2 import core, level, steps
from models_v2.gl3v.t2.c2_spec import MONO_NAMES, R1_OVER, R2_HP, Spec2
from models_v2.gl3v.t2.spec import H0

OWN = set(data.OWN_FEATURES) | {"rv_w0", "rv_m0"}
_SEL: dict = {}


@functools.lru_cache(maxsize=None)
def c2_code_sha() -> str:
    """sha кода цикла 2 (модули c2_* и steps цикла 1), взятый один раз при старте процесса."""
    h = hashlib.sha256(steps.code_sha().encode())
    for n in ("c2_spec", "c2_steps", "c2_chain"):  # отчёт c2_report на ряды не влияет
        h.update(n.encode() + (Path(__file__).parent / f"{n}.py").read_bytes())
    return h.hexdigest()


def groups(ctx) -> tuple:
    """(индексы собственных столбцов, индексы внешних); в контексте на 8 входах внешних нет."""
    own = [i for i, c in enumerate(ctx.cols) if ctx.cols8 or c in OWN]
    ext = [i for i in range(len(ctx.cols)) if i not in set(own)]
    return own, ext


def hp_of(sp: Spec2, h: int) -> dict:
    if sp.hp == "json":
        return steps.hp_json(h)
    if sp.hp == "h0":
        return dict(H0)
    if sp.hp == "r1":
        return {**steps.hp_json(h), **R1_OVER}
    if sp.hp == "r2":
        return dict(R2_HP)
    raise ValueError(sp.hp)


def cap_of(sp: Spec2, h: int) -> int:
    return steps.json_cap(h) if sp.trees == "es_json" else steps.CAP


def select_k(ctx, sp: Spec2, y_eff: int, seed: int) -> list:
    """Индексы: собственные + top-k внешних по суммарному нормированному gain моделей блоков ctx.blocks(y_eff) (подгонка на всех столбцах;
    y_eff ≤ 2016 → блок 2016 сам). Кэш в процессе."""
    key = (ctx.key, sp.target, sp.hp, sp.trees, sp.k, y_eff, seed)
    if key not in _SEL:
        t, valid = ctx.target(sp.target)
        hp, cap = hp_of(sp, ctx.h), cap_of(sp, ctx.h)
        g = np.zeros(ctx.X.shape[1])
        for b in ctx.blocks(max(y_eff, 2017)):
            tr, va = ctx.block(b, valid)
            m, _, _ = steps.fit_es(ctx.X, t, tr, va, hp, seed, cap)
            s = m.get_booster().get_score(importance_type="gain")
            tot = sum(s.values()) or 1.0
            for f, v in s.items():
                g[int(f[1:])] += v / tot
        own, ext = groups(ctx)
        top = [i for i in sorted(ext, key=lambda i: (-g[i], i))[:sp.k] if g[i] > 0]
        _SEL[key] = sorted(own + top)
    return _SEL[key]


def pca_design(X: np.ndarray, own: list, ext: list, tr: np.ndarray, k: int) -> np.ndarray:
    """Собственные столбцы + первые k главных компонент внешних: NaN → медиана, стандартизация и SVD — по обучающим парам tr."""
    E = X[:, ext].astype(np.float64)
    med = np.nanmedian(E[tr], axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    E = np.where(np.isnan(E), med, E)
    mu, sd = E[tr].mean(axis=0), E[tr].std(axis=0)
    # столбец, почти постоянный на обучающих парах (sd < 1e-8), вне обучения давал бы z ~ 1e10+: масштаб 1, обрезка ±10 sd (по обучению)
    Z = np.clip((E - mu) / np.where(sd < 1e-8, 1.0, sd), -10.0, 10.0)
    _, _, vt = np.linalg.svd(Z[tr], full_matrices=False)
    return np.hstack([X[:, own], (Z @ vt[:k].T).astype(np.float32)])


def design(ctx, sp: Spec2, tr, y_eff: int, seed: int, idx=None):
    """(матрица, имена столбцов, индексы или None для PCA). idx задан (K-b) — столбцы фиксированы."""
    own, ext = groups(ctx)
    if idx is None:
        if sp.fsel == "all" or ctx.cols8:
            idx = list(range(len(ctx.cols)))
        elif sp.fsel == "own":
            idx = own
        elif sp.fsel == "k":
            idx = select_k(ctx, sp, y_eff, seed)
        elif sp.fsel == "pc":
            names = [ctx.cols[i] for i in own] + [f"pc{j + 1}" for j in range(sp.k)]
            return pca_design(ctx.X, own, ext, tr, sp.k), names, None
        else:
            raise ValueError(sp.fsel)
    X = ctx.X if idx == list(range(ctx.X.shape[1])) else ctx.X[:, idx]
    return X, [ctx.cols[i] for i in idx], list(idx)


def mono_vec(names: list) -> tuple:
    return tuple(1 if n in MONO_NAMES else 0 for n in names)


def _hp(sp: Spec2, h: int, names: list) -> dict:
    hp = hp_of(sp, h)
    return {**hp, "monotone_constraints": mono_vec(names)} if sp.mono else hp


def fit_block(ctx, sp: Spec2, b: int, y_eff: int, seed: int):
    """Подгонка с ранней остановкой на блоке b; y_eff — год, по которому отбираются признаки."""
    t, valid = ctx.target(sp.target)
    tr, va = ctx.block(b, valid)
    Xs, names, idx = design(ctx, sp, tr, y_eff, seed)
    m, n, _ = steps.fit_es(Xs, t, tr, va, _hp(sp, ctx.h, names), seed, cap_of(sp, ctx.h))
    return m, n, Xs, names, idx, tr, va


def step2(ctx, sp: Spec2, Y: int, seed: int) -> dict:
    """Один шаг Y: F0 на строках года Y; блок Y−1, отбор по блокам Y−K…Y−1."""
    t, valid = ctx.target(sp.target)
    te = ctx.test(Y, valid if sp.target == "rel" else np.ones(ctx.n, dtype=bool))
    m, n, Xs, names, idx, _, _ = fit_block(ctx, sp, Y - 1, Y, seed)
    return {"idx": te, "F0": ctx.back(sp.target, steps.predict(m, Xs, te, n), te), "n": n, "cols": idx, "names": names}


def step_fixed(ctx, sp: Spec2, Y: int, seed: int, n: int, idx) -> np.ndarray:
    """K-b: число деревьев и столбцы заданы (из несдвинутого прогона), ES не запускается."""
    t, valid = ctx.target(sp.target)
    te = ctx.test(Y, valid if sp.target == "rel" else np.ones(ctx.n, dtype=bool))
    tr, _ = ctx.block(Y - 1, valid)
    Xs, names, _ = design(ctx, sp, tr, Y, seed, idx)
    m = steps.fit_n(Xs, t, tr, _hp(sp, ctx.h, names), seed, n)
    return ctx.back(sp.target, steps.predict(m, Xs, te, n), te)


def run_config2(ctx, sp: Spec2, seed: int, years=None) -> tuple:
    """(ряд (date, ticker, step, y, F0, F, trees, seed), info по шагам: n, столбцы)."""
    fr, info = [], {}
    for Y in (years or core.YEARS):
        r = step2(ctx, sp, Y, seed)
        i = r["idx"]
        fr.append(pd.DataFrame({"date": ctx.date[i], "ticker": ctx.ticker[i], "step": Y, "y": ctx.y[i], "F0": r["F0"], "F": r["F0"],
                                "trees": r["n"], "seed": seed}))
        info[Y] = {"n": r["n"], "cols": r["cols"], "names": r["names"]}
    return pd.concat(fr, ignore_index=True), info


def block_f0(ctx, sp: Spec2, Y: int, seed: int) -> list:
    """По блокам b = Y−K…Y−1: (F0 на валидации блока, RV шкалы О); отбор признаков блока b — как на шаге b (по ctx.blocks(b))."""
    out = []
    for b in ctx.blocks(Y):
        m, n, Xs, _, _, _, va = fit_block(ctx, sp, b, b, seed)
        f0 = ctx.back(sp.target, steps.predict(m, Xs, va, n), va)
        ok = ctx.y[va] > 0
        out.append((f0[ok], ctx.y[va][ok]))
    return out


def apply_levels(ctx, sp: Spec2, seed: int, raw: pd.DataFrame, levels: tuple, years=core.YEARS) -> dict:
    """{уровень: ряд} — F = factor_Y·F0, множители по блокам до Y−1; блоки считаются один раз на шаг."""
    outs = {lv: raw.copy() for lv in levels}
    for df in outs.values():
        df["factor"] = 1.0
    for Y in years:
        bl = block_f0(ctx, sp, Y, seed)
        mask = raw["step"] == Y
        for lv, df in outs.items():
            k = level.factor(lv, bl)
            df.loc[mask, "factor"] = k
            df.loc[mask, "F"] = df.loc[mask, "F0"] * k
    return outs
