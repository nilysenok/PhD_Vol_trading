"""Ряды ступеней XL1…XL6 лестницы XG5 (XGBoost h = 5): обучение якоря — `t2s5.calc.fit_anchor` (блок ES — год A−1 по t⁺, обучение t⁺ ≤ 31.12.(A−2); без ES — все закрытые пары t⁺ ≤ 31.12.(A−1); № 99, № 228).
Новое здесь только выбор входов по именам (карточка разд. 2: фиксированные входы, не по важности) и запись рядов в `data/regen/gl3v/LEST/XG5/` (готовый ряд не перезаписывается, № 214).
Ряд пишется только после регистрации обеих пар (К0, К1) шага (№ 164, № 174). Выборка 2026 не открывается: годы теста ≤ 2025 (`check_years`), якоря ≤ 2025.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2 import steps as T2
from models_v2.gl3v.t2s5 import calc as xc

from . import spec as S

REG = reestr.REESTR  # путь реестра; тесты подменяют (№ 226 а)


def check_years(years) -> None:
    if any(int(y) > S.LAST_YEAR or int(y) < S.DEV_YEARS[0] for y in years):
        raise ValueError(f"годы {sorted(years)}: допустимо {S.DEV_YEARS[0]}–{S.LAST_YEAR} (выборка 2026 не открывается)")


def cfg_of(step: S.Step) -> xc.Cfg:
    return xc.Cfg(S.H, "+".join(step.cols), 1, step.cap, step.fixed, step.refit, "h0", step.seeds)


def idx_of(ctx, names) -> list:
    """Индексы входов по именам в порядке столбцов матрицы; все имена обязаны найтись."""
    want = set(names)
    idx = [i for i, c in enumerate(ctx.cols) if c in want]
    assert len(idx) == len(want), f"входов {sorted(want)} нет в матрице {ctx.cols}"
    return idx


def series(ctx, step: S.Step, seed: int, years) -> tuple:
    """(таблица date, ticker, step, y, F0, F, trees, seed, rv_m0; сведения о моделях). Модель якоря строится один раз."""
    check_years(years)
    cfg = cfg_of(step)
    t, valid = ctx.target("abs")
    X, models, fr = ctx.X[:, idx_of(ctx, step.cols)], {}, []
    for Y in years:
        A = xc.anchor(Y, step.refit)
        if A not in models:
            models[A] = xc.fit_anchor(ctx, X, t, valid, cfg, A, seed)
        m, n, inf = models[A]
        te = ctx.test(Y, np.ones(ctx.n, dtype=bool))
        assert (ctx.date[te].astype("datetime64[Y]").astype(int) + 1970 <= S.LAST_YEAR).all(), "строки теста после 2025"
        F0 = ctx.back("abs", T2.predict(m, X, te, n), te)
        fr.append(pd.DataFrame({"date": ctx.date[te], "ticker": ctx.ticker[te], "step": Y, "y": ctx.y[te], "F0": F0, "F": F0, "trees": n, "seed": seed, "rv_m0": ctx.m0[te]}))
    return pd.concat(fr, ignore_index=True), [v[2] for v in models.values()]


def pit_probe(ctx, step: S.Step, A: int, seed: int, rows=None) -> float:
    """Проба PIT: модель якоря A на реальных целях и на целях, испорченных у всех пар с t⁺ > 31.12.(A−1); max |Δ прогноза| года A обязан быть ровно 0 («закрыто + 1» даёт > 0).
    `rows` — строки обучения вместо боевого пути (для проверки чувствительности пробы: 50 деревьев без ES)."""
    t, valid = ctx.target("abs")
    cfg, X = cfg_of(step), ctx.X[:, idx_of(ctx, step.cols)]
    bad = t.copy()
    bad[ctx.tp > np.datetime64(f"{A - 1}-12-31")] += 7.0
    te = ctx.test(A, np.ones(ctx.n, dtype=bool))
    out = []
    for tt in (t, bad):
        if rows is None:
            m, n, _ = xc.fit_anchor(ctx, X, tt, valid, cfg, A, seed)
        else:
            m, n = T2.fit_n(X, tt, rows, xc.hp_of(cfg), seed, 50), 50
        out.append(T2.predict(m, X, te, n))
    return float(np.max(np.abs(out[0] - out[1])))


def compute_i4_add(ctx, path=None) -> list:
    """add (2022–2025) ряд I4·К1 по зёрнам тем же `gbm.xgb_series`, что дал ряд dev UPR8 (сверка — `run.control`); пара UPR8.XG5.I4 зарегистрирована прежде (R14)."""
    from models_v2.gl3v.upr8 import gbm  # noqa: PLC0415
    if not registered("UPR8.XG5.I4", path):
        raise SystemExit("UPR8.XG5.I4 не зарегистрирована")
    check_years(S.ADD_YEARS)
    ps = [S.series_path("I4", "add", s) for s in S.SEEDS3]
    xc.refuse_overwrite(ps + [p.with_suffix(".json") for p in ps])
    S.OUT.mkdir(parents=True, exist_ok=True)
    cfg = gbm.XCfg(S.H, "F7", 1, 200, None, 1, "h0", S.SEEDS3, topk=4)
    for s, p in zip(S.SEEDS3, ps):
        df, inf = gbm.xgb_series(ctx, cfg, s, S.ADD_YEARS)
        assert np.isfinite(df["F"]).all() and (df["F"] > 0).all()
        df.to_parquet(p)
        p.with_suffix(".json").write_text(json.dumps({"id": "I4", "stage": "add", "code_sha": S.code_sha(), "seed": s, "models": inf, "inputs_key": ctx.key}, indent=1, sort_keys=True, default=str))
    return [str(p) for p in ps]


def registered(ident: str, path=None) -> bool:
    return any(r["kind"] == "reg" and r["id"] == ident and r.get("h") == str(S.H) for r in reestr.read(path or REG))


def need_registered(step: str, path=None) -> None:
    """Обе пары шага (К0, К1) зарегистрированы до счёта и с sha кода и карточки, равными текущим (код и карточка не менялись после регистрации)."""
    rows = reestr.read(path or REG)
    for v in S.VARIANTS:
        reg = [r for r in rows if r["kind"] == "reg" and r["id"] == S.rid(step, v) and r.get("h") == str(S.H)]
        if not reg:
            raise SystemExit(f"{S.rid(step, v)} не зарегистрирована до счёта")
        if reg[0]["code_sha"] != S.code_sha() or S.card_sha()[:16] not in reg[0]["note"]:
            raise SystemExit(f"{S.rid(step, v)}: код или карточка изменены после регистрации")


def compute(step_id: str, stage: str, ctx=None, path=None) -> list:
    """Ряды шага по зёрнам: dev (2017–2021) или add (2022–2025; год 2021 пересчитывается и сверяется с рядом dev — детерминизм). Готовый ряд не перезаписывается."""
    step = S.STEPS[step_id]
    assert not step.existing, "I4, I5 — записанные ряды UPR8 (кроме add у I4: `compute_i4_add`)"
    need_registered(step_id, path)
    ps = [S.series_path(step_id, stage, s) for s in step.seeds]
    xc.refuse_overwrite(ps + [p.with_suffix(".json") for p in ps])
    ctx = ctx or xc.make_ctx(S.H)
    years = S.DEV_YEARS if stage == "dev" else (S.DEV_YEARS[-1],) + S.ADD_YEARS
    S.OUT.mkdir(parents=True, exist_ok=True)
    for seed, p in zip(step.seeds, ps):
        df, inf = series(ctx, step, seed, years)
        if stage == "add":
            dev = pd.read_parquet(S.series_path(step_id, "dev", seed))
            a, b = df[df["step"] == S.DEV_YEARS[-1]].reset_index(drop=True), dev[dev["step"] == S.DEV_YEARS[-1]].reset_index(drop=True)
            assert len(a) == len(b) and np.array_equal(a["F"].to_numpy(), b["F"].to_numpy()), "пересчёт 2021 расходится с рядом dev (недетерминизм)"
            df = df[df["step"] != S.DEV_YEARS[-1]].reset_index(drop=True)
        assert np.isfinite(df["F"]).all() and (df["F"] > 0).all()
        df.to_parquet(Path(p).with_suffix(".tmp"))
        os.replace(Path(p).with_suffix(".tmp"), p)
        meta = {"id": step_id, "stage": stage, "code_sha": S.code_sha(), "card_sha": S.card_sha(), "inputs_key": ctx.key, "cfg": asdict(cfg_of(step)), "hp": xc.hp_of(cfg_of(step)),
                "seed": seed, "features": list(step.cols), "models": inf, "years": [y for y in years if stage == "dev" or y != S.DEV_YEARS[-1]], "n_jobs": xc.NJOBS}
        Path(p).with_suffix(".json").write_text(json.dumps(meta, indent=1, sort_keys=True, default=str))
    return ps
