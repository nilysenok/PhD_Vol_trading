"""Лестница LG5: обучение ступеней и запись рядов (LightGBM; xgboost и torch здесь не импортируются).

Движок — тот же, что у `upr8.gbm.lgb_series` и `t3s4.fit.forecast` (проверка: ступень A7 побитно равна записанному ряду UPR8.LG5.GF175): модели шагов 2017, 2019, 2021, 2023, 2025
(переоценка раз в 2 года), n деревьев без ES, обучение без блока ES (№ 99), только пары с закрытой целью t⁺ ≤ 31.12.(A−1) (№ 228). Три зёрна 42–44. Окно — годы 2017–2025 одним проходом
(модель шага обучается один раз; ряд dev — его годы 2017–2021). Дата позже 31.12.2025 — отказ.
Запуск: `OMP_NUM_THREADS=2 python3 -m models_v2.gl3v.lest_lg5.series --compute` (только после регистрации 15 id).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.t3 import eng, keys
from models_v2.gl3v.t3s2 import fit as s2fit, spec as S2
from models_v2.gl3v.t3s3 import fit as f3
from models_v2.gl3v.t3s4 import fit as lf

from . import spec as LS

CLOSE_SHIFT_DAYS = 0  # граница закрытых пар: t⁺ ≤ 31.12.(A−1) + CLOSE_SHIFT_DAYS; ненулевое значение — «закрыто + 1» (подмена только в тесте-мутанте)


def check_closed(tp: pd.Series, A: int) -> None:
    """Все пары обучения закрыты к якорю A: t⁺ ≤ 31.12.(A−1) (№ 228)."""
    lim = pd.Timestamp(A - 1, 12, 31) + pd.Timedelta(days=CLOSE_SHIFT_DAYS)
    if len(tp) and pd.to_datetime(tp).max() > lim:
        raise AssertionError(f"обучение с t⁺ {pd.to_datetime(tp).max().date()} после {lim.date()} (якорь {A})")


def clip_panel(mat: tuple) -> tuple:
    """Панель без строк с датой прогноза после 31.12.2025: стандартный загрузчик `eng.matrix(..., 'full')` отдаёт панель до 2026-02-27 (`common.data.CUT`); 2026 не используется
    ни в обучении (якоря ≤ 2025 берут пары с t⁺ ≤ 31.12.2024), ни в оценке — строки отбрасываются сразу после загрузки."""
    pr, X, y, cols = mat
    keep = (pr["date"] <= pd.Timestamp(LS.LAST_YEAR, 12, 31)).to_numpy()
    return pr[keep].reset_index(drop=True), X[keep], y[keep], cols


def columns_of(group: str, cols: list) -> list:
    """Индексы признаков группы в порядке столбцов панели: G5, G8, G12 — по карточке S2 (`t3s2.fit.columns`), F15 — `t3s4.fit.sel_idx`; размер обязан равняться объявленному."""
    idx = lf.sel_idx(cols, "F15") if group == "F15" else s2fit.columns(cols, S2.groups_from_card()[group])
    assert len(idx) == LS.GROUP_SIZE[group], f"входов группы {group}: {len(idx)}"
    return idx


def params_of(spec: dict, seed: int, A: int, st: LS.Struct) -> dict:
    p = lf.params(spec, seed, A, st.n)
    if st.leaves:
        p["num_leaves"] = int(st.leaves)
    return p


def fit_model(pr, Xs, y, A: int, spec: dict, seed: int, st: LS.Struct) -> tuple:
    """(модель, число обучающих строк) якоря A: обучение без блока ранней остановки, число деревьев фиксировано."""
    fit, es, _, _ = eng.make_split(pr, A, spec)
    check_closed(pr.loc[fit, "tp"], A)
    assert not np.intersect1d(fit, es).size, "блок ES не входит в обучение (№ 99)"
    m = lgb.LGBMRegressor(**params_of(spec, seed, A, st)).fit(Xs[fit], y[fit])
    assert m.booster_.num_trees() == st.n, "число деревьев не равно заданному"
    return m, len(fit)


def forecast(st: LS.Struct, seed: int, years, mat) -> tuple:
    """(ряд date, ticker, rv, f; мета моделей) по годам `years`."""
    spec, names, R = S2.spec_of(f3.STATE)
    assert R == LS.REFIT and names is None
    pr, X, y, cols = mat
    LS.check_date_limit(pr["date"])
    Xs = X[:, columns_of(st.cols, cols)]
    parts, meta, cur = [], [], (None, None, None)
    for Y in years:
        A = f3.model_year(Y, R)
        if cur[0] != A:
            t0 = time.perf_counter()
            m, n_fit = fit_model(pr, Xs, y, A, spec, seed, st)
            cur = (A, m, {"model_year": A, "n_fit": n_fit, "n_trees": int(m.booster_.num_trees()), "leaves": f3.leaves(m), "fit_sec": round(time.perf_counter() - t0, 3)})
        test = pr.index[pr["date"].dt.year == Y].to_numpy()
        parts.append(pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=eng._pred(cur[1], Xs, test)))
        meta.append({"year": Y, **cur[2], "n_test": len(test)})
    df = pd.concat(parts, ignore_index=True)
    LS.check_date_limit(df["date"])
    return df, meta


def write_series(st: LS.Struct, seed: int, df: pd.DataFrame, meta: list, extra: dict) -> Path:
    p = LS.raw_path(st.sid, seed)
    if p.exists() or p.with_suffix(".json").exists():
        raise SystemExit(f"ряд уже записан, перезапись запрещена: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    assert np.isfinite(df["f"]).all() and (df["f"] > 0).all()
    df.to_parquet(p.with_suffix(".tmp"))
    os.replace(p.with_suffix(".tmp"), p)
    info = {"id": f"LG5L.{st.sid}", "struct": st.__dict__, "seed": seed, "models": meta, "lightgbm": lgb.__version__, "years": list(LS.FULL_YEARS), **extra}
    p.with_suffix(".json").write_text(json.dumps(info, indent=1, sort_keys=True, default=str, ensure_ascii=False))
    return p


def compute_all(path: Path | None = None) -> list:
    """Все 9 структур × 3 зерна, годы 2017–2025. Отказ, если какой-либо из 15 id не зарегистрирован раньше (проверка до первого обучения); `path` — реестр (по умолчанию боевой)."""
    from models_v2.gl3v.common import reestr

    from . import regis
    regis.require_registered(path or reestr.REESTR)
    extra = {"code_sha": LS.code_sha(), "data_sha": keys.data_sha()}
    spec = S2.spec_of(f3.STATE)[0]
    mat = clip_panel(eng.matrix(lf.H, spec["feat"], "full"))
    out = []
    for st in LS.STRUCTS:
        for seed in LS.SEEDS:
            df, meta = forecast(st, seed, LS.FULL_YEARS, mat)
            out.append(str(write_series(st, seed, df, meta, extra)))
    return out


def main(argv: list) -> int:
    if argv == ["--compute"]:
        print("\n".join(compute_all()))
        return 0
    print("использование: --compute", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
