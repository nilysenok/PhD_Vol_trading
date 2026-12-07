"""H5-T1: сетка на валидации 2018 → выбор → тест 2019 (строки «выбор» и «действующие параметры»); известный ответ границы 2016."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_nht import chain, fit, guard, spec
from models_v2.gl3v.lgbm_t19 import cut, h5

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/regen/gl3v_lgbm/nh/t19"
DOC = ROOT / "docs/plany/lgbm/nh/t19"
SEEDS = cut.SEEDS


def prepare(ext: Path, log: list) -> tuple:
    """(spec GF175, пары, матрица F15, ln y, m252): чтение с предикатом даты ≤ 2019-12-30 (цель строк 2019 года — по `cut`)."""
    sp, pr, Xs, y, _ = h5.prepare(ext, log)
    with cut.source(ext) as sh:
        panel = data.load("dev", "diss")
    log.extend(sh.calls)
    cut.check_panel(panel)
    return sp, pr, Xs, y, chain.anchors_of(panel[["date", "ticker", "rv"]])


def _year(pr: pd.DataFrame, year: int) -> np.ndarray:
    return (pd.to_datetime(pr["date"]).dt.year == year).to_numpy()


def val_forecasts(pr, Xs, y, sp, p: spec.Point, seed: int) -> pd.DataFrame:
    """Прогноз модели точки на строках 2018 года (строки 2019 года не предсказываются)."""
    m = fit.fit_point(pr, Xs, y, sp, p, seed)
    return fit.predict(m, Xs, pr, _year(pr, spec.VAL_YEAR))


def val_stage(prep: tuple, points: list) -> pd.DataFrame:
    """Таблица сетки: М17 валидации 2018 цепочки (G), после КЛ1 (F) и сырой (f); только валидация."""
    sp, pr, Xs, y, A = prep
    rows = []
    for p in points:
        fr = [chain.val_frame(chain.pool_of(val_forecasts(pr, Xs, y, sp, p, s)), A) for s in SEEDS]
        rows.append({"point": p.name, "leaves": p.leaves, "lr": p.lr, "trees": p.trees, "val_G": chain.m17(fr, "G"), "val_F": chain.m17(fr, "F"), "val_f": chain.m17(fr, "f"), "n_val": len(fr[0])})
    return pd.DataFrame(rows)


def open_test(prep: tuple, p: spec.Point, what: str, log_path: Path) -> tuple:
    """Одно открытие теста 2019 для точки p: (М17 теста G, F, f; кадры по зёрнам; множители КЛ1). Запись в журнал открытий."""
    sp, pr, Xs, y, A = prep
    frames, cs = [], {}
    for s in SEEDS:
        m = fit.fit_point(pr, Xs, y, sp, p, s)
        pool = chain.pool_of(fit.predict(m, Xs, pr, _year(pr, spec.VAL_YEAR)))
        test = fit.predict(m, Xs, pr, _year(pr, spec.TEST_YEAR))
        chain.check_no_future(pool, test)
        tf = chain.test_frame(pool, test, A)
        frames.append(tf)
        cs[s] = float(tf["c"].iloc[0])
    res = (chain.m17(frames, "G"), chain.m17(frames, "F"), chain.m17(frames, "f"))
    guard.log_opening(DATA / "OPENINGS.jsonl", f"{what} {p.name}", res[0])
    return res, frames, cs


def known_answer(prep: tuple) -> dict:
    """Граница 2016-12-31 тем же кодом → сохранённый сырой ряд якоря 2019 GF175, строки 2019 года: max |Δ ln f| по зёрнам и число строк."""
    sp, pr, Xs, y, _ = prep
    raw, out = h5.load_raw(), {}
    for s in SEEDS:
        m = fit.fit_point(pr, Xs, y, sp, spec.base_point(), s, end=pd.Timestamp("2016-12-31"))
        mine = fit.predict(m, Xs, pr, _year(pr, spec.TEST_YEAR))
        ref = raw[s][raw[s]["year"] == spec.TEST_YEAR]
        mm = mine.merge(ref[["date", "ticker", "f"]], on=["date", "ticker"], how="left", suffixes=("", "_r"), validate="one_to_one")
        out[s] = (float("inf") if mm["f_r"].isna().any() else float(np.abs(np.log(mm["f"]) - np.log(mm["f_r"])).max()), len(mm))
    return out
