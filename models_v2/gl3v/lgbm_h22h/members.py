"""Ряды листа В15-H22H (карточки H22-45…48): F3 / MON с HAR-опорой (init_score или 235-й вход), контроли, ряды с исключением пар IRAO и проверочные ряды без них.

Схема шага — F3 (`t3c3.fit.fit_noes`): модель года Y — пары с t⁺ ≤ 31.12.(Y−2) (`eng.make_split`, P-деление, esy 1), цель ln RV t+22, L2, n = n_json, без остановки, `n_jobs = 1`.
MON — та же схема + `monotone_constraints` по `t3c7.fit.mono_vector`. Прогноз ряда с init_score: F = exp(опора + деревья) (LightGBM `predict` init_score не прибавляет).
Закрытые модули только импортируются. После регистрации карточек файл не правится (ключ рядов включает его sha).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22h import har
from models_v2.gl3v.lgbm_h22n.members import check_window
from models_v2.gl3v.t3 import core, eng
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3c7 import fit as f7

warnings.filterwarnings("ignore", message="X does not have valid feature names")
H, SEEDS, YEARS = 22, (42, 43, 44), (2017, 2018, 2019, 2020, 2021)
# имя → (монотонность, режим опоры или None, как вводится: init | input | None, исключать пары IRAO)
SPEC = {
    "F3k0": (False, None, None, False), "MONk0": (True, None, None, False),  # проверочные (G4): без исключения и без опоры
    "F3x": (False, None, None, True), "MONx": (True, None, None, True),
    "Fa": (False, "own", "init", True), "Mb": (True, "own", "init", True), "Fc": (False, "own", "input", True),
    "Fa_f": (False, "foreign", "init", True), "Mb_f": (True, "foreign", "init", True), "Fc_f": (False, "foreign", "input", True),
    "Fa_c": (False, "const", "init", True),
}
SERIES = ("F3x", "MONx", "Fa", "Mb", "Fc", "Fa_f", "Mb_f", "Fc_f", "Fa_c")  # девять рядов × 15 обучений
TOTAL = 15


def params(name: str, seed: int, Y: int, cols) -> dict:
    """Параметры LightGBM шага: F3 (json, n_json деревьев, n_jobs 1) плюс монотонность у MON."""
    spec = f3.noes_spec()
    p = eng._params(spec, H, seed, Y, int(spec["ntrees"][0]))
    if SPEC[name][0]:
        p["monotone_constraints"] = f7.mono_vector(cols)
    return p


def train_rows(pr: pd.DataFrame, fit: np.ndarray, Y: int, excl: np.ndarray, drop: bool) -> np.ndarray:
    """Строки обучения: `fit` без задетых пар (если drop); PIT-граница t⁺ ≤ 31.12.(Y−2) проверяется заново."""
    use = fit[~excl[fit]] if drop else fit
    if len(use) == 0 or pr.loc[use, "tp"].max() > pd.Timestamp(Y - 2, 12, 31):
        raise ValueError(f"шаг {Y}: пустое обучение или пара с t⁺ после 31.12.{Y - 2}")
    if drop and excl[use].any():
        raise ValueError("в обучении осталась задетая пара")
    return use


def fit_step(name: str, pr: pd.DataFrame, X: np.ndarray, y: np.ndarray, cols, Y: int, seed: int, excl: np.ndarray) -> dict:
    """Один шаг (зерно, год): прогноз теста и метаданные."""
    mono, mode, how, drop = SPEC[name]
    spec = f3.noes_spec()
    fit, _, test, _ = eng.make_split(pr, Y, spec)
    check_window(pr, fit, test, Y)
    use = train_rows(pr, fit, Y, excl, drop)
    p, t0, sup, smeta, init = params(name, seed, Y, cols), time.time(), None, {}, None
    if mode is not None:
        sup, smeta = har.support(pr, y, use, mode)
    Xf = np.column_stack([X, sup]) if how == "input" else X
    if how == "init":
        init = sup[use]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = lgb.LGBMRegressor(**p).fit(Xf[use], y[use], init_score=init)
    raw = m.predict(Xf[test]) + (sup[test] if how == "init" else 0.0)
    with np.errstate(over="ignore"):
        f = np.clip(np.exp(raw), core.EPS, None)
    te = pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=f)
    meta = {"member": name, "seed": seed, "year": Y, "n_fit": len(use), "n_fit_pairs_dropped": len(fit) - len(use), "n_test": len(test), "n_trees": int(m.booster_.num_trees()),
            "max_tp_fit": str(pr.loc[use, "tp"].max().date()), "n_nonfinite": int((~np.isfinite(f)).sum()), "wall_s": round(time.time() - t0, 3), "lightgbm": lgb.__version__,
            "n_jobs": int(p["n_jobs"]), "sup_mean_test": None if sup is None else float(np.mean(sup[test])), **smeta}
    return {"test": te, "meta": meta}


def har_series(pr: pd.DataFrame, y: np.ndarray, excl: np.ndarray) -> pd.DataFrame:
    """Справка: прогноз самой HAR-опоры (без деревьев) на тесте каждого шага Y, ключи (date, ticker, rv, f)."""
    spec, parts = f3.noes_spec(), []
    for Y in YEARS:
        fit, _, test, _ = eng.make_split(pr, Y, spec)
        use = train_rows(pr, fit, Y, excl, True)
        sup, _ = har.support(pr, y, use, "own")
        parts.append(pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=np.clip(np.exp(sup[test]), core.EPS, None)))
    return pd.concat(parts, ignore_index=True)
