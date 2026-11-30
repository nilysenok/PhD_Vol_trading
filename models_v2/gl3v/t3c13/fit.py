"""T3, цикл C13: движок h22 с признаком из собственного прогноза h5 (LightGBM `T3S3.h5.S1`, КЛ0).

Матрица основы (`c2core.matrix2(22, mix_med)`, 234 признака) + столбцы g5 = ln f5 (прогноз h5 на дату d, выпущенный к d) и gap5 = g5 − ln(RV^m_d + ε). Столбец g5 соединяется по (date, ticker) без сдвига;
вне ряда h5 (даты до 2017) — NaN (LightGBM обрабатывает пропуск; признак основы не заполняется нулём). Шаг обучения — `t3c12.fit.fit_step` (утверждения: № 99, № 228, год Y; код равен основе).
PIT прогноза h5 проверяется по метаданным его ряда: модель года m обучена на закрытых парах (n_fit ≤ число пар h5 с t⁺ ≤ 31.12.(m−2)) и применялась не раньше года m (№ 102).
Контроль к2 (`perm`): столбцы g5, gap5 блочно переставлены внутри бумаги (`eng.perm_rows`), остальные признаки на месте. После регистрации файл не правится.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.t3 import c2core, eng, keys
from models_v2.gl3v.t3c12 import fit as f12, spec as S12
from models_v2.gl3v.t3c13 import spec as S
from models_v2.gl3v.t3c3 import fit as f3

EPS = 1e-10


def load_g5(scope: str) -> pd.DataFrame:
    """Ряд ln f5 по (date, ticker): dev — 2017–2021; full — плюс 2022–2025. Дубли ключа — отказ."""
    parts = [pd.read_parquet(S.H5_FILES["dev"])] + ([pd.read_parquet(S.H5_FILES["full"])] if scope == "full" else [])
    d = pd.concat(parts, ignore_index=True)[["date", "ticker", "f"]]
    assert not d.duplicated(["date", "ticker"]).any(), "дубль (date, ticker) в ряде h5"
    assert np.isfinite(d["f"]).all() and (d["f"] > 0).all()
    return d.assign(g5=np.log(d["f"].to_numpy(float) + EPS))[["date", "ticker", "g5"]]


def h5_pit(steps: list, tp5: pd.Series) -> list:
    """Нарушения PIT ряда h5 по метаданным шагов: модель года m не позже года шага и обучена не более чем на закрытых парах. Пусто — всё в порядке."""
    bad = []
    for s in steps:
        m, y = int(s["model_year"]), int(s["year"])
        closed = int((tp5 <= pd.Timestamp(m - 2, 12, 31)).sum())
        if m > y:
            bad.append(f"шаг {y}: модель года {m} позже года прогноза")
        if int(s["n_fit"]) > closed:
            bad.append(f"шаг {y}: n_fit {s['n_fit']} > закрытых пар {closed} (модель года {m}, «закрыто + 1»)")
    return bad


def check_h5_pit(scope: str) -> None:
    pr5 = c2core.matrix2(5, "mix_med", "ln", scope)[0]
    steps = []
    for sc in ("dev",) + (("full",) if scope == "full" else ()):
        d = json.loads(S.H5_META[sc].read_text())
        steps += d.get("steps") or d.get("models")
    bad = h5_pit(steps, pr5["tp"])
    if bad:
        raise AssertionError("ряд h5 нарушает PIT: " + "; ".join(bad))


def attach(pr: pd.DataFrame, X: np.ndarray, cols: list, extra: tuple, g5: pd.DataFrame, perm: int | None = None) -> tuple:
    """(pr2, X2, cols2): к матрице основы добавлены столбцы extra. Соединение по (date, ticker) без сдвига; порядок и индекс строк сохраняются."""
    m = pr[["date", "ticker"]].merge(g5, on=["date", "ticker"], how="left")
    assert len(m) == len(pr) and (m["date"].to_numpy() == pr["date"].to_numpy()).all(), "соединение h5 изменило строки"
    new = {"g5": m["g5"].to_numpy(float)}
    rvm = pr["rvm_raw"].to_numpy(float)
    new["gap5"] = np.where(np.isfinite(rvm) & (rvm > 0), new["g5"] - np.log(np.where(rvm > 0, rvm, 1.0) + EPS), np.nan)
    E = np.column_stack([new[c] for c in extra]) if extra else np.empty((len(pr), 0))
    if perm is not None:
        E = E[eng.perm_rows(pr, int(perm))]
    pr2 = pr.copy()
    for j, c in enumerate(extra):
        pr2[c] = E[:, j]
    return pr2, np.column_stack([X, E]), list(cols) + list(extra)


def forecast(cfg: S.Cfg, seed: int, scope: str, years=None, mat=None, g5=None, perm: int | None = None) -> tuple:
    """(прогноз теста, мета шагов, имена признаков). `mat` — `c2core.matrix2(22, ...)`, `g5` — кадр `load_g5` (для тестов); perm — контроль к2."""
    spec = f3.noes_spec()
    pr, X, y, _, _, cols = mat or c2core.matrix2(S.H, spec["feat"], "ln", scope)
    pr2, X2, cols2 = attach(pr, X, cols, cfg.extra, g5 if g5 is not None else load_g5(scope), perm)
    c12 = S12.Cfg(S.H, "all", cfg.seeds)
    parts = [f12.fit_step(pr2, X2, y, Y, spec, seed, c12, cols2) for Y in (years or S.SCOPES[scope])]
    fc = pd.concat([q["test"] for q in parts], ignore_index=True)
    assert np.isfinite(fc["f"]).all() and (fc["f"] > 0).all()
    return fc, [q["meta"] for q in parts], cols2


def run_series(k: str, cfg: S.Cfg, seed: int, scope: str, perm: bool = False) -> None:
    """Ряд ступени k, зерно seed: регистрация до расчёта; готовый ряд не перезаписывается; запись атомарна."""
    pq, js = S.files(k, scope, (seed,), perm)[0], S.meta_path(k, scope, seed, perm)
    keys.refuse_overwrite(pq, js)
    S.registered(k, cfg, scope, ".perm" if perm else "")
    check_h5_pit(scope)
    fc, steps, cols = forecast(cfg, seed, scope, perm=seed if perm else None)
    meta = {"cfg": k, "id": S.label(k) + (".perm" if perm else "") + (".full" if scope == "full" else ""), "h": S.H, "seed": seed, "scope": scope, "perm": perm, "stage_cfg": cfg.__dict__,
            "spec": f3.noes_spec(), "lightgbm": lgb.__version__, "n_features": len(cols), "features_extra": list(cfg.extra), "code_sha": S.code_sha(), "data_sha": keys.data_sha(),
            "h5_sha": {s: S.reg.sha_files([S.H5_FILES[s]]) for s in ("dev", "full") if s == "dev" or scope == "full"}, "steps": steps}
    fc.to_parquet(Path(pq).with_suffix(".tmp"))
    os.replace(Path(pq).with_suffix(".tmp"), pq)
    js.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float))
