"""Вневыборочные остатки валидации для формы Т2в (карточка, запись 04.12.2026 18:03): хранилище `ostatki/<ступень>/` рядом с `cells/`.

Строка файла (бумага, h, якорь Y) — валидационный год Y−1 модели «без валидационного года» (обучение настройки, `windows.split`: t⁺ раньше года Y−1)
с теми же точкой и n_estimators, что у ячейки ступени (из её json): date, tdate, rv, y = ln(RV + EPS), yhat. Ячейки Т12/Т11 пишут файл сами;
для прежних ступеней — пересчёт `recompute` (прогнозы валидации в ячейках не хранились) со сверкой s² с `s2_val` ячейки (rel 1e-4).
Поддержаны ступени по тикеру со своей/общей точкой, окном W, усреднением зёрен и опорным уровнем (Т9); общая модель (Т0) — NotImplementedError.
s²_в (бумага, h, Y) — `st6_pick.s2_pooled` по остаткам якорей 2017…Y этой бумаги; файлы чужого/старого ключа отвергаются.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data

from . import cell, consts, store, windows
from .consts import ANCHORS, CELLS, EPS, HORIZONS
from .st6_pick import s2_pooled

CODE_FILES = ("st6_ostatki.py", "st6_pick.py")
FIRST = ANCHORS[0]


def paths(stage: str, t: str, h: int, y: int, root: Path = CELLS) -> tuple:
    base = root.parent / "ostatki" / stage / f"{t}_h{h}_{y}"
    return base.with_suffix(".parquet"), base.with_suffix(".json")


def code_sha() -> str:
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for n in CODE_FILES:
        h.update(n.encode() + (pkg / n).read_bytes())
    return h.hexdigest()


def cell_json(stage: str, t: str, h: int, y: int, root: Path = CELLS):
    js = store.paths(stage, t, h, y, root)[1]
    return json.loads(js.read_text()) if js.exists() else None


def key(stage: str, t: str, h: int, y: int, root: Path = CELLS):
    """Ключ остатков = sha(ключ ячейки ступени, код st6_ostatki/st6_pick); None, если ячейка не готова."""
    m = cell_json(stage, t, h, y, root)
    return None if m is None or "key" not in m else hashlib.sha256(f"{m['key']}|{code_sha()}".encode()).hexdigest()


def is_done(stage: str, t: str, h: int, y: int, root: Path = CELLS) -> bool:
    pq, js = paths(stage, t, h, y, root)
    k = key(stage, t, h, y, root)
    return k is not None and pq.exists() and js.exists() and json.loads(js.read_text()).get("key") == k


def save(res: pd.DataFrame, stage: str, t: str, h: int, y: int, root: Path = CELLS) -> None:
    pq, js = paths(stage, t, h, y, root)
    pq.parent.mkdir(parents=True, exist_ok=True)
    js.unlink(missing_ok=True)
    res.to_parquet(pq, index=False)
    tmp = js.with_suffix(".tmp")
    tmp.write_text(json.dumps({"stage": stage, "ticker": t, "h": h, "year": y, "n": int(len(res)), "key": key(stage, t, h, y, root)}))
    tmp.replace(js)


def ready(stage: str, root: Path = CELLS, years=ANCHORS) -> tuple:
    """(готово, нужно) файлов остатков ступени за якоря years; готов = ключ совпал с текущей ячейкой ступени."""
    need = len(data.TICKERS) * len(HORIZONS) * len(years)
    ok = sum(is_done(stage, t, h, y, root) for t in data.TICKERS for h in HORIZONS for y in years)
    return ok, need


def load(stage: str, t: str, h: int, years, root: Path = CELLS) -> dict:
    """{(бумага, якорь): остатки y − ŷ строк с RV > 0}; нет файла или ключ устарел — FileNotFoundError."""
    out = {}
    for y in years:
        if not is_done(stage, t, h, y, root):
            raise FileNotFoundError(f"нет актуальных остатков {stage} {t} h{h} Y{y}")
        r = pd.read_parquet(paths(stage, t, h, y, root)[0])
        out[(t, y)] = (r["y"] - r["yhat"]).to_numpy(dtype=float)[(r["rv"] > 0).to_numpy()]
    return out


def s2v_map(stage: str, h: int, years, root: Path = CELLS) -> dict:
    """{(бумага, якорь): s²_в} для якорей `years`: остатки читаются только якорей 2017…max(years)."""
    top, out = max(years), {}
    for t in data.TICKERS:
        resid = load(stage, t, h, range(FIRST, top + 1), root)
        out.update({(t, y): s2_pooled(resid, t, y, FIRST) for y in years})
    return out


def residuals(df: pd.DataFrame, h: int, va: np.ndarray, yv: np.ndarray, rv: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Строки валидационного года для файла остатков (тот же формат у Т12/Т11 и пересчёта)."""
    res = df.loc[va, ["ticker", "date", f"tp{h}"]].rename(columns={f"tp{h}": "tdate"}).reset_index(drop=True)
    res["rv"], res["y"], res["yhat"] = rv[va], y[va], yv
    return res


def recompute(panel: pd.DataFrame, stage: str, t: str, h: int, y: int, all_cols: list, root: Path = CELLS):
    """Остатки валидации ступени, пересчитанные моделью без валидационного года с точкой ячейки; s² сверяется с `s2_val` ячейки."""
    from . import st4_cell, st4_stages, st5_cell
    _, pool, window = consts.STAGES[stage]
    if pool:
        raise NotImplementedError(f"{stage}: остатки Т2в для общей модели (Т0) не поддержаны")
    meta = cell_json(stage, t, h, y, root)
    if stage in st4_stages.ST4:  # опорный уровень: base_margin, замена — среднее ln RV обучения настройки (как в st4_cell)
        p9, n9 = meta["params"], int(meta["n_estimators"])
        cols9, chain, df, rv, yy, m = st4_cell._prep(panel, stage, t, h, y, all_cols)
        tr, va = m["tune_train"], m["tune_val"]
        fb = float(np.mean(yy[tr]))
        bv = st4_cell._train(p9, st4_cell._mk(df, tr, cols9, chain, fb, yy), n9, 1)
        yv = bv.predict(st4_cell._mk(df, va, cols9, chain, fb), iteration_range=(0, n9))
        return _checked(df, h, va, yv, rv, yy, meta, (stage, t, y))
    cols = meta.get("cols") or consts.stage_cols(stage, all_cols)
    df = panel[panel["ticker"] == t]
    df = df[df[f"y{h}"].notna()].reset_index(drop=True)
    rv = df[f"y{h}"].to_numpy(dtype=float)
    yy = np.log(rv + EPS)
    m = windows.split(df["date"], df[f"tp{h}"], y, window)
    tr, va = m["tune_train"], m["tune_val"]
    p, n = meta["params"], int(meta["n_estimators"])
    dtr, dva = cell._dm(df[tr], cols, yy[tr]), cell._dm(df[va], cols)
    if meta.get("seeds"):
        yv = st5_cell.seed_mean([st5_cell.train_seed(p, dtr, n, 1, s).predict(dva, iteration_range=(0, n)) for s in meta["seeds"]])
    else:
        yv = cell._train(p, dtr, n, 1).predict(dva, iteration_range=(0, n))
    return _checked(df, h, va, yv, rv, yy, meta, (stage, t, y))


def _checked(df, h, va, yv, rv, yy, meta, who):
    """Остатки валидации; s² пересчёта обязана совпасть с `s2_val` ячейки (rel 1e-4), иначе AssertionError."""
    s2, ref = cell._var(rv[va], yy[va], yv), float(meta["s2_val"])
    if not abs(s2 - ref) <= 1e-4 * abs(ref) + 1e-12:
        raise AssertionError(f"{who}: s²-вал пересчёта {s2:.8g} ≠ ячейки {ref:.8g}")
    return residuals(df, h, va, yv, rv, yy)
