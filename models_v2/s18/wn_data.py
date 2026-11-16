"""W3-N: склад входов корректора над S-RCK (карточка `docs/otchety/harj_struct/W3/N/CARD.md`, разд. «Входы»). Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Окна M10 SBER — 5 сессий × 53 слота × 11 каналов V7 (`fwd_store.build_store` + `build_xw5` через `Src`, LAST_SESSION); известные признаки X дня d (13, разд. «Формула») —
только сохранённые прогнозы, выпущенные на d (S-RCK, W1-A1, K1, B_mix, cfg8, π, β·g), и бары ≤ d (e_d, s_d, RV_d и средние 5 / 22 сессий ≤ d). Реальную RV t⁺ модуль не читает
(кроме `rv_real`, которую вызывает только `wn_walk.run` после регистрации). Код чужих модулей не правится.
API: `NAMES`, `SHIFT` = 252, `V` = "wn-1"; `build(src=None) -> dict`; `load(path=STORE, rebuild=False) -> dict`; `windows(st, rows, shift=0) -> (X, M, ok)`; `rv_real() -> ndarray`.
Склад (кэш, восстанавливается из `Src`): `<scratchpad>/w3/n/wn_store.npz` с полями `v`, `code_sha256`, `inputs_sha256`."""
from __future__ import annotations

import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s17 import fwd_store as FS
from models_v2.s17.fwd_src import LAST_SESSION, ROOT, Src

V, SHIFT = "wn-1", 252
NAMES = ("lnF", "lnK1", "ell", "lnc8k", "lnck", "pi", "bg", "e", "s", "lnA", "lnrv1", "lnrv5", "lnrv22")
RCK = ROOT / "data/regen/harj_struct/R/rck.parquet"
W1A = ROOT / "data/regen/harj_struct/W1/A/W1-A1.parquet"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w3/n")
STORE = SCR / "wn_store.npz"
RCK_COLS = ["d", "t_plus", "F", "C", "cfg8", "pi", "beta_gap"]


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_sha() -> str:
    return _sha(Path(__file__))


def inputs_sha() -> str:
    h = hashlib.sha256()
    for p in (RCK, W1A):
        h.update(_sha(p).encode())
    return h.hexdigest()


def _ctx_x() -> pd.DataFrame:
    from models_v2.s18 import cm_walk as CW
    return CW.inputs("CK")[0]


def known(rck: pd.DataFrame, x: pd.DataFrame, w1a: pd.DataFrame, states: pd.DataFrame) -> np.ndarray:
    """X (n, 13) дней d пар D_M; NaN, где признака нет. Всё — выпущено на d или по барам ≤ d."""
    d = pd.DatetimeIndex(rck["d"])
    for o in (x, w1a):
        if not (pd.DatetimeIndex(o["d"]) == d).all():
            raise SystemExit("wn_data: даты d рядов расходятся с rck")
    st = states.set_index(pd.DatetimeIndex(states["d"]))
    rvd = st["rv_d"].astype(float)
    m5, m22 = rvd.rolling(5, min_periods=5).mean(), rvd.rolling(22, min_periods=22).mean()      # сессии ≤ d (окно назад, текущая включена)
    at = lambda s: s.reindex(d).to_numpy(float)
    F, K1 = rck["F"].to_numpy(float), x["K1"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        cols = [np.log(F), np.log(K1), np.log(x["M"].to_numpy(float) / K1), np.log(rck["cfg8"].to_numpy(float) / K1),
                np.log(rck["C"].to_numpy(float) / rck["cfg8"].to_numpy(float)), rck["pi"].to_numpy(float), rck["beta_gap"].to_numpy(float),
                at(st["e"].astype(float)), at(st["s"].astype(float)), np.log(w1a["F"].to_numpy(float) / F),
                np.log(at(rvd)), np.log(at(m5)), np.log(at(m22))]
    X = np.column_stack(cols)
    X[~np.isfinite(X)] = np.nan
    return X


def build(src: Src | None = None, cut=LAST_SESSION) -> dict:
    """Склад: окна, признаки, позиции d в сетке сессий, F0 = F S-RCK; без RV t⁺."""
    src = Src() if src is None else src
    store = FS.build_store(cut, src)
    xw = FS.build_xw5(store)
    states = FS.build_states(cut, src, store)
    rck = pd.read_parquet(RCK, columns=RCK_COLS)
    x, w1a = _ctx_x(), pd.read_parquet(W1A, columns=["d", "F"])
    days = pd.DatetimeIndex(xw["days"])
    pos = days.get_indexer(pd.DatetimeIndex(rck["d"]))
    if (pos < 0).any():
        raise SystemExit("wn_data: день d пары вне сетки сессий")
    return dict(v=np.array(V), code_sha256=np.array(code_sha()), inputs_sha256=np.array(inputs_sha()), X=xw["X"], mask=xw["mask"], norm_ok=xw["norm_ok"],
                days=xw["days"], d=rck["d"].to_numpy("datetime64[ns]"), t_plus=rck["t_plus"].to_numpy("datetime64[ns]"), F0=rck["F"].to_numpy(float),
                K=known(rck, x, w1a, states), pos=pos.astype(np.int64), names=np.array(NAMES))


def load(path: Path = STORE, rebuild: bool = False, write: bool = True) -> dict:
    """Склад из кэша (версия и sha кода и входов совпали) или сборка; write = False — без записи кэша (проверки)."""
    path = Path(path)
    if path.exists() and not rebuild:
        a = dict(np.load(path, allow_pickle=False))
        if str(a["v"]) == V and str(a["code_sha256"]) == code_sha() and str(a["inputs_sha256"]) == inputs_sha():
            return a
    a = build()
    if write:
        _save(path, path.with_suffix(".tmp.npz"), a)
    return a


def _save(path: Path, tmp: Path, a: dict) -> None:
    """Кэш склада — только по пути, переданному `load` (по умолчанию scratchpad `w3/n`); атомарно через tmp."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(tmp, **a)
    tmp.replace(path)


def windows(st: dict, rows, shift: int = 0) -> tuple:
    """Окна строк D_M `rows`: сессия pos(d) − shift (без переноса); ok — окно есть и нормировка годна."""
    p = st["pos"][np.asarray(rows)] - int(shift)
    ok = p >= 0
    q = np.where(ok, p, 0)
    ok &= st["norm_ok"][q] & st["mask"][q].any(axis=(1, 2))
    return st["X"][q], st["mask"][q], ok


def rv_real() -> np.ndarray:
    """RV t⁺ D_M из rck (побитно цель оценщика) — только для `wn_walk.run` после регистрации."""
    return pd.read_parquet(RCK, columns=["rv"])["rv"].to_numpy(float)
