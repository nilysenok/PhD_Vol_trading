"""W12-AG, склад баров для обучаемой агрегации M10 (карточка `docs/otchety/harj_struct/W12/AG/CARD.md`, разд. 2–3). Формат склада `"v": "wag-1"`.
Статус: DEVELOPMENT. Цели t⁺ не читаются: только бары SBER M10 ≤ d 18:40 (`Src().bars`), дни — `daily.build_daily` (как окно M), профиль слота — `wa_data.profile` (импорт без правки).
- Бары основной сессии дня s в порядке времени, k = 0…n_s − 1 (упакованы влево, хвост до 53 — маска): r_k = `daily.intraday_returns` (r₁ = ln(c₁/o₁), далее close-к-close соседних присутствующих баров),
  q_k = 1e4·r²_k; тождество Σ_k q_k = RV_s `build_daily` (отн. ≤ 1e-12) — неперевзвешиваемого остатка в RV нет (ночной гэп не входит в цель).
- Ожидаемый вклад e_k = L_s·p̄_{s,j(k)} / Σ_{k'} p̄_{s,j(k')}: p̄ — `wa_data.profile` (доля r²_j/RV по ≤ 250 сессиям < s, где слот есть, правило малой истории), L_s — среднее RV_{s−22…s−1} (уровни, сессии строго раньше s).
- Признаки бара (6 каналов; известны к концу бара k): f1 = clip(ln(q/e + 0,01), ±6)/2; f2 = clip(100·r/√e, ±6)/2; f3 = clip(ln(P/e + 0,01), ±6)/2, P = 1e4·ln²(high/low)/(4 ln 2);
  p1 = 2τ − 1, τ = (минута начала − 600)/520 ∈ [0; 1]; p2 = (2τ − 1)²; p3 = 1[k = 0]. Каналы f1…f3 — контекст (позиционный контроль их обнуляет), p1…p3 — положение.
- Окна HAR на датах d окна M: индексы 1 / 5 / 22 последних дней сегмента (включая d), как `daily.add_windows`.
API: `VERSION`; `prepare(bars=None, index_days=None) -> dict` (дни, сегменты, rv, n, Q, M, X, slot); `level(rv)`; `expected(prep)`; `windows(days, seg, d)`; `load(bars=None)` — с дисковым кэшем
(ключ — sha256 кода и баров, Д5) в scratchpad; `bars_sha(bars)`; `corrupt_after(bars, D, seed)` — порча цен баров после дня D (для PIT-проверок, только в памяти)."""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2 import daily as DY
from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import wa_data as WA

ROOT = Path(__file__).resolve().parents[2]
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w12/ag")
VERSION, SLOTS, T0, LEVEL_WIN, CLIPF, EPSF = "wag-1", 53, 600, 22, 6.0, 0.01
NCH, NCTX = 6, 3
_MEM: dict = {}


def code_sha() -> str:
    h = hashlib.sha256()
    for p in (Path(__file__), Path(WA.__file__), Path(DY.__file__), ROOT / "models_v2/s16/x1_yb_feat.py"):
        h.update(p.read_bytes())
    return h.hexdigest()


def bars_sha(bars: pd.DataFrame) -> str:
    h = hashlib.sha256()
    for c in ("begin", "open", "high", "low", "close"):
        h.update(np.ascontiguousarray(bars[c].to_numpy()).tobytes())
    return h.hexdigest()


def _grid(main: pd.DataFrame, days: pd.DatetimeIndex) -> tuple:
    """Основная сессия дней `days` -> упакованные массивы (S, 53): r, q, high/low-доля P, слот, маска; проверка Σq = RV."""
    m = main.sort_values("begin").reset_index(drop=True)
    m = m[m["begin"].dt.normalize().isin(days)].reset_index(drop=True)
    r = DY.intraday_returns(m)
    mins = (m["begin"].dt.hour * 60 + m["begin"].dt.minute).to_numpy()
    if not ((mins - T0) % 10 == 0).all() or (mins < T0).any() or ((mins - T0) // 10 >= SLOTS).any():
        raise SystemExit("wag: бар вне сетки слотов 10:00…18:40")
    di = days.get_indexer(pd.DatetimeIndex(r["date"]))
    if (di < 0).any() or not (np.diff(di) >= 0).all():
        raise SystemExit("wag: бары вне дней build_daily или не упорядочены")
    n = np.bincount(di, minlength=len(days))
    start = np.r_[0, np.cumsum(n)]
    k = np.arange(len(di)) - start[di]
    S = len(days)
    R, Q, P, SL, M = np.zeros((S, SLOTS)), np.zeros((S, SLOTS)), np.zeros((S, SLOTS)), np.zeros((S, SLOTS), int), np.zeros((S, SLOTS), bool)
    rr = r["r"].to_numpy(float)
    R[di, k], Q[di, k], SL[di, k], M[di, k] = rr, 1e4 * rr ** 2, (mins - T0) // 10, True
    hl = np.log(m["high"].to_numpy(float) / m["low"].to_numpy(float))
    P[di, k] = 1e4 * hl ** 2 / (4.0 * np.log(2.0))
    return R, Q, P, SL, M, n


def level(rv: np.ndarray) -> np.ndarray:
    """L_s = среднее RV_{s−22…s−1} (уровни; только сессии строго раньше s); s = 0 — RV_0 (не используется в окне M)."""
    c = np.r_[0.0, np.cumsum(rv)]
    s = np.arange(len(rv))
    lo = np.maximum(s - LEVEL_WIN, 0)
    out = (c[s] - c[lo]) / np.maximum(s - lo, 1)
    out[0] = rv[0]
    return out


def expected(R2grid: np.ndarray, PRgrid: np.ndarray, SL: np.ndarray, M: np.ndarray, rv: np.ndarray) -> np.ndarray:
    pbar, _ = WA.profile(R2grid, PRgrid)
    S = len(rv)
    pk = np.where(M, pbar[np.arange(S)[:, None], SL], 0.0)
    return np.where(M, level(rv)[:, None] * pk / pk.sum(1, keepdims=True), 1.0)


def features(R: np.ndarray, Q: np.ndarray, P: np.ndarray, SL: np.ndarray, M: np.ndarray, E: np.ndarray) -> np.ndarray:
    X = np.zeros((len(Q), NCH, SLOTS))
    X[:, 0] = np.clip(np.log(Q / E + EPSF), -CLIPF, CLIPF) / 2.0
    X[:, 1] = np.clip(100.0 * R / np.sqrt(E), -CLIPF, CLIPF) / 2.0
    X[:, 2] = np.clip(np.log(P / E + EPSF), -CLIPF, CLIPF) / 2.0
    c = 2.0 * SL / 52.0 - 1.0          # центрированное положение ∈ [−1; 1] (масштаб гребня одинаков для формы U и наклона)
    X[:, 3], X[:, 4] = c, c ** 2
    X[:, 5, 0] = 1.0
    return np.where(M[:, None, :], X, 0.0)


def prepare(bars: pd.DataFrame | None = None, index_days=None) -> dict:
    src = Src()
    bars = src.bars("SBER", LAST_SESSION) if bars is None else bars
    idays = src.index_days(LAST_SESSION) if index_days is None else index_days
    dd, _ = DY.build_daily(bars, idays)
    days = pd.DatetimeIndex(dd.index)
    R, Q, P, SL, M, n = _grid(DY.main_session(bars), days)
    if not np.array_equal(n, dd["n_bars"].to_numpy(int)):
        raise SystemExit("wag: число баров ≠ build_daily")
    rv = dd["rv"].to_numpy(float)
    rvq = Q.sum(1)
    rel = float(np.max(np.abs(rvq / rv - 1.0)))
    if rel > 1e-12:
        raise SystemExit("wag: Σq ≠ RV build_daily (отн. %.2e)" % rel)
    r2g, prg = np.zeros((len(days), SLOTS)), np.zeros((len(days), SLOTS), bool)
    rows = np.repeat(np.arange(len(days)), SLOTS).reshape(len(days), SLOTS)
    r2g[rows[M], SL[M]], prg[rows[M], SL[M]] = Q[M], True
    E = expected(r2g, prg, SL, M, rv)
    X = features(R, Q, P, SL, M, E)
    return dict(v=VERSION, days=days, seg=dd["seg"].to_numpy(int), rv=rv, rvq=rvq, rv_w=dd["rv_w"].to_numpy(float), rv_m=dd["rv_m"].to_numpy(float),
                j=dd["j"].to_numpy(float), n=n, R=R, Q=Q, P=P, SL=SL, M=M, E=E, X=X, rel_rvq=rel)


def windows(days: pd.DatetimeIndex, seg: np.ndarray, d) -> tuple:
    """Для дат d -> (i_d, I5 (N, 5), I22 (N, 22)) — индексы дней последних 1/5/22 годных дней сегмента, включая d; отказ, если окно пересекает сегмент."""
    i = days.get_indexer(pd.DatetimeIndex(d))
    if (i < 0).any():
        raise SystemExit("wag: дата окна M вне дней склада")
    I5, I22 = i[:, None] - np.arange(5)[None, ::-1], i[:, None] - np.arange(22)[None, ::-1]
    if (I22 < 0).any() or not (seg[I22] == seg[i][:, None]).all():
        raise SystemExit("wag: окно 22 пересекает начало склада или сегмент")
    return i, I5, I22


def load(bars: pd.DataFrame | None = None) -> dict:
    """Склад реальных баров (кэш на процесс и на диск scratchpad; ключ — sha256 кода wag_data/wa_data/daily/x1_yb_feat и баров)."""
    if bars is not None:
        return prepare(bars)
    if "prep" in _MEM:
        return _MEM["prep"]
    b = Src().bars("SBER", LAST_SESSION)
    key = hashlib.sha256((code_sha() + bars_sha(b)).encode()).hexdigest()[:16]
    f = SCR / "cache" / ("wag_prep_%s.pkl" % key)
    if f.exists():
        p = pickle.loads(f.read_bytes())
    else:
        p = prepare(b)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(p))
        tmp.replace(f)
    p["key"] = key
    _MEM["prep"] = p
    return p


def corrupt_after(bars: pd.DataFrame, D, seed: int) -> pd.DataFrame:
    """Копия баров: цены (open, high, low, close) всех баров с днём > D умножены на случайный множитель бара (для PIT-проверок; high ≥ low сохраняется)."""
    b = bars.copy()
    late = (b["begin"].dt.normalize() > pd.Timestamp(D)).to_numpy()
    g = np.random.default_rng(seed).uniform(0.9, 1.1, size=(int(late.sum()), 1))
    v = b.loc[late, ["open", "high", "low", "close"]].to_numpy(float) * g
    v[:, 1] = v.max(1)
    v[:, 2] = v.min(1)
    b.loc[late, ["open", "high", "low", "close"]] = v
    return b
