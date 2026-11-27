"""T1: скользящий контроль HAR-J (К0–К6) на общем модуле L0. Прогноз шага — ln ŷ; поправка К3 — отдельно по остаткам
реализованных прогнозов прошлых шагов (с очисткой t⁺ ≤ 31.12.(Y−1))."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import feat, fit

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data/regen/gl3v/T1"
SEED = 20261126
DEF = {"timing": "dm1", "jump": "k0", "rule": "diss", "freq": "Y", "window": None, "hl": None, "het": "pool", "k3": None}
_PANELS: dict = {}
_BASE: dict = {}


def cfg_full(cfg: dict) -> dict:
    out = {**DEF, **cfg}
    return {k: out[k] for k in sorted(out)}


UNHASHED = {"report.py"}  # генератор отчёта читает ряды, расчёт его не импортирует: правка отчёта не меняет ключ кэша рядов


def code_sha() -> str:
    h = hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        if f.name not in UNHASHED:
            h.update(f.read_bytes())
    return h.hexdigest()


def params_sha(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg_full(cfg), sort_keys=True, default=str).encode()).hexdigest()


def data_sha() -> str:
    parts = []
    for p in (data.FEATURES_DISS, data.CONFIG):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        parts.append(f"{p.name}:{h.hexdigest()}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def panel(scope: str) -> pd.DataFrame:
    if scope not in _PANELS:
        _PANELS[scope] = data.load(scope, "diss", fill="median")
    return _PANELS[scope]


def _train_idx(cfg, st, pr, y, rng_year):
    """Обучающие строки шага: фильтр окна/«устаревшего окна», перемешанных целей контроля К2."""
    tr = st.train
    date = pr.loc[tr, "date"]
    t_end = pd.Timestamp(rng_year - 2, 12, 31) if cfg["rule"] == "diss" else st.start - pd.Timedelta(days=1)
    if cfg.get("stale"):  # C-К4: окно той же длины, кончающееся на 2 года раньше T_end
        k = int(cfg["window"])
        end = t_end - pd.DateOffset(years=2)
        tr = tr[((date > end - pd.DateOffset(years=k)) & (date <= end)).to_numpy()]
    return tr, t_end


def base_forecast(cfg: dict, h: int, scope: str = "dev") -> pd.DataFrame:
    """Прогнозы ln ŷ всех шагов включая warm-up 2016 (без К3). Столбцы: date, ticker, step, tp, y, lnf, n_train."""
    cfg = cfg_full(cfg)
    key = (json.dumps({k: v for k, v in cfg.items() if k != "k3"}, default=str), h, scope)
    if key in _BASE:
        return _BASE[key]
    p = panel(scope)
    X, ok = feat.build(p, cfg)
    pr = data.pairs(p, h)
    tk = p["ticker"].to_numpy()
    rows = []
    for y in [2016] + list(wf.STEPS[scope]):
        for sub in range(12 // wf.FREQS[cfg["freq"]]):
            st = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], None if cfg.get("stale") else cfg["window"], sub)
            if not len(st.test):
                continue
            tr, t_end = _train_idx(cfg, st, pr, None, y)
            tr = tr[ok[tr]]
            if cfg.get("stale") and len(tr) < 1000:
                continue  # устаревшее окно ещё не покрыто данными (старт данных 06.2014): шаг контроля пропущен
            yt = np.log(pr.loc[tr, "y"].to_numpy() + 1e-10)
            if cfg.get("shuffle_prev"):  # C-К2: цели года Y−1 перемешаны внутри бумаги
                yt = _shuffle_prev(yt, pr.loc[tr], y)
            w = None
            if cfg["hl"]:
                age = (t_end - pr.loc[tr, "date"]).dt.days.to_numpy() / 365.25
                w = 2.0 ** (-age / cfg["hl"])
            mod = fit.fit(X[tr], yt, tk[tr], cfg["het"], w)
            te = st.test
            assert ok[te].all(), "в тесте есть строки с неполными окнами"
            lnf = fit.predict(mod, X[te], tk[te])
            rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y,
                                      "tp": pr.loc[te, "tp"].to_numpy(), "y": pr.loc[te, "y"].to_numpy(),
                                      "lnf": lnf, "n_train": len(tr)}))
    out = pd.concat(rows, ignore_index=True)
    _BASE[key] = out
    return out


def _shuffle_prev(yt, sub: pd.DataFrame, year: int):
    rng = np.random.default_rng(SEED + year)
    yt = yt.copy()
    for t in sub["ticker"].unique():
        ix = np.where(((sub["ticker"] == t) & (sub["date"].dt.year == year - 1)).to_numpy())[0]
        yt[ix] = yt[rng.permutation(ix)]
    return yt


def _s2(e: np.ndarray, robust: bool) -> float:
    if robust:
        return float((1.4826 * np.median(np.abs(e - np.median(e)))) ** 2)
    return float(np.var(e, ddof=1))


def apply_k3(fr: pd.DataFrame, var) -> pd.DataFrame:
    """Множитель F по пулу остатков реализованных прогнозов (a–f карточки; 'c125' — контроль C-К3a)."""
    fr = fr.copy()
    e = (np.log(fr["y"].to_numpy() + 1e-10) - fr["lnf"].to_numpy())
    yr, tp = fr["date"].dt.year.to_numpy(), fr["tp"]
    F, s2, npl = np.ones(len(fr)), np.zeros(len(fr)), np.zeros(len(fr), int)
    for Y in sorted(set(yr[yr >= 2017])):
        row = yr == Y
        if var is None:
            break
        if var == "c125":
            F[row] = 1.25
            continue
        pool = (yr >= Y - 3) & (yr <= Y - 1) & (tp <= pd.Timestamp(Y - 1, 12, 31)).to_numpy()
        if var in ("a", "b"):
            pool &= yr == Y - 1
        ep = e[pool]
        npl[row] = len(ep)
        if len(ep) < 2:
            continue
        if var == "f":
            F[row] = float(np.mean(np.exp(ep)))
            continue
        rob = var in ("b", "d")
        s_all = _s2(ep, rob)
        s2[row] = s_all
        F[row] = np.exp(0.5 * s_all)
        if var == "e":
            tkr = fr["ticker"].to_numpy()
            for t in np.unique(tkr[row]):
                et = e[pool & (tkr == t)]
                s_t = _s2(et, False) if len(et) >= 60 else s_all
                F[row & (tkr == t)] = np.exp(0.5 * s_t)
    fr["F"], fr["s2"], fr["n_pool"] = F, s2, npl
    fr["f"] = np.clip(np.exp(fr["lnf"].to_numpy()) * F, 1e-10, None)
    return fr


def forecast(cfg: dict, h: int, scope: str = "dev") -> pd.DataFrame:
    """Полный ряд прогнозов шагов (столбцы выхода карточки разд. 8: date, ticker, step, t_plus, y, lnf, F, f, s2, n_pool)."""
    cfg = cfg_full(cfg)
    fr = apply_k3(base_forecast(cfg, h, scope), cfg["k3"])
    return fr.rename(columns={"tp": "t_plus"})


def for_eval(fr: pd.DataFrame) -> pd.DataFrame:
    """Формат evalq: date, ticker, rv, f; warm-up 2016 исключён."""
    d = fr[fr["date"].dt.year >= 2017]
    return d.rename(columns={"y": "rv"})[["date", "ticker", "rv", "f"]].reset_index(drop=True)
