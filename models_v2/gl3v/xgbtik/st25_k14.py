"""Круг 8 (лист К8-Л1): регрессия базовой HAR-J K14.L6250.J5-6-8-10-12.W62.U125 своим кодом (чистые функции, файлов не читают) и опора строк.

Определения взяты из кода движка HAR-J (только чтение, `…_gl3v_harj/models_v2/gl3v/`), ссылки файл:строка на состояние копии 07.12.2026:
- RV окон: `t1/feat.py:35–44` (`rv_pos`: rv ≤ 0 → последнее положительное значение бумаги, ffill; `_win`: d = rv_t, w / m = скользящее среднее 5 / 22 строк бумаги, кончается днём t);
- лаг скачка k: `harj_centr/ct_dvizhok.py:18–20` (`jump` бумаги, сдвинутый на k её строк); J_t — `jump` дня t;
- регрессоры: `ct_dvizhok.py:28–33` — ячейка (RV_d, RV_w, RV_m, J_t, J_t-5, J_t-6, J_t-8, J_t-10, J_t-12) → clip(nan→0, 0, ∞)^λ, λ = 0,625; константа; цель — RV^λ (`pd_dvizhok.py:44–46`);
- пригодность строки: окна и скачки конечны (`ct_dvizhok.py:30–31`); пара обучения — цель конечна, дата цели есть, не дефектная (`ct_dvizhok.py:42–48`, `k3_dvizhok.py:84–97`: дефектный день |ln(close_t / close_t-1)| > ln 5, `harj_k2/defect.py:20–29`; окно из 22 строк
  (max(22, лаг + 1)) после дефектного дня и строка t − h до него исключаются из ОБУЧЕНИЯ);
- якорь года y: дата пары в [01.01.(y−1) − 62 мес., 01.01.(y−1)), то есть ≤ 31.12.(y−2); цель закрыта до 01.01.y (`pd_dvizhok.py:60–70`, `pit_check`);
- МНК по бумаге (`np.linalg.lstsq`), фильтр: ŷ не конечный, < min или > 1,25 · max цели обучения (в шкале формы) → среднее цели обучения (`ct_dvizhok.py:36–41, 58–66`); обратное: clip(ŷ, 0)^(1/λ), не меньше 1e-10 (`pd_dvizhok.py:49–52`).
Отличие от HAR-J (карточка К8 п. 2): порог числа пар 100 (у HAR-J 250 и «не допущено»); при n < 100 по правилу K14 — «ранний старт»: все пары с целью, закрытой до 01.01.y; иначе опоры нет.
Модуль-мишень тестов: `train_mask`, `early_mask`, `jump_lag`, `filter_stats`, `pit_check` вызываются через имена модуля (тесты подменяют их мутантами)."""
from __future__ import annotations

import numpy as np
import pandas as pd

LAM = 0.625
LAGS = (5, 6, 8, 10, 12)
WIN_MONTHS = 62
K_UP = 1.25
N_MIN = 100
EPS = 1e-10
LN5 = float(np.log(5.0))
WIN_ROWS = max(22, max(LAGS) + 1)
JCOLS = ("j0",) + tuple(f"j{k}" for k in LAGS)


class PitError(Exception):
    """Обучающая пара якоря года y не закрыта к 01.01.y или вышла за окно."""


def power(a) -> np.ndarray:
    return np.asarray(a, dtype=float) ** LAM


def rv_windows(p: pd.DataFrame) -> np.ndarray:
    """(RV_d, RV_w, RV_m): rv с подстановкой последнего положительного значения бумаги; среднее 5 и 22 строк бумаги, кончается днём t."""
    bad = p["rv"] <= 0
    s = p["rv"].where(~bad).groupby(p["ticker"], sort=False).ffill()
    g = s.groupby(p["ticker"], sort=False)
    return np.column_stack([s, g.transform(lambda x: x.rolling(5).mean()), g.transform(lambda x: x.rolling(22).mean())])


def jump_lag(p: pd.DataFrame, k: int) -> np.ndarray:
    """`jump`, сдвинутый на k строк внутри бумаги (признак на дату t — из строк ≤ t)."""
    return p.groupby("ticker", sort=False)["jump"].shift(k).to_numpy(dtype=float)


def j_components(p: pd.DataFrame) -> pd.DataFrame:
    """j0 = J_t и лаги j5, j6, j8, j10, j12 (уровни, без степени; пропуск там, где лага ещё нет); индекс — как у панели."""
    cols = {"j0": p["jump"].to_numpy(dtype=float)}
    cols.update({f"j{k}": jump_lag(p, k) for k in LAGS})
    return pd.DataFrame(cols, index=p.index)


def design(p: pd.DataFrame) -> tuple:
    """(X без константы [RV_d, RV_w, RV_m, j0, j5, j6, j8, j10, j12 в степени λ], ok — окна и скачки конечны)."""
    raw = rv_windows(p)
    J = j_components(p).to_numpy(dtype=float)
    ok = np.isfinite(raw).all(axis=1) & np.isfinite(J).all(axis=1)
    return power(np.clip(np.nan_to_num(np.hstack([raw, J])), 0.0, None)), ok


def defect_pairs(p: pd.DataFrame, h: int) -> np.ndarray:
    """Дефектные пары горизонта h (только для исключения из обучения): окно из WIN_ROWS строк, оканчивающееся днём t, содержит дефектный день, либо строка t + h — дефектный день."""
    prev = p.groupby("ticker", sort=False)["close"].shift(1)
    with np.errstate(all="ignore"):
        day = (np.abs(np.log(p["close"].to_numpy(dtype=float) / prev.to_numpy(dtype=float))) > LN5)
    flag = np.zeros(len(p), bool)
    for ix in p.groupby("ticker", sort=False).indices.values():
        for j in np.flatnonzero(day[ix]):
            f = np.zeros(len(ix), bool)
            f[j:j + WIN_ROWS] = True
            if j - h >= 0:
                f[j - h] = True
            flag[ix[f]] = True
    return flag


def window_start(d: pd.Timestamp) -> pd.Timestamp:
    """Начало окна якоря D: D − 12 мес. − 62 мес."""
    return d - pd.DateOffset(months=12 + WIN_MONTHS)


def train_mask(date, tp, base: np.ndarray, d: pd.Timestamp) -> np.ndarray:
    """Правило K14 для якоря D = 01.01.y: дата пары в [window_start, D − 1 год), цель закрыта до D."""
    return base & (date >= np.datetime64(window_start(d))) & (date < np.datetime64(d - pd.DateOffset(years=1))) & (tp < np.datetime64(d))


def early_mask(date, tp, base: np.ndarray, d: pd.Timestamp) -> np.ndarray:
    """«Ранний старт»: все пары, цель которых закрыта до D."""
    return base & (tp < np.datetime64(d))


def filter_stats(yt: np.ndarray, tr: np.ndarray, ticker_rows: np.ndarray) -> tuple:
    """(min, max, mean) цели обучения бумаги и якоря — ТОЛЬКО по строкам обучения tr (ticker_rows — все строки бумаги; здесь не нужны)."""
    y = yt[tr]
    return float(y.min()), float(y.max()), float(y.mean())


def pit_check(date, tp, tr: np.ndarray, d: pd.Timestamp, rule: str) -> None:
    """Независимая от масок проверка (границы — арифметика месяцев): цель закрыта до D; у правила k14 дата раньше D − 1 год и не раньше начала окна."""
    if not len(tr):
        return
    tmax, dmax, dmin = pd.Timestamp(tp[tr].max()), pd.Timestamp(date[tr].max()), pd.Timestamp(date[tr].min())
    k = d.year * 12 + d.month - 1 - 12 - WIN_MONTHS
    lo = pd.Timestamp(k // 12, k % 12 + 1, 1)
    if tmax >= d or (rule == "k14" and (dmax >= pd.Timestamp(d.year - 1, 1, 1) or dmin < lo)):
        raise PitError(f"якорь {d.date()}, правило {rule}: обучение {dmin.date()}…{dmax.date()}, цель до {tmax.date()} вне границ")


def ols(X: np.ndarray, yt: np.ndarray, tr: np.ndarray) -> tuple:
    """(коэффициенты, полный ранг) регрессии yt на [X, 1] по строкам tr."""
    Z = np.column_stack([X[tr], np.ones(len(tr))])
    b, _, rank, _ = np.linalg.lstsq(Z, yt[tr], rcond=None)
    return b, int(rank) == Z.shape[1]


def predict(X: np.ndarray, b: np.ndarray, te: np.ndarray, stats: tuple, clip_col: tuple | None = None) -> tuple:
    """(прогноз в шкале формы после фильтра, флаг замены). clip_col = (номер, min, max): столбец строк te ограничен перед прогнозом (v0 варианта П2)."""
    Xt = X[te].copy()
    if clip_col is not None:
        Xt[:, clip_col[0]] = np.clip(Xt[:, clip_col[0]], clip_col[1], clip_col[2])
    with np.errstate(all="ignore"):
        z = np.column_stack([Xt, np.ones(len(te))]) @ b
    lo, hi, mean = stats
    bad = ~np.isfinite(z) | (z < lo) | (z > K_UP * hi)
    return np.where(bad, mean, z), bad


def to_f(z) -> np.ndarray:
    return np.clip(np.power(np.clip(np.asarray(z, dtype=float), 0.0, None), 1.0 / LAM), EPS, None)


def _fit_year(X, yt, tr, ix, clip_idx):
    """Подгонка бумаги на строках tr → (b, stats, clip_col) или None (мало пар / вырожденная матрица)."""
    if len(tr) < N_MIN:
        return None
    b, full = ols(X, yt, tr)
    if not full:
        return None
    cc = None if clip_idx is None else (clip_idx, float(X[tr, clip_idx].min()), float(X[tr, clip_idx].max()))
    return b, filter_stats(yt, tr, ix), cc


def forecast(p: pd.DataFrame, h: int, extra: np.ndarray | None = None) -> tuple:
    """Опора на ВСЕ строки панели (отсортирована по бумаге и дате). `extra` — линейные столбцы П2 (sn0, v0; последний — v0, ограничивается границами обучающих пар регрессии).
    Возвращает (кадр ticker, date, h, f, opora, repl, yakor, pravilo, n_par; опора = ln f; без регрессии — пропуск и `net`), сведения {(год, бумага): {правило, n, коэффициенты}}."""
    X, ok = design(p)
    if extra is not None:
        X = np.hstack([X, np.asarray(extra, dtype=float)])
    clip_idx = None if extra is None else X.shape[1] - 1
    raw = p[f"y{h}"].to_numpy(dtype=float)
    yt = power(np.clip(np.where(np.isfinite(raw), raw, 1.0), 0.0, None))
    date, tp, tk = p["date"].to_numpy(), p[f"tp{h}"].to_numpy(), p["ticker"].to_numpy()
    base = ok & np.isfinite(raw) & np.isfinite(yt) & ~pd.isna(tp) & ~defect_pairs(p, h)
    yr = p["date"].dt.year.to_numpy()
    f, repl, npar = np.full(len(p), np.nan), np.zeros(len(p), bool), np.zeros(len(p), int)
    rule, info = np.full(len(p), "net", dtype=object), {}
    groups = list(p.groupby("ticker", sort=False).indices.items())
    for y in np.unique(yr):
        d = pd.Timestamp(int(y), 1, 1)
        m1, m2 = train_mask(date, tp, base, d), early_mask(date, tp, base, d)
        for t, ix in groups:
            te = ix[(yr[ix] == y) & ok[ix]]
            if not len(te):
                continue
            for name, m in (("k14", m1), ("rannij", m2)):
                tr = ix[m[ix]]
                fit = _fit_year(X, yt, tr, ix, clip_idx)
                if fit is not None:
                    pit_check(date, tp, tr, d, name)
                    break
            else:
                continue
            z, bad = predict(X, fit[0], te, fit[1], fit[2])
            f[te], repl[te], rule[te], npar[te] = to_f(z), bad, name, len(tr)
            info[(int(y), t)] = {"pravilo": name, "n": len(tr), "coef": fit[0].tolist()}
    with np.errstate(all="ignore"):
        opora = np.log(f)
    fr = pd.DataFrame({"ticker": tk, "date": p["date"].to_numpy(), "h": np.int64(h), "f": f, "opora": opora, "repl": repl, "yakor": yr.astype(np.int64),
                       "pravilo": rule.astype(str), "n_par": npar.astype(np.int64)})
    return fr, info
