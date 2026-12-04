"""HARJ-K3: движок оценки по тикерам (карточка круга 3, разд. 2–3, 5). Для бумаги i и якоря Y — своя регрессия (17 на горизонт и якорь), МНК lstsq по строкам только этой бумаги; прогноз F = exp(ŷ) без поправки (ln),
ŷ² (корень), ŷ (уровни; фильтр по цели обучения СВОЕЙ бумаги и якоря). Обучение якоря Y (`diss`): дата пары ≤ 31.12.(Y−2) и цель t⁺ раньше 1 января Y; L2 — все закрытые пары t⁺ ≤ 31.12.(Y−1); S4-k — окно по дате в k лет.
Дефектные пары (правило круга 2, окно 23 строки у пятискачковых ступеней, разд. 5) исключаются только из обучения. Режим `pool` — контроль воспроизведения готовых рядов проекта (пул, `t1.fit`), не ступень.
Чужие модули (`t1.feat`, `t1.fit`, `harj_k2.defect`, `harj_h1.calc`) только импортируются."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.harj_h1 import calc as K1
from models_v2.gl3v.harj_k2 import defect
from models_v2.gl3v.t1 import feat, fit
from models_v2.gl3v.t1s5 import calc as C5

from . import k3_spec as S

_PANELS: dict = {}


class Inadmissible(Exception):
    """Ступень не допущена: у бумаги на якоре меньше n_min пар или вырожденная матрица (подмены пулом нет)."""


class PitError(Exception):
    """Обучающая пара якоря не закрыта к его началу."""


def load_panel(scope: str, fill: str | None = None) -> pd.DataFrame:
    """Панель до 31.12.2025 (цели считаются ДО отсечки: RV января 2026 — только цели строк конца 2025). fill=None — обучение без строк, заполненных медианой."""
    if (scope, fill) not in _PANELS:
        p = data.load(scope, "diss", fill=fill)
        p = p[p["date"] <= pd.Timestamp(S.LAST_DATE)]
        cols = ["date", "ticker", "rv", "close", *feat.JB] + [f"{k}{h}" for k in ("y", "yc", "tp") for h in S.HORIZONS]
        _PANELS[(scope, fill)] = p[cols].reset_index(drop=True)
    return _PANELS[(scope, fill)]


def scan_days(p: pd.DataFrame) -> pd.DataFrame:
    return defect.scan(p, S.LAST_DATE)


def rv_raw(p: pd.DataFrame, nov: bool) -> np.ndarray:
    """(d, w, m) в уровнях. Пересекающиеся окна — `feat.rv_block` (кончаются днём t); S5 — день t, среднее строк t−1…t−4, среднее строк t−5…t−21."""
    if not nov:
        return np.column_stack(feat.rv_block(p, "d0"))
    s = feat.rv_pos(p)[0]
    g = s.groupby(p["ticker"], sort=False)
    w = g.transform(lambda x: x.rolling(4).mean().shift(1))
    m = g.transform(lambda x: x.rolling(17).mean().shift(5))
    return np.column_stack([s, w, m])


def design(p: pd.DataFrame, st: S.St) -> tuple:
    """(X без константы, ok): ln RV окон и ln J (сторож 1e-10) / корни / уровни; L3 — ln RV и J в уровнях. ok — окна и нужные столбцы скачков конечны (без заполнения медианой)."""
    raw = rv_raw(p, st.nov)
    J = p[feat.JB[:st.nj]].to_numpy(dtype=float) if st.nj else np.zeros((len(p), 0))
    ok = np.isfinite(raw).all(axis=1) & np.isfinite(J).all(axis=1)
    if st.form == "ln":
        X = np.hstack([feat.lg(raw), np.nan_to_num(J) if st.jlvl else feat.lg(J)])
    else:
        A = np.hstack([raw, J])
        X = np.sqrt(np.clip(np.nan_to_num(A), 0.0, None)) if st.form == "sqrt" else np.nan_to_num(A)
    return X, ok


def target_form(y, form: str) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    return {"ln": lambda: np.log(y + S.EPS), "sqrt": lambda: np.sqrt(y), "lvl": lambda: y}[form]()


def to_f(z: np.ndarray, form: str) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return np.clip(np.exp(z) if form == "ln" else (z ** 2 if form == "sqrt" else z), S.EPS, None)


def defect_flags(p: pd.DataFrame, days: pd.DataFrame, st: S.St, h: int) -> np.ndarray:
    """Дефектные пары (по строкам панели): окно регрессоров из `win_rows` строк, оканчивающееся днём t, содержит дефектный день, либо цель — строка t + h (L1: строки t+1…t+h) — дефектный день."""
    flag = np.zeros(len(p), bool)
    for t, ix in p.groupby("ticker", sort=False).indices.items():
        dts = p["date"].to_numpy()[ix]
        for j in np.flatnonzero(np.isin(dts, days.loc[days["ticker"] == t, "date"].to_numpy())):
            f = np.zeros(len(ix), bool)
            f[j:j + st.win_rows] = True
            if st.mean:
                f[max(j - h, 0):j] = True
            elif j - h >= 0:
                f[j - h] = True
            flag[ix[f]] = True
    return flag


def train_end(a: int) -> pd.Timestamp:
    return pd.Timestamp(a - 2, 12, 31)


def train_mask(st: S.St, a: int, date, tp, base: np.ndarray) -> np.ndarray:
    """Строки обучения якоря a (до исключения дефектных пар). diss: дата ≤ 31.12.(a−2), окно k лет — дата строго позже границы минус k лет; L2: t⁺ ≤ 31.12.(a−1)."""
    if st.closed:
        return base & (tp <= np.datetime64(pd.Timestamp(a - 1, 12, 31)))
    m = base & (date <= np.datetime64(train_end(a)))
    if st.window:
        m &= date > np.datetime64(train_end(a) - pd.DateOffset(years=st.window))
    return m


def pit_check(st: S.St, a: int, date, tp, m: np.ndarray) -> dict:
    """Независимая от маски проверка закрытости (границы записаны литералами): иначе PitError. Возвращает наибольшие дата и t⁺ обучения."""
    if not m.any():
        return {"max_date": None, "max_tp": None}
    d, t = pd.Timestamp(date[m].max()), pd.Timestamp(tp[m].max())
    if st.closed:
        bad = t > pd.Timestamp(a - 1, 12, 31)
    else:
        bad = d > pd.Timestamp(a - 2, 12, 31) or t >= pd.Timestamp(a, 1, 1)
    if bad:
        raise PitError(f"{st.id} якорь {a}: обучение до {d.date()} (t⁺ {t.date()}) не закрыто")
    return {"max_date": str(d.date()), "max_tp": str(t.date())}


def ols(Z: np.ndarray, y: np.ndarray) -> tuple:
    b, _, rank, _ = np.linalg.lstsq(Z, y, rcond=None)
    return b, int(rank), float(np.linalg.cond(Z))


def filt(z: np.ndarray, lo: float, hi: float, mean: float) -> tuple:
    """Фильтр S3*: прогноз вне [lo, hi] цели обучения СВОЕЙ бумаги и якоря (или не конечный) → среднее этой цели."""
    return K1.filter_levels(z, lo, hi, mean)


def _fit_ticker(X, yt, tr, te, tk, t, form, a, st) -> tuple:
    i = tr[tk[tr] == t]
    if len(i) < S.N_MIN:
        raise Inadmissible(f"{st.id}: {t} якорь {a}: {len(i)} пар < {S.N_MIN}")
    Z = np.column_stack([X[i], np.ones(len(i))])
    b, rank, cond = ols(Z, yt[i])
    if rank < Z.shape[1]:
        raise Inadmissible(f"{st.id}: {t} якорь {a}: ранг {rank} < {Z.shape[1]}")
    j = te[tk[te] == t]
    z, repl = np.column_stack([X[j], np.ones(len(j))]) @ b, np.zeros(len(j), bool)
    if form != "ln":
        z, repl = filt(z, float(yt[i].min()), float(yt[i].max()), float(yt[i].mean()))
    return j, z, repl, {"n": int(len(i)), "cond": cond, "rank": rank, "coef": b.tolist(), "repl": int(repl.sum())}


def _fit_pool(X, yt, tr, te, tk, form) -> tuple:
    mod = fit.fit(X[tr], yt[tr], tk[tr], "pool", None)
    z, repl = fit.predict(mod, X[te], tk[te]), np.zeros(len(te), bool)
    if form != "ln":
        z, repl = filt(z, float(yt[tr].min()), float(yt[tr].max()), float(yt[tr].mean()))
    return te, z, repl, {"n": int(len(tr)), "coef": np.append(mod["pool"][0], mod["pool"][1]).tolist(), "repl": int(repl.sum())}


def forecast(p: pd.DataFrame, st: S.St, h: int, scope: str, *, mode: str = "ticker", k_anchor: int = 1, excl: bool = True) -> tuple:
    """Кадр прогнозов (date, ticker, rv, f, tp, repl, step, n_train) и сведения якорей {a: {бумага: …, '_pit': …}}. mode 'ticker' — ступень; 'pool' — контроль (якорь a = anchor(Y, k_anchor))."""
    X, ok = design(p, st)
    ytr_raw = p[f"yc{h}" if st.mean else f"y{h}"].to_numpy(dtype=float)
    yt = target_form(np.where(np.isfinite(ytr_raw), ytr_raw, 1.0), st.form)
    date, tp, tk, yr = p["date"].to_numpy(), p[f"tp{h}"].to_numpy(), p["ticker"].to_numpy(), p["date"].dt.year.to_numpy()
    base = ok & np.isfinite(ytr_raw) & np.isfinite(yt) & ~pd.isna(tp)
    if excl:
        base &= ~defect_flags(p, scan_days(p), st, h)
    evalm = np.isfinite(p[f"y{h}"].to_numpy(dtype=float))
    years = S.DEV_YEARS if scope == "dev" else S.FULL_YEARS
    cache, info, rows = {}, {}, []
    for y in years:
        a = y if mode == "ticker" else C5.anchor(y, k_anchor)
        te = np.flatnonzero((yr == y) & evalm)
        if not len(te):
            continue
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        if a not in cache:
            m = train_mask(st, a, date, tp, base)
            pit = pit_check(st, a, date, tp, m)
            cache[a] = (np.flatnonzero(m), pit)
        tr, pit = cache[a]
        parts = [_fit_ticker(X, yt, tr, te, tk, t, st.form, a, st) for t in S.TICKERS] if mode == "ticker" else [_fit_pool(X, yt, tr, te, tk, st.form)]
        info.setdefault(a, {"_pit": pit})
        for j, z, repl, meta in parts:
            if mode == "ticker":
                info[a][tk[j[0]]] = meta
            n_tr = meta["n"]
            rows.append(pd.DataFrame({"date": date[j], "ticker": tk[j], "rv": p[f"y{h}"].to_numpy()[j], "f": to_f(z, st.form), "tp": p[f"tp{h}"].to_numpy()[j], "repl": repl, "step": y, "n_train": n_tr}))
    out = pd.concat(rows, ignore_index=True).sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    return out, info


def excluded_counts(p: pd.DataFrame, st: S.St, h: int, days: pd.DataFrame) -> dict:
    """Число дефектных пар (с целью и полными окнами) и сколько их среди строк оценки 2017–2025 (обязано быть 0)."""
    X, ok = design(p, st)
    flag = defect_flags(p, days, st, h) & ok & np.isfinite(p[f"y{h}"].to_numpy(dtype=float))
    ev = p["date"].dt.year.between(2017, 2025).to_numpy()
    return {"pairs": int(flag.sum()), "in_eval": int((flag & ev).sum())}
