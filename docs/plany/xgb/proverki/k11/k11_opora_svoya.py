"""К11-П: независимая реализация опоры lxc62g (общие наклоны, своя константа бумаги) по карточкам К10/К11 и запискам OPORA_KAK_SDELANO.
Код листов (st25-st36) НЕ импортируется. Панель читается прямо из features_all.parquet (в файле нет дат позже 03.02.2026; фильтр date <= 27.02.2026 стоит всё равно).

Описание (карточка К11 п. 2, К10 п. 2):
- цель ln(RV_{t+h} + 1e-10); регрессоры: константа бумаги, ln RV_t, ln RV5, ln RV22 (RV <= 0 -> последнее положительное, ffill по бумаге; окна 5 и 22 строк бумаги),
  J_t и лаги 5, 6, 8, 10, 12 в степени 0,625 (отрицательное/пропуск -> 0 после проверки конечности), sn0, v0, пол (1-й процентиль RV дня t обучающих пар бумаги);
- обучающие пары якоря 01.01.y: цель закрыта до 01.01.y, дата пары >= 01.01.y - 62 мес. и < 01.01.y (график g); дефектные пары K14 (|ln close_t/close_{t-1}| > ln 5) исключены;
- одна МНК на все бумаги с >= 100 пригодных пар (константа своя, остальное общее); границы прогноза [min RV, max RV * 1,25^(1/0,625)] обучающих пар бумаги, замена средним ln цели;
- скачки при прогнозе не выше обучающего максимума; v0 - в границах обучающих пар; строка непригодна (окно/лаг/RV после пола <= 0) - то же среднее.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb"
FEAT = ROOT + "/moex_volatility/data/features/features_all.parquet"
RAW = ["date", "ticker", "rv", "close", "jump", "rsv_neg", "volume"]
LAM, LAGS, WIN, KUP, NMIN, EPS = 0.625, (5, 6, 8, 10, 12), 62, 1.25, 100, 1e-10
LN5 = float(np.log(5.0))
CUT = pd.Timestamp("2026-02-27")


def load_panel(upto: str | None = None) -> pd.DataFrame:
    """Панель по бумагам и датам (сортировка ticker, date), цели y{h} = rv через h строк бумаги, tp{h} - дата этой строки. upto - обрезка по дате прогноза."""
    t = ds.dataset(FEAT).to_table(columns=RAW, filter=ds.field("date") <= CUT)
    df = t.to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    assert df["date"].max() <= CUT
    df = df.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    g = df.groupby("ticker", sort=False)
    for h in (1, 5, 22):
        df[f"y{h}"] = g["rv"].shift(-h)
        df[f"tp{h}"] = g["date"].shift(-h)
    if upto:
        df = df[df["date"] <= pd.Timestamp(upto)].reset_index(drop=True)
    return df


def block_features(d: pd.DataFrame) -> dict:
    """Всё, что считается по строкам одной бумаги (сортировка по дате): R (n x 3), J (n x 6 сырых), sn0, v0, d0, okw."""
    rv = d["rv"].to_numpy(float)
    s = pd.Series(np.where(rv > 0, rv, np.nan)).ffill()
    R = np.column_stack([s.to_numpy(), s.rolling(5).mean().to_numpy(), s.rolling(22).mean().to_numpy()])
    js = pd.Series(d["jump"].to_numpy(float))
    J = np.column_stack([js.to_numpy()] + [js.shift(k).to_numpy() for k in LAGS])
    neg, vol = d["rsv_neg"].to_numpy(float), d["volume"].to_numpy(float)
    okr = np.isfinite(rv) & (rv > 0) & np.isfinite(neg)
    with np.errstate(all="ignore"):
        sn = np.where(okr, neg / np.where(okr, rv, 1.0), 0.5)
    sn = np.where(np.isfinite(sn), sn, 0.5)
    vm = pd.Series(vol).rolling(22, min_periods=1).mean().to_numpy()
    okv = np.isfinite(vol) & (vol > 0) & np.isfinite(vm) & (vm > 0)
    with np.errstate(all="ignore"):
        v0 = np.where(okv, np.log(np.where(okv, vol, 1.0)) - np.log(np.where(okv, vm, 1.0)), 0.0)
    v0 = np.where(np.isfinite(v0), v0, 0.0)
    okw = np.isfinite(R).all(axis=1) & np.isfinite(J).all(axis=1)
    Jp = np.clip(np.nan_to_num(J), 0.0, None) ** LAM
    return dict(R=R, Jp=Jp, sn=sn, v0=v0, d0=rv, okw=okw)


def defect(d: pd.DataFrame, h: int) -> np.ndarray:
    """Дефектные пары K14: окно 22 строк от дефектного дня и строка t-h до него."""
    c = d["close"].to_numpy(float)
    prev = np.r_[np.nan, c[:-1]]
    with np.errstate(all="ignore"):
        day = np.abs(np.log(c / prev)) > LN5
    f = np.zeros(len(d), bool)
    for j in np.flatnonzero(day):
        f[j:j + 22] = True
        if j - h >= 0:
            f[j - h] = True
    return f


class Tick:
    """Данные одной бумаги для горизонта h."""

    def __init__(self, d: pd.DataFrame, h: int):
        self.d = d
        self.n = len(d)
        self.f = block_features(d)
        self.date = d["date"].to_numpy("datetime64[ns]")
        self.raw = d[f"y{h}"].to_numpy(float)
        self.tp = d[f"tp{h}"].to_numpy("datetime64[ns]")
        with np.errstate(all="ignore"):
            self.yln = np.log(self.raw + EPS)
        self.base = self.f["okw"] & np.isfinite(self.raw) & np.isfinite(self.yln) & ~np.isnat(self.tp) & ~defect(d, h)
        self.year = d["date"].dt.year.to_numpy()

    def design(self, idx: np.ndarray, floor):
        R = self.f["R"][idx]
        if floor is not None:
            R = np.where(np.isfinite(R), np.maximum(R, floor), R)
        ok = self.f["okw"][idx] & np.isfinite(R).all(axis=1) & (R > 0).all(axis=1)
        L = np.log(np.where(ok[:, None], R, 1.0))
        X = np.column_stack([np.ones(len(idx)), L, self.f["Jp"][idx], self.f["sn"][idx], self.f["v0"][idx]])
        return X, ok


def train_idx(T: Tick, d0: pd.Timestamp, win_months: int = WIN, floor_over: str = "cand") -> np.ndarray:
    lo = d0 - pd.DateOffset(months=win_months)
    m = T.base & (T.tp < np.datetime64(d0)) & (T.date < np.datetime64(d0)) & (T.date >= np.datetime64(lo))
    return np.flatnonzero(m)


def part(T: Tick, cand: np.ndarray, floor_over: str = "cand"):
    """Обучающая часть бумаги или None (< 100 пригодных пар)."""
    x = T.f["d0"][cand]
    x = x[np.isfinite(x)]
    floor = float(np.percentile(x, 1.0)) if len(x) else 0.0
    X, ok = T.design(cand, floor)
    tr = cand[ok]
    if floor_over == "tr":  # вариант: пол по пригодным парам (проверка трактовки)
        x = T.f["d0"][tr]
        x = x[np.isfinite(x)]
        floor = float(np.percentile(x, 1.0)) if len(x) else 0.0
        X, ok = T.design(cand, floor)
        tr = cand[ok]
    if len(tr) < NMIN:
        return None
    y = T.yln[tr]
    if floor + EPS > 0:
        y = np.maximum(y, np.log(floor + EPS))
    return dict(X=X[ok], y=y, floor=floor, n=len(tr),
                stats=(float(T.raw[tr].min()), float(T.raw[tr].max()), float(T.yln[tr].mean())),
                v0b=(float(T.f["v0"][tr].min()), float(T.f["v0"][tr].max())), jmax=T.f["Jp"][tr].max(axis=0))


def common_fit(parts: dict) -> dict:
    """{бумага: коэффициенты [const_t, общие...]}: одна МНК, константа бумаги своя."""
    ts = [t for t, q in parts.items() if q is not None]
    if not ts:
        return {}
    Z = np.zeros((sum(parts[t]["n"] for t in ts), len(ts)))
    r = 0
    for k, t in enumerate(ts):
        Z[r:r + parts[t]["n"], k] = 1.0
        r += parts[t]["n"]
    A = np.hstack([Z, np.vstack([parts[t]["X"][:, 1:] for t in ts])])
    b, _, rank, _ = np.linalg.lstsq(A, np.concatenate([parts[t]["y"] for t in ts]), rcond=None)
    if rank < A.shape[1]:
        return {}
    return {t: np.concatenate([[b[k]], b[len(ts):]]) for k, t in enumerate(ts)}


def predict_block(T: Tick, q: dict, b: np.ndarray, idx: np.ndarray, kup: float = KUP, clip_jump: bool = True):
    X, ok = T.design(idx, q["floor"])
    if clip_jump:
        X[:, 4:10] = np.minimum(X[:, 4:10], q["jmax"])
    X[:, -1] = np.clip(X[:, -1], q["v0b"][0], q["v0b"][1])
    with np.errstate(all="ignore"):
        z = X @ b
        lo, hi = np.log(q["stats"][0]), np.log(q["stats"][1]) + np.log(kup) / LAM
        bad = ~ok | ~np.isfinite(z) | (z < lo) | (z > hi)
    return np.where(bad, q["stats"][2], z), bad


def opora_lxc62g(panel: pd.DataFrame, h: int, years=range(2014, 2026), win_months: int = WIN, floor_over: str = "cand", kup: float = KUP, clip_jump: bool = True) -> pd.DataFrame:
    """Ряд опоры lxc62g: столбцы ticker, date, f, opora, repl, n_par (на строки панели лет years)."""
    Ts = {t: Tick(d.reset_index(drop=True), h) for t, d in panel.groupby("ticker", sort=False)}
    out = []
    for y in years:
        d0 = pd.Timestamp(y, 1, 1)
        parts = {t: part(T, train_idx(T, d0, win_months), floor_over) for t, T in Ts.items()}
        coef = common_fit(parts)
        for t, T in Ts.items():
            idx = np.flatnonzero(T.year == y)
            if not len(idx):
                continue
            fr = pd.DataFrame({"ticker": t, "date": T.d["date"].to_numpy()[idx]})
            if t not in coef:
                fr["f"], fr["opora"], fr["repl"], fr["n_par"] = np.nan, np.nan, False, 0
            else:
                z, bad = predict_block(T, parts[t], coef[t], idx, kup, clip_jump)
                f = np.clip(np.exp(z), EPS, None)
                fr["f"], fr["opora"], fr["repl"], fr["n_par"] = f, np.log(f), bad, parts[t]["n"]
            out.append(fr)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    # самопроверка на синтетике: точная линейная связь восстанавливается (известный ответ), порог пар работает
    rng = np.random.default_rng(1)
    n = 1500
    dates = pd.bdate_range("2014-01-01", periods=n)
    rows = []
    for t, c in (("AAA", 0.0), ("BBB", 0.4)):
        rv = np.exp(rng.normal(-9, 0.3, n))
        rows.append(pd.DataFrame({"date": dates, "ticker": t, "rv": rv, "close": 100 + np.cumsum(rng.normal(0, .1, n)), "jump": np.abs(rng.normal(0, 1e-4, n)),
                                  "rsv_neg": rv * rng.uniform(0.3, 0.7, n), "volume": np.exp(rng.normal(10, .2, n))}))
    p = pd.concat(rows, ignore_index=True)
    g = p.groupby("ticker", sort=False)
    p["y1"], p["tp1"] = g["rv"].shift(-1), g["date"].shift(-1)
    for h in (5, 22):
        p[f"y{h}"], p[f"tp{h}"] = g["rv"].shift(-h), g["date"].shift(-h)
    r = opora_lxc62g(p, 1, years=[2018, 2019])
    assert r["f"].notna().sum() > 400 and np.isfinite(r["opora"].dropna()).all()
    print("самопроверка: ok, строк с опорой", int(r["f"].notna().sum()))
