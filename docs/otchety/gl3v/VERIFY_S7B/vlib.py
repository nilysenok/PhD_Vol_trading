"""VERIFY_J10: независимая реализация HAR-J h22/h5 цикла C10. Модули gl3v не импортируются.
Источник: moex_volatility/data/features/features_all.parquet (rv, jump*), чтение с фильтром date <= 2026-02-27."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parents[3]
G = R / "data/regen/gl3v"
FEAT = R / "moex_volatility/data/features/features_all.parquet"
T17 = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")
JB = ["jump", "jump_annualized", "jump_lag1", "jump_lag5", "jump_lag22"]
CUT = {"dev": pd.Timestamp("2021-12-31"), "full": pd.Timestamp("2026-02-27")}
READ_MAX = pd.Timestamp("2026-02-27")
EPS = 1e-10
YEARS = {"dev": list(range(2017, 2022)), "full": list(range(2017, 2026))}
STEPS = {"dev": list(range(2017, 2022)), "full": list(range(2017, 2026))}  # шаги 2026 (01–03.02) в оценку не входят


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lg(a):
    return np.nan_to_num(np.log(np.clip(np.asarray(a, float), EPS, None)), nan=0.0, posinf=0.0, neginf=0.0)


def raw_file():
    df = pd.read_parquet(FEAT, columns=["date", "ticker", "rv"] + JB, filters=[("date", "<=", READ_MAX)])
    df["date"] = pd.to_datetime(df["date"])
    assert df["date"].max() <= READ_MAX
    return df


def load(scope, raw=None, fill=True):
    """Панель: медианное заполнение столбцов скачков (медиана по всем бумагам файла, даты <= 2017-12-31), отсечка, 17 бумаг, сортировка."""
    df = (raw if raw is not None else raw_file()).copy()
    if fill:
        tr = df[df["date"] <= pd.Timestamp("2017-12-31")]
        for c in JB:
            m = tr[c].median()
            df[c] = df[c].fillna(float(m) if pd.notna(m) else 0.0)
    df = df[(df["date"] <= CUT[scope]) & df["ticker"].isin(T17)].sort_values(["ticker", "date"]).reset_index(drop=True)
    return df


def rv_pos(df, subst=True):
    """RV с подстановкой последнего положительного значения бумаги (Д4)."""
    if not subst:
        return df["rv"]
    return df["rv"].where(df["rv"] > 0).groupby(df["ticker"], sort=False).ffill()


def feats(df, subst=True, js_mode="honest"):
    """Столбцы признаков (по строкам бумаги, кончающимся днём t). js_mode: honest | forward (окно с d+1) | whole (доля по всей выборке бумаги)."""
    s = rv_pos(df, subst)
    gs = s.groupby(df["ticker"], sort=False)
    w = gs.transform(lambda x: x.rolling(5).mean())
    m = gs.transform(lambda x: x.rolling(22).mean())
    F = pd.DataFrame({"x_d": lg(s), "x_w": lg(w), "x_m": lg(m)})
    for c in JB:
        F["l_" + c] = lg(df[c])
    J = df["jump"].fillna(0.0)
    if js_mode == "honest":
        num = J.groupby(df["ticker"], sort=False).transform(lambda x: x.rolling(22).sum())
        den = s.groupby(df["ticker"], sort=False).transform(lambda x: x.rolling(22).sum())
        F["js22"] = np.nan_to_num((num / den).to_numpy(float), nan=0.0)
    elif js_mode == "forward":  # окно [t, t+21]: заглядывает вперёд (мутант)
        def fw(x):
            return x[::-1].rolling(22).sum()[::-1]
        num = J.groupby(df["ticker"], sort=False).transform(fw)
        den = s.groupby(df["ticker"], sort=False).transform(fw)
        F["js22"] = np.nan_to_num((num / den).to_numpy(float), nan=0.0)
    elif js_mode == "whole":  # ΣJ/ΣRV по всей выборке бумаги (мутант)
        num = J.groupby(df["ticker"], sort=False).transform("sum")
        den = s.groupby(df["ticker"], sort=False).transform("sum")
        F["js22"] = (num / den).to_numpy(float)
    else:
        raise ValueError(js_mode)
    F["ok"] = np.isfinite(np.column_stack([s, w, m])).all(axis=1)
    return F


def targets(df, h):
    g = df.groupby("ticker", sort=False)
    return g["rv"].shift(-h).to_numpy(float), g["date"].shift(-h).to_numpy("datetime64[ns]")


def design(F, variant):
    """Матрица регрессоров варианта."""
    if variant == "B0":
        return F[["x_d", "x_w", "x_m"] + ["l_" + c for c in JB]].to_numpy(float)
    if variant in ("J1a", "Cjfe"):
        return F[["x_d", "x_w", "x_m", "l_jump"]].to_numpy(float)
    if variant == "J1b":
        return F[["x_d", "x_w", "x_m", "js22"]].to_numpy(float)
    if variant == "E1":
        return np.column_stack([F["x_d"], F["x_w"] + F["x_m"], F["l_jump"]])
    if variant == "K1":
        return F[["x_d", "x_w", "x_m", "l_jump"]].to_numpy(float)
    raise ValueError(variant)


def fe_lstsq(X, y, code, k):
    """МНК с фиктивными бумагами (как формулировка модели): [X, D] без общего свободного члена."""
    D = (code[:, None] == np.arange(k)[None, :]).astype(float)
    b, *_ = np.linalg.lstsq(np.hstack([X, D]), y, rcond=None)
    return b[:X.shape[1]], b[X.shape[1]:]


def fe_within(X, y, code, k):
    """То же через внутригрупповое преобразование (второй путь вычисления)."""
    cnt = np.bincount(code, minlength=k).astype(float)
    xm = np.column_stack([np.bincount(code, weights=X[:, j], minlength=k) / cnt for j in range(X.shape[1])])
    ym = np.bincount(code, weights=y, minlength=k) / cnt
    b, *_ = np.linalg.lstsq(X - xm[code], y - ym[code], rcond=None)
    return b, ym - xm @ b


def forecast(df, variant, h, scope, F=None, sig=False, way="lstsq", train_hook=None):
    """Прогнозы ln F шагов Y: обучение — пары (y известно, окна полные) с годом даты t < Y−1; тест — пары с годом даты Y.
    Возвращает кадр (date, ticker, rv, tp, lnf, s2, n_train, step, max_tp_train)."""
    F = feats(df) if F is None else F
    X = design(F, variant)
    y, tp = targets(df, h)
    yr = df["date"].dt.year.to_numpy()
    ok = F["ok"].to_numpy() & np.isfinite(y)
    tick = df["ticker"].to_numpy()
    codes = pd.Categorical(tick, categories=sorted(T17)).codes.astype(int)
    k = len(T17)
    out = []
    for Y in STEPS[scope]:
        tr = np.where(ok & (yr < Y - 1))[0]
        if train_hook is not None:
            tr = train_hook(tr, Y, yr, tp)
        te = np.where(ok & (yr == Y))[0]
        yt = np.log(y[tr] + EPS)
        fit = fe_lstsq if way == "lstsq" else fe_within
        b, a = fit(X[tr], yt, codes[tr], k)
        res = yt - (X[tr] @ b + a[codes[tr]])
        npar = X.shape[1] + len(np.unique(codes[tr]))
        s2 = float((res ** 2).sum() / (len(tr) - npar))
        lnf = X[te] @ b + a[codes[te]] + (s2 / 2 if sig else 0.0)
        out.append(pd.DataFrame({"date": df["date"].to_numpy()[te], "ticker": tick[te], "rv": y[te], "tp": tp[te], "lnf": lnf, "s2": s2,
                                 "n_train": len(tr), "step": Y, "max_tp_train": pd.Timestamp(tp[tr].max()), "b0": b[0]}))
    d = pd.concat(out, ignore_index=True)
    d["f"] = np.clip(np.exp(d["lnf"].to_numpy()), EPS, None)
    return d


# ---------- оценка ----------
def qlike(rv, f):
    r = rv / f
    return r - np.log(r) - 1.0


def common_L(frames: dict, scope):
    """Общие ключи (rv > 0, год в окне), потери QLIKE каждого ряда."""
    keys = None
    for n, d in frames.items():
        k = pd.MultiIndex.from_frame(d[d["rv"] > 0][["date", "ticker"]])
        keys = k if keys is None else keys.intersection(k)
    L = None
    for n, d in frames.items():
        e = d.set_index(["date", "ticker"]).loc[keys, ["rv", "f"]]
        e[n] = qlike(e["rv"].to_numpy(), e["f"].to_numpy())
        e = e[[n]] if L is not None else e[["rv", n]]
        L = e if L is None else L.join(e)
    L = L.reset_index()
    L["year"] = L["date"].dt.year
    return L[L["year"].isin(YEARS[scope])].sort_values(["date", "ticker"]).reset_index(drop=True)


def m17(L, col, years=None):
    sub = L if years is None else L[L["year"].isin(years)]
    t = sub.groupby("ticker")[col].mean()
    assert len(t) == 17
    return float(t.mean())


def m17_year(L, col):
    return {int(y): float(g.groupby("ticker")[col].mean().mean()) for y, g in L.groupby("year")}


def boot_own(L, a, b, block, B=2000, seed=2811):
    """Свой стационарный блочный бутстрап (циркулярный) по датам; по одной выборке за итерацию. Λ* = 100(М17_a*/М17_b* − 1)."""
    dates = np.sort(L["date"].unique())
    tk = np.sort(L["ticker"].unique())
    r = np.searchsorted(dates, L["date"].to_numpy())
    c = np.searchsorted(tk, L["ticker"].to_numpy())
    T = len(dates)
    A, Bm, P = np.zeros((T, 17)), np.zeros((T, 17)), np.zeros((T, 17))
    A[r, c], Bm[r, c], P[r, c] = L[a].to_numpy(), L[b].to_numpy(), 1.0
    rng = np.random.default_rng(seed)
    lam = np.empty(B)
    pos = np.arange(T)
    for i in range(B):
        newb = rng.random(T) < 1.0 / block
        newb[0] = True
        st = rng.integers(T, size=T)
        last = np.maximum.accumulate(np.where(newb, pos, 0))
        idx = (st[last] + pos - last) % T
        wgt = np.bincount(idx, minlength=T).astype(float)
        cnt = wgt @ P
        lam[i] = 100.0 * (((wgt @ A) / cnt).mean() / ((wgt @ Bm) / cnt).mean() - 1.0)
    return lam


def boot_stream(L, a, b, block, B=2000, seed=2811, chunk=500):
    """Бутстрап с порядком обращений к генератору, объявленным в `stat/boot.py` (пачки по 500, random(B,T) затем integers(0,T,(B,T))): воспроизводит число автора."""
    dates = np.sort(L["date"].unique())
    tk = np.sort(L["ticker"].unique())
    r = np.searchsorted(dates, L["date"].to_numpy())
    c = np.searchsorted(tk, L["ticker"].to_numpy())
    T = len(dates)
    A, Bm, P = np.zeros((T, 17)), np.zeros((T, 17)), np.zeros((T, 17))
    A[r, c], Bm[r, c], P[r, c] = L[a].to_numpy(), L[b].to_numpy(), 1.0
    rng = np.random.default_rng(seed)
    pos = np.arange(T)
    lam = []
    for s in range(0, B, chunk):
        n = min(chunk, B - s)
        new = rng.random((n, T)) < 1.0 / block
        new[:, 0] = True
        start = rng.integers(0, T, size=(n, T))
        last = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
        idx = (np.take_along_axis(start, last, axis=1) + (pos - last)) % T
        W = np.stack([np.bincount(row, minlength=T) for row in idx]).astype(float)
        cnt = W @ P
        lam.append(100.0 * (((W @ A) / cnt).mean(axis=1) / ((W @ Bm) / cnt).mean(axis=1) - 1.0))
    return np.concatenate(lam)


# ---------- калибровка уровня (24) ----------
MINP = 60
HL = 126


def _closed_cum(d, xs):
    """d — вектор: tp пар; xs — матрица признаков пар. Возвращает функцию: даты запроса -> (n закрытых пар, суммы)."""
    o = np.argsort(d, kind="stable")
    cs = np.vstack([np.zeros((1, xs.shape[1])), np.cumsum(xs[o], axis=0)])
    ds = d[o]
    return lambda q: (lambda n: (n, cs[n]))(np.searchsorted(ds, q, side="right"))


def kl_factor(fr, kl):
    """Множитель c строки по закрытым парам t⁺ <= d (окно — весь кадр ряда с 2017); n < 60 → 1."""
    y, f = fr["rv"].to_numpy(float), fr["f"].to_numpy(float)
    good = (y > 0) & (f > 0) & np.isfinite(y) & np.isfinite(f)
    d = fr["date"].to_numpy("datetime64[ns]")
    tp = fr["tp"].to_numpy("datetime64[ns]")
    if kl in ("KL6", "KL6b"):
        grid = np.unique(np.concatenate([d, tp]))
        kt = np.searchsorted(grid, tp[good])
        ratio = y[good] / f[good]
        e = np.log(ratio) if kl == "KL6" else ratio
        ae = np.bincount(kt, weights=e, minlength=len(grid))
        an = np.bincount(kt, minlength=len(grid)).astype(float)
        lam = 0.5 ** (1.0 / HL)
        m = np.ones(len(grid))
        s = w = cnt = 0.0
        for k in range(len(grid)):
            s, w, cnt = lam * s + ae[k], lam * w + an[k], cnt + an[k]
            if cnt >= MINP:
                m[k] = np.exp(s / w) if kl == "KL6" else s / w
        return m[np.searchsorted(grid, d)]
    e = np.log(y[good] / f[good])
    if kl == "KL1":
        q = _closed_cum(tp[good], np.column_stack([e, e * e]))(d)
        n = q[0].astype(float)
        nn = np.maximum(n, 2.0)
        var = np.maximum((q[1][:, 1] - q[1][:, 0] ** 2 / nn) / (nn - 1.0), 0.0)
        c = np.exp(var / 2.0)
    elif kl in ("KL2", "KL3"):
        q = _closed_cum(tp[good], (y[good] / f[good])[:, None])(d)
        n = q[0].astype(float)
        c = q[1][:, 0] / np.maximum(n, 2.0)
    else:
        raise ValueError(kl)
    return np.where(n >= MINP, c, 1.0)


def calibrated(fr, kl):
    if kl == "KL0":
        return fr
    return fr.assign(f=fr["f"].to_numpy() * kl_factor(fr, kl))


ORDER = ("KL1", "KL2", "KL3", "KL5", "KL4", "KL6", "KL6b")


def nw_p1(x, lag):
    """Односторонний p «ряд x > 0»: t Ньюи–Уэста (Бартлетт, γ_k по подвыборкам с ddof=1), нормальное распределение."""
    from scipy import stats
    x = np.asarray(x, float)
    v = float(np.var(x, ddof=1))
    for k in range(1, lag + 1):
        a, b = x[k:], x[:-k]
        v += 2 * (1 - k / (lag + 1)) * float(np.sum((a - a.mean()) * (b - b.mean())) / (len(a) - 1))
    t = x.mean() / np.sqrt(v / len(x))
    return float(t), float(stats.norm.sf(t))


def rule24(base, alt, h, scope="dev"):
    """Показатели правила (24) alt против base (КЛ0): снижение М17 %, лет лучше, p DM."""
    L = common_L({"b": base, "a": alt}, scope)
    qa, qb = m17(L, "a"), m17(L, "b")
    ya, yb = m17_year(L, "a"), m17_year(L, "b")
    n = L.groupby("ticker")["a"].transform("size").to_numpy(float)
    z = pd.Series((L["b"] - L["a"]).to_numpy() / (17 * n), index=L["date"].to_numpy()).groupby(level=0).sum().sort_index()
    t, p = nw_p1(z.to_numpy(), max(h - 1, 1))
    rel = (1.0 - qa / qb) * 100.0
    yb_n = int(sum(ya[y] < yb[y] for y in ya))
    return {"M17": qa, "M17_KL0": qb, "rel_pct": rel, "years_better": yb_n, "dm_t": t, "dm_p1": p, "accepted": bool(rel >= 0.5 and yb_n >= 3 and p < 0.10)}


def choose_kl(rows):
    ok = {v: r for v, r in rows.items() if r["accepted"]}
    if not ok:
        return "KL0"
    best = min(r["M17"] for r in ok.values())
    for v in ORDER:
        if v in ok and ok[v]["M17"] <= best * 1.005:
            return v
    return "KL0"


def read_author(path):
    d = pd.read_parquet(G / path)
    d["date"] = pd.to_datetime(d["date"])
    return d
