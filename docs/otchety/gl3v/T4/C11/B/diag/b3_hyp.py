"""C11-B, потолки гипотез h5 на dev (arhitektor, Р7-ARH-B; просмотр (71), «потолок» — до регистрации).

Гипотезы (формулы — ARH11_B разд. 3, C11_CARD_h5):
- H1 «уровень от ядра, время от ML» (P5T): ln F = ln F⁰ + ½·(ℓ − m̄_W(ℓ)), ℓ = ln L − ln F⁰, m̄_W — среднее ℓ за W строк бумаги ≤ d (без y).
  Плато соседей W ∈ {126, 252, 504, расширяющееся}; к F5c — F5T = P5T + ⅓·(η − m̄(η)), η = ln HH½ − ln P5½.
- H2 линейный пул (пул в уровнях, согласованный с QLIKE): F = ½(F⁰ + L); степенное среднее p ∈ {0,5; 1; 2}.
- H3 страховка напряжения рынка: ln F = ln P5½ + θ·z_d, z — PIT-стандартизованный индекс (RVI к своей средней за 252 дня; падение IMOEX за 5 дней;
  ускорение RV IMOEX), θ ≥ 0 — годовая переоценка по закрытым парам под мини-R (3 блока, эмбарго 5, θ = 0 в сетке).
- H4 медленный якорь: ln F = (1 − a)·ln P5½ + a·ln(c·Ā₂₅₀), Ā₂₅₀ — средняя RV бумаги за 250 строк ≤ d, c — PIT-калибровка по закрытым парам.
- H5 устойчивый (min-max по годам) вес F⁰ ↔ L против веса по средней потере — годовая переоценка.
Устойчивость (У1–У4) печатается у каждой строки к её базе: лет лучше из 4 активных (2018–2021), худший год, бумаг,
Δ без 10 худших дат базы в каждом году, Δ на 1 % худших дат базы (шоковые даты).
Запуск из корня копии: python3 -W ignore docs/otchety/gl3v/T4/C11/B/diag/b3_hyp.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b_common as B  # noqa: E402

d = B.dev()
y, h = d["y"].to_numpy(), 5
lf0, ll, p5, f5c, hh = (d[c].to_numpy() for c in ("lf0", "ll", "p5", "f5c", "hh"))
tk = d["ticker"].to_numpy()
dt = d["date"].to_numpy()
tp = d["tp"].to_numpy()
yr = d["year"].to_numpy()
ACT = (2018, 2019, 2020, 2021)


def trail(v, n, minp=60):
    s = pd.Series(v)
    g = s.groupby(tk)
    r = g.transform(lambda x: x.expanding(min_periods=minp).mean()) if n is None else g.transform(lambda x: x.rolling(n, min_periods=minp).mean())
    return r.fillna(0.0).to_numpy()


def robust(base, alt):
    """У1–У4 к базе: лет лучше из 4 активных / худший год %; бумаг; Δ % без 10 худших дат базы в году; Δ % на 1 % худших дат базы."""
    lb, la = B.qlike(y, base), B.qlike(y, alt)
    yrs = {Y: 100 * (1 - B.m17(d, la, yr == Y) / B.m17(d, lb, yr == Y)) for Y in ACT}
    nt = sum(la[tk == t].mean() < lb[tk == t].mean() for t in np.unique(tk))
    dd = pd.Series(lb).groupby(dt).sum()
    di = dd.index.values.astype("datetime64[ns]")
    worst = []
    for Y in ACT:
        s = dd[pd.DatetimeIndex(di).year == Y].sort_values(ascending=False)
        worst += list(s.index.values.astype("datetime64[ns]")[:10])
    mw = np.isin(dt.astype("datetime64[ns]"), np.array(worst))
    top = dd.sort_values(ascending=False).index.values.astype("datetime64[ns]")[: max(1, len(dd) // 100)]
    mt = np.isin(dt.astype("datetime64[ns]"), top)
    assert mw.sum() > 0 and mt.sum() > 0, "У3/У4: пустая маска дат"
    act = np.isin(yr, ACT)
    ex = 100 * (1 - B.m17(d, la, act & ~mw) / B.m17(d, lb, act & ~mw))
    sh = 100 * (1 - B.m17(d, la, mt) / B.m17(d, lb, mt))
    return f"У1 {sum(v > 0 for v in yrs.values())}/4, худший {min(yrs.values()):+.2f} %; У2 {nt}/17; У3 без 10 худших дат/год {ex:+.2f} %; У4 шоковые 1 % дат {sh:+.2f} %"


def pr(name, alt, base, bn):
    r = B.row(d, y, base, alt, h, name, bn)
    print(B.fmt(r))
    print("      ", robust(base, alt))


def shift252(v):
    return B.shift_sessions(d, v, 252, fill=np.zeros(len(v)))


def blocks(D):
    """Мини-R для месяца/года с первым днём D: пул t⁺ < D; 3 последних блока по L_b датам; T_b — t⁺ < первой даты блока − 5 сессий."""
    pool = tp < np.datetime64(D)
    pdates = np.unique(dt[pool])
    if len(pdates) < 252:
        return pool, None
    Lb = min(84, len(pdates) // 6)
    out = []
    for b in range(3, 0, -1):
        blk = pdates[len(pdates) - b * Lb: len(pdates) - (b - 1) * Lb]
        i0 = len(pdates) - b * Lb
        cut = pdates[max(i0 - 5, 0)]
        V = pool & np.isin(dt, blk)
        T = pool & (tp < cut)
        out.append((T, V))
    return pool, out


def annual(make, grid, base, label=""):
    """Годовая переоценка параметра из сетки (grid[0] — вложение, ≡ base) под мини-R; возвращает ln F и выбранные θ по годам."""
    lf = base.copy()
    cache = {g: make(g) for g in grid}
    chosen = {}
    for Y in ACT:
        D = pd.Timestamp(f"{Y}-01-01")
        pool, bl = blocks(D)
        rows = yr == Y
        if bl is None:
            chosen[Y] = grid[0]
            continue

        def best(mask):
            v = [B.m17(d, B.qlike(y, cache[g]), mask) for g in grid]
            return grid[int(np.argmin(v))]
        wins = 0
        for T, V in bl:
            gb = best(T)
            wins += B.m17(d, B.qlike(y, cache[gb]), V) < B.m17(d, B.qlike(y, cache[grid[0]]), V)
        g = best(pool) if wins >= 2 else grid[0]
        chosen[Y] = g
        lf[rows] = cache[g][rows]
    if label:
        print(f"   {label}: выбрано по годам {chosen}")
    return lf


print(B.HEAD)
print("\n# H1 — уровень от ядра, время от ML")
dl = ll - lf0
for W in (126, 252, 504, None):
    P5T = lf0 + 0.5 * (dl - trail(dl, W))
    pr(f"P5T W={W or 'расш.'}", P5T, p5, "P5½")
P5T = lf0 + 0.5 * (dl - trail(dl, 252))
pr("P5T W=252", P5T, f5c, "F5c")
# контроли H1: плацебо (отклонение ℓ − m̄ сдвинуто на 252), уровень (F⁰ + ½·m̄, без времени), ANC C7
pr("P5Tp плацебо", lf0 + 0.5 * shift252(dl - trail(dl, 252)), p5, "P5½")
pr("P5T против F⁰ (вклад времени L)", P5T, lf0, "F⁰")
pr("P5T против ANC C7", P5T, d["anc"].to_numpy(), "ANC")
eta = hh - p5
F5T = P5T + (eta - trail(eta, 252)) / 3
pr("F5T = P5T + ⅓(η − m̄η)", F5T, p5, "P5½")
pr("F5T", F5T, f5c, "F5c")
pr("F5T", F5T, P5T, "P5T")
F5c_t = f5c - trail(eta, 252) / 3
pr("F5c без уровня HH (F5c − ⅓m̄η)", F5c_t, f5c, "F5c")
# вес времени: P5T с весом w ∈ {⅓, ½, ⅔} — плато (вес фиксирован, не выбирается)
for w in (1 / 3, 2 / 3):
    pr(f"P5T w={w:.2f}", lf0 + w * (dl - trail(dl, 252)), P5T, "P5T ½")

print("\n# H2 — пул в уровнях")
lin = np.log(0.5 * (np.exp(lf0) + np.exp(ll)))
pr("линейный пул ½(F⁰+L)", lin, p5, "P5½")
for p in (0.5, 2.0):
    pm = np.log((0.5 * np.exp(p * lf0) + 0.5 * np.exp(p * ll)) ** (1 / p))
    pr(f"степенное p={p}", pm, p5, "P5½")
linT = np.log(0.5 * (np.exp(lf0) + np.exp(lf0 + dl - trail(dl, 252))))
pr("линейный пул над P5T (½(F⁰ + F⁰·e^{ℓ−m̄}))", linT, P5T, "P5T")

print("\n# H3 — страховка напряжения рынка (θ ≥ 0, годовая переоценка, мини-R)")
pan = pd.read_parquet(B.PANEL, columns=["date", "ticker", "close_RVI", "close_IMOEX", "rv_IMOEX", "idx_IMOEX_rv_annualized_ma22"],
                      filters=[("date", "<=", B.DEV_END)])
pan["date"] = pd.to_datetime(pan["date"])
mk = pan.groupby("date")[["close_RVI", "close_IMOEX", "rv_IMOEX", "idx_IMOEX_rv_annualized_ma22"]].median().sort_index()
mk = mk.ffill(limit=3)  # Д4: подстановка ≤ 3 дней — объявлено
z = pd.DataFrame(index=mk.index)
lr = np.log(mk["close_RVI"].clip(lower=1e-6))
z["rvi"] = lr - lr.rolling(252, min_periods=120).mean()
z["dd5"] = -np.minimum(0.0, np.log(mk["close_IMOEX"]).diff(5))
z["acc"] = np.log(mk["rv_IMOEX"].clip(lower=1e-12)) - np.log((mk["idx_IMOEX_rv_annualized_ma22"] / 252.0).clip(lower=1e-12))
for c in z.columns:  # PIT-стандартизация: расширяющиеся среднее и sd по датам ≤ d
    m, s = z[c].expanding(min_periods=120).mean(), z[c].expanding(min_periods=120).std(ddof=1)
    z[c] = ((z[c] - m) / s).clip(-4, 4)
Z = d[["date"]].merge(z.reset_index(), on="date", how="left").fillna(0.0)
grid = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]
for c in ("rvi", "dd5", "acc"):
    zc = Z[c].to_numpy()
    for kind, zz in (("лин.", zc), ("одност.", np.maximum(zc, 0.0))):
        lf = annual(lambda g, zz=zz: p5 + g * zz, grid, p5, f"H3 {c} {kind}")
        pr(f"H3 {c} {kind}", lf, p5, "P5½")
    zp = shift252(np.maximum(zc, 0.0))
    lfp = annual(lambda g, zz=zp: p5 + g * zz, grid, p5, f"H3p {c}")
    pr(f"H3 плацебо {c}", lfp, p5, "P5½")

print("\n# H4 — медленный якорь Ā₂₅₀ (калибровка c — по закрытым парам года)")
rvp = B.rv_panel(B.DEV_END)
rvp["A"] = rvp.groupby("ticker")["rv"].transform(lambda x: x.rolling(250, min_periods=120).mean())
A = d[["date", "ticker"]].merge(rvp[["date", "ticker", "A"]], on=["date", "ticker"], how="left")["A"].to_numpy()
lA = np.log(np.where(np.isfinite(A) & (A > 0), A, np.exp(p5)))
lc = np.zeros(len(y))
for Y in ACT:
    pool = (tp < np.datetime64(f"{Y}-01-01")) & np.isfinite(A)
    lc[yr == Y] = np.log((y[pool] / np.exp(lA[pool])).mean())
lAc = lA + lc
for a in (0.1, 0.2, 0.33):
    pr(f"H4 a={a}", (1 - a) * p5 + a * lAc, p5, "P5½")
lf = annual(lambda g: (1 - g) * p5 + g * lAc, [0.0, 0.05, 0.1, 0.2, 0.3], p5, "H4 R")
pr("H4 под мини-R", lf, p5, "P5½")

print("\n# H5 — вес F⁰ ↔ L: средняя потеря против min-max по годам (годовая переоценка)")
wg = np.round(np.linspace(0, 1, 21), 3)
cache = {w: (1 - w) * lf0 + w * ll for w in wg}
lf_mean, lf_mm = p5.copy(), p5.copy()
ch = {}
for Y in ACT:
    pool = tp < np.datetime64(f"{Y}-01-01")
    pyrs = sorted(set(yr[pool]))
    ref = {Yp: B.m17(d, B.qlike(y, p5), pool & (yr == Yp)) for Yp in pyrs}
    mean_l = [B.m17(d, B.qlike(y, cache[w]), pool) for w in wg]
    mm_l = [max(B.m17(d, B.qlike(y, cache[w]), pool & (yr == Yp)) / ref[Yp] for Yp in pyrs) for w in wg]
    wm, wr = wg[int(np.argmin(mean_l))], wg[int(np.argmin(mm_l))]
    ch[Y] = (float(wm), float(wr))
    lf_mean[yr == Y], lf_mm[yr == Y] = cache[wm][yr == Y], cache[wr][yr == Y]
print("   веса (по средней, min-max) по годам:", ch)
pr("H5 вес по средней", lf_mean, p5, "P5½")
pr("H5 вес min-max", lf_mm, p5, "P5½")

print("\n# H6 — сигнал времени, объединённый по бумагам (сжатие к поперечному среднему дня d)")
dev_l = dl - trail(dl, 252)
xs = pd.Series(dev_l).groupby(dt).transform("mean").to_numpy()
for lam in (0.5, 1.0):
    pr(f"H6 λ={lam}", lf0 + 0.5 * ((1 - lam) * dev_l + lam * xs), P5T, "P5T")
    pr(f"H6 λ={lam}", lf0 + 0.5 * ((1 - lam) * dev_l + lam * xs), p5, "P5½")

print("\n# H7 — вес F⁰ ↔ L по сглаженной цели ȳ (среднее RV t⁺−2…t⁺+2; пара закрыта при t⁺+2 < D), оценка — по y")
rvd = B.rv_panel(B.DEV_END)
rvd["ys"] = rvd.groupby("ticker")["rv"].transform(lambda x: x.rolling(5, center=True, min_periods=5).mean())
rvd["tp2"] = rvd.groupby("ticker")["date"].shift(-2)
mm = d[["tp", "ticker"]].merge(rvd.rename(columns={"date": "tp"})[["tp", "ticker", "ys", "tp2"]], on=["tp", "ticker"], how="left")
ys, tp2 = mm["ys"].to_numpy(), mm["tp2"].to_numpy("datetime64[ns]")
lf_s = p5.copy()
chs = {}
for Y in ACT:
    pool = np.isfinite(ys) & (tp2 < np.datetime64(f"{Y}-01-01"))
    vals = [B.m17(d, B.qlike(np.where(pool, ys, 1.0), cache[w]), pool) for w in wg]
    w = wg[int(np.argmin(vals))]
    chs[Y] = float(w)
    lf_s[yr == Y] = cache[w][yr == Y]
print("   веса по сглаженной цели:", chs)
pr("H7 вес по ȳ", lf_s, p5, "P5½")

print("\n# H8 — информация h1 без календаря дня цели h1: c₁ = ln HH½ − ln P₁ (оба — прогноз RV дня d + 1)")
u9 = __import__("pickle").load(open(B.T4 / "T4C9H5.unit_h5_O.pkl", "rb"))
u9 = u9.get("u", u9)
p1 = B._ln(u9["col"]["p1"])
c1 = hh - p1
pr("A2 = P5½ + ⅓c₁", p5 + c1 / 3, p5, "P5½")
pr("A2", p5 + c1 / 3, f5c, "F5c")
pr("P5T + ⅓c₁", P5T + c1 / 3, p5, "P5½")
pr("P5T + ⅓c₁", P5T + c1 / 3, f5c, "F5c")
pr("P5T + ⅓c₁", P5T + c1 / 3, P5T, "P5T")
pr("A2p плацебо (c₁ сдвинут на 252)", p5 + shift252(c1) / 3, p5, "P5½")

print("\n# Д — устойчивость принятых: F5c и ANC к P5½ (У3 — спокойные даты, У4 — шоковые)")
pr("F5c", f5c, p5, "P5½")
pr("ANC C7", d["anc"].to_numpy(), p5, "P5½")
pr("F⁰", lf0, p5, "P5½")

print("\n# H9 — над F5c: нормировка уровня каналов (время сохраняется, уровень — F⁰)")
lH = hh - lf0
mL, mH = trail(dl, 252), trail(lH, 252)
F5N = lf0 + (dl - mL) / 3 + (lH - mH) / 3
pr("F5N = F⁰ + ⅓(ℓ_L − m̄) + ⅓(ℓ_H − m̄)", F5N, f5c, "F5c")
pr("F5c − ⅓m̄_L (уровень HH сохранён)", f5c - mL / 3, f5c, "F5c")
pr("F5c − ½m̄_L", f5c - mL / 2, f5c, "F5c")
pr("F5N + уровень F5c (F5N + ⅓(m̄_L + m̄_H))", F5N + (mL + mH) / 3, f5c, "F5c")

print("\n# H1 (ветка при отступлении «база P5½»): P5TA = F⁰ + ½(ℓ_L − m̄ℓ_L) + ⅓c₁ и его контроли")
mc = trail(c1, 252)
P5TA = lf0 + 0.5 * (dl - mL) + c1 / 3
P5TAp = lf0 + 0.5 * shift252(dl - mL) + shift252(c1) / 3     # плацебо: отклонения сдвинуты на 252, уровень F⁰
P5TAL = lf0 + mc / 3                                          # тот же уровень: только скользящие средние, без времени
pr("P5TA", P5TA, p5, "P5½")
pr("P5TA", P5TA, P5TAp, "P5TAp")
pr("P5TA", P5TA, P5TAL, "P5TA-L")
pr("P5TA", P5TA, f5c, "F5c")
pr("P5TA", P5TA, d["anc"].to_numpy(), "ANC")
pr("P5TAp", P5TAp, p5, "P5½")
pr("P5TA-L", P5TAL, p5, "P5½")
for W in (126, 504, None):  # плато соседей окна нормировки (не выбор)
    pr(f"P5TA W={W or 'расш.'}", lf0 + 0.5 * (dl - trail(dl, W)) + c1 / 3, p5, "P5½")


def loo(alt, base, name):
    """У2б: Δ М17 % без каждой одной бумаги (минимум и бумага), и худшая бумага."""
    la, lb = B.qlike(y, alt), B.qlike(y, base)
    res = {t: 100 * (1 - B.m17(d, la, tk != t) / B.m17(d, lb, tk != t)) for t in np.unique(tk)}
    per = {t: 100 * (1 - la[tk == t].mean() / lb[tk == t].mean()) for t in np.unique(tk)}
    t0, t1 = min(res, key=res.get), min(per, key=per.get)
    print(f"   У2б {name}: без одной бумаги Δ min {res[t0]:+.3f} % (без {t0}); худшая бумага {t1} {per[t1]:+.2f} %; медиана по бумагам {np.median(list(per.values())):+.2f} %")


loo(P5TA, p5, "P5TA к P5½")
loo(f5c - mL / 3, f5c, "F5L к F5c")
loo(f5c, p5, "F5c к P5½")
print("ГОТОВО")
