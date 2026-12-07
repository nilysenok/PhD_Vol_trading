"""П4 (блок 12): свой счёт базовой HAR-J K14.L6250.J5-6-8-10-12.W62.U125 от исходной панели.

Счётные модули models_v2/gl3v/harj_* и библиотека прошлой проверки plib не импортируются. Версия одна (константы ниже),
других клеток этот файл не считает. Панель читается с фильтром на чтении: дата <= 03.02.2026.

Спецификация (ITOG2/ITOG.md, раздел 1; карточки CENTR): по каждой бумаге и якорю Y — МНК
  RV_(t+h)^lam = a + b_d RV_t^lam + b_w RV5_t^lam + b_m RV22_t^lam + g_0 J_t^lam + sum_k g_k J_(t-k)^lam,
lam = 0.625, k из (5, 6, 8, 10, 12). Обучение якоря Y: даты пар от 01.01.(Y-1) минус 62 месяца до 31.12.(Y-2).
Фильтр: прогноз в шкале формы не конечный, ниже min или выше 1.25 * max цели обучения -> среднее цели обучения.
Дефект цены (|ln(close_t / close_(t-1))| > ln 5, до конца 2025): из обучения уходят пары с целью в этот день
и пары, чьи признаки (окно 22 дня) его захватывают.
"""
import numpy as np
import pandas as pd

ROOT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj"
PANEL = ROOT + "/moex_volatility/data/features/features_all.parquet"
KONEC = pd.Timestamp("2026-02-03")
VERSIYA = "K14.L6250.J5-6-8-10-12.W62.U125"
LAM, LAGI, OKNO_MES, K_UP = 0.625, (5, 6, 8, 10, 12), 62, 1.25
BUMAGI = ["AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR"]
GORIZONTY = (1, 5, 22)
CEL_FULL = {1: 0.480, 5: 0.740, 22: 0.900}
CEL_TEST = {1: 0.297, 5: 0.413, 22: 0.456}
ITOG2 = ROOT + "/docs/plany/harj/ITOG2"
OUT = ROOT + "/tmp/harj_proverka4/out"


def panel():
    df = pd.read_parquet(PANEL, columns=["date", "ticker", "rv", "close", "jump"], filters=[("date", "<=", KONEC.date())])
    df["date"] = pd.to_datetime(df["date"])
    if df["date"].max() > KONEC:
        raise SystemExit("в панели дата позже 03.02.2026 — стоп")
    df = df[df["ticker"].isin(BUMAGI)].sort_values(["ticker", "date"]).reset_index(drop=True)
    if df.duplicated(["ticker", "date"]).any() or df["ticker"].nunique() != 17:
        raise SystemExit("панель: дубли или не 17 бумаг")
    return df


def priznaki(g, h):
    """Таблица одной бумаги: признаки в шкале формы, цель, дата цели, признак «пара годна для обучения»."""
    g = g.reset_index(drop=True)
    t = pd.DataFrame({"date": g["date"], "rv_t": g["rv"].astype(float)})
    rvp = t["rv_t"].where(t["rv_t"] > 0).ffill()
    syr = {"d": rvp, "w": rvp.rolling(5).mean(), "m": rvp.rolling(22).mean(), "j0": g["jump"].astype(float)}
    for k in LAGI:
        syr[f"j{k}"] = g["jump"].astype(float).shift(k)
    syr = pd.DataFrame(syr)
    t["ok"] = np.isfinite(syr.to_numpy()).all(axis=1)
    X = syr.fillna(0.0).clip(lower=0.0) ** LAM
    for c in X.columns:
        t["x_" + c] = X[c]
    t["y"] = t["rv_t"].shift(-h)
    t["tp"] = t["date"].shift(-h)
    t["yf"] = t["y"].fillna(1.0).clip(lower=0.0) ** LAM
    skachok = np.log(g["close"].astype(float) / g["close"].astype(float).shift(1)).abs()
    defekt = np.flatnonzero(((skachok > np.log(5.0)) & (t["date"] <= pd.Timestamp("2025-12-31"))).to_numpy())
    plohaya = np.zeros(len(t), bool)
    shir = max(22, max(LAGI) + 1)
    for i in defekt:
        plohaya[i:i + shir] = True
        if i - h >= 0:
            plohaya[i - h] = True
    t["plohaya"] = plohaya
    t["godna"] = t["ok"] & t["y"].notna() & t["tp"].notna() & ~plohaya
    return t, len(defekt)


def ocenka(t, obuch, prog):
    """МНК на строках obuch (логическая маска), прогноз на строках prog. Возвращает кадр прогнозов и сведения."""
    xc = [c for c in t.columns if c.startswith("x_")]
    A = np.column_stack([np.ones(int(obuch.sum())), t.loc[obuch, xc].to_numpy()])
    ytr = t.loc[obuch, "yf"].to_numpy()
    koef, _, rang, _ = np.linalg.lstsq(A, ytr, rcond=None)
    if rang != A.shape[1]:
        raise SystemExit("вырожденная регрессия")
    z = np.column_stack([np.ones(int(prog.sum())), t.loc[prog, xc].to_numpy()]) @ koef
    lo, hi, mu = ytr.min(), ytr.max(), ytr.mean()
    zam = ~np.isfinite(z) | (z < lo) | (z > K_UP * hi)
    f = np.maximum(np.maximum(np.where(zam, mu, z), 0.0) ** (1.0 / LAM), 1e-10)
    # вариант «А» без фильтра: замена остаётся только там, где прогноз не конечный или не положительный
    tolko = ~np.isfinite(z) | (z <= 0)
    f_bez = np.maximum(np.maximum(np.where(tolko, mu, z), 0.0) ** (1.0 / LAM), 1e-10)
    r = t.loc[prog, ["date", "tp"]].copy()
    r["rv"], r["f"], r["repl"], r["f_bez"], r["z"] = t.loc[prog, "y"].to_numpy(), f, zam, f_bez, z
    r["verh"], r["niz"] = np.isfinite(z) & (z > K_UP * hi), np.isfinite(z) & (z < lo)
    sved = {"n": int(obuch.sum()), "obuch_ot": t.loc[obuch, "date"].min(), "obuch_do": t.loc[obuch, "date"].max(), "cel_do": t.loc[obuch, "tp"].max(), "lo": lo, "hi": hi, "mu": mu}
    return r, sved


def nachalo_okna(god):
    """01.01.god минус OKNO_MES месяцев."""
    return pd.Timestamp(f"{god}-01-01") - pd.DateOffset(months=OKNO_MES)


def full(df, h, yakorya):
    """Общий ряд: якоря `yakorya` (годы даты прогноза), переоценка раз в год, обучение до конца Y-2."""
    chasti, sved = [], []
    for b in BUMAGI:
        t, _ = priznaki(df[df["ticker"] == b], h)
        for Y in yakorya:
            prog = (t["date"].dt.year == Y) & t["y"].notna()
            if not prog.any():
                continue
            if not t.loc[prog, "ok"].all():
                raise SystemExit(f"{b} {Y}: строка прогноза без признаков")
            obuch = t["godna"] & (t["date"] < pd.Timestamp(f"{Y - 1}-01-01")) & (t["date"] >= nachalo_okna(Y - 1))
            r, s = ocenka(t, obuch, prog)
            r.insert(0, "ticker", b)
            r["step"] = Y
            chasti.append(r)
            sved.append(dict(s, ticker=b, Y=Y, h=h))
    return pd.concat(chasti, ignore_index=True), pd.DataFrame(sved)


def test2019(df, h):
    """Отдельный прогон: обучение — даты 01.01.2014–31.12.2017 (в пределах окна) и цель не позже 31.12.2017; прогнозы 2018 и 2019."""
    chasti, sved = [], []
    for b in BUMAGI:
        t, _ = priznaki(df[df["ticker"] == b], h)
        obuch = t["godna"] & (t["date"] < pd.Timestamp("2018-01-01")) & (t["date"] >= max(nachalo_okna(2018), pd.Timestamp("2014-01-01"))) & (t["tp"] <= pd.Timestamp("2017-12-31"))
        prog = t["date"].dt.year.isin([2018, 2019]) & t["y"].notna()
        r, s = ocenka(t, obuch, prog)
        r.insert(0, "ticker", b)
        r["step"] = r["date"].dt.year
        chasti.append(r)
        sved.append(dict(s, ticker=b, Y=2019, h=h))
    return pd.concat(chasti, ignore_index=True), pd.DataFrame(sved)


def qlike(rv, f):
    r = np.asarray(rv, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def po_bumagam(fr, goda=None, kol="f"):
    """Средний QLIKE каждой бумаги по строкам rv > 0 с годом даты прогноза из goda."""
    d = fr[fr["rv"] > 0]
    if goda is not None:
        d = d[d["date"].dt.year.isin(list(goda))]
    s = pd.Series(qlike(d["rv"], d[kol]), index=d["ticker"].to_numpy()).groupby(level=0).mean()
    if len(s) != 17:
        raise SystemExit(f"бумаг {len(s)}, не 17")
    return s


def m17(fr, goda=None, kol="f"):
    return float(po_bumagam(fr, goda, kol).mean())


def pul(fr, goda=None, kol="f"):
    d = fr[fr["rv"] > 0]
    if goda is not None:
        d = d[d["date"].dt.year.isin(list(goda))]
    return float(qlike(d["rv"], d[kol]).mean())


def otkl(x, cel):
    return 100.0 * (x - cel) / cel


def moi_ryady(h):
    """Сохранённые главным скриптом ряды: (full 2017–2025, якорь 2026, тест 2019)."""
    return tuple(pd.read_parquet(f"{OUT}/moj_{k}_h{h}.parquet") for k in ("full", "y2026", "t2019"))
