"""F14, часть A (H5-7.SREZ): своё чтение full (панель, ряды GF175 dev + add), КЛ1, якорь m252, слой, метрики. Функции слоя — из проверки H5R2 (`plib.py`: свои,
без r2lib / r2score / lgbm_h22a / lgbm_h5a). Предикат date < 2026-03-02 при чтении parquet; вторая страховка после чтения."""
import sys
sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H5R2/kod")
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

import plib as Q  # noqa: E402  (проверка H5R2: win_mean, anchor_col, kl1, xs, Step, qlike)

EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
ROOT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm")
FWD = pd.Timestamp("2026-03-02")
PANEL = EXT / "moex_volatility/data/features/features_all.parquet"
SER = str(EXT / "data/regen/gl3v/UPR8/UPR8.LG5.GF175_{part}_s{s}.parquet")
AUTH = ROOT / "data/regen/gl3v_lgbm/h5a/H5-7.SREZ.full.h5.parquet"
SEEDS = (42, 43, 44)
YEARS = tuple(range(2017, 2026))
BASE_KNOWN, VER_KNOWN = 0.625725804365881, 0.62022855125
OUT = ROOT / "docs/plany/lgbm/proverka/F14"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/6448fdf1-f6ed-4b0f-a82f-5f6adf9c5a67/scratchpad/prov_f14")


def rd(path, cols=None) -> pd.DataFrame:
    d = pd.read_parquet(path, columns=cols, filters=[("date", "<", FWD)])
    d["date"] = pd.to_datetime(d["date"])
    assert d["date"].max() < FWD, f"{path}: дата ≥ 2026-03-02 в памяти"
    return d


def panel() -> pd.DataFrame:
    P = rd(PANEL, ["date", "ticker", "rv"])
    P = P[P["ticker"].isin(Q.TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    g = P.groupby("ticker", sort=False)
    P["tp"], P["y"] = g["date"].shift(-5), g["rv"].shift(-5)
    return P


def frames(P: pd.DataFrame) -> list:
    """По зёрнам: date, ticker, tp, f, y (ряд GF175 dev + add; сверка факта с RV панели в t⁺ rtol 1e-9); сортировка (date, ticker)."""
    out = []
    for s in SEEDS:
        d = pd.concat([rd(SER.format(part=p, s=s), ["date", "ticker", "rv", "f"]) for p in ("dev", "add")], ignore_index=True)
        m = d.merge(P[["date", "ticker", "tp", "y"]], on=["date", "ticker"], how="left", validate="one_to_one")
        assert m["tp"].notna().all() and np.allclose(m["rv"], m["y"], rtol=1e-9), "факт ряда ≠ RV панели в t⁺"
        out.append(m.drop(columns="rv").sort_values(["date", "ticker"]).reset_index(drop=True))
    for f in out[1:]:
        assert (f["date"].to_numpy() == out[0]["date"].to_numpy()).all() and (f["ticker"].to_numpy() == out[0]["ticker"].to_numpy()).all()
    return out


def run(fr: list, la: np.ndarray, closure: str = "tp", fixed=None) -> tuple:
    """(F, G, w) по зёрнам: КЛ1 PIT и срез (`plib.run_dev`; на full те же функции)."""
    return Q.run_dev(fr, la, closure, fixed)


def lossy(fr0: pd.DataFrame, preds: list) -> pd.DataFrame:
    """date, ticker, год, L (среднее QLIKE по зёрнам); окно 2017–2025, строки y > 0."""
    y = fr0["y"].to_numpy(float)
    ok = (y > 0) & (fr0["date"] >= "2017-01-01").to_numpy() & (fr0["date"] <= "2025-12-31").to_numpy()
    L = fr0.loc[ok, ["date", "ticker"]].copy()
    L["L"] = np.mean([Q.qlike(y[ok], p[ok]) for p in preds], axis=0)
    L["yr"] = L["date"].dt.year
    return L.reset_index(drop=True)


def m17(L: pd.DataFrame) -> float:
    g = L.groupby("ticker")["L"].mean()
    assert len(g) == 17
    return float(g.mean())


def year_table(L: pd.DataFrame) -> pd.Series:
    return L.groupby(["yr", "ticker"])["L"].mean().groupby(level=0).mean()


def contrib_by_year(Lb: pd.DataFrame, Lc: pd.DataFrame) -> pd.Series:
    """Вклад года в разность М17 (база − версия): Σ_строк года (Lb − Lc) / n_бумаги(все годы), среднее по 17 бумагам. Σ вкладов = разность М17 (тождество)."""
    d = Lb["L"].to_numpy() - Lc["L"].to_numpy()
    n = Lb.groupby("ticker")["L"].transform("size").to_numpy()
    x = pd.DataFrame({"yr": Lb["yr"].to_numpy(), "ticker": Lb["ticker"].to_numpy(), "v": d / n})
    return x.groupby(["yr", "ticker"])["v"].sum().groupby(level=0).sum() / 17.0


def dm_p(d_by_date: np.ndarray, lag: int = 4) -> tuple:
    """Односторонний p (кандидат лучше) по дневному ряду разности потерь; Бартлетт, HLN-поправка не применяется (как `plib.dm_p1`), нормальное N(0,1). (t, p)."""
    x = np.asarray(d_by_date, float)
    v = float(np.var(x, ddof=1))
    for k in range(1, lag + 1):
        a, b = x[k:], x[:-k]
        v += 2 * (1 - k / (lag + 1)) * float(np.sum((a - a.mean()) * (b - b.mean())) / (len(a) - 1))
    t = x.mean() / sqrt(v / len(x))
    return t, 0.5 * erfc(t / sqrt(2.0))


def daily_diff(Lb: pd.DataFrame, Lc: pd.DataFrame) -> pd.Series:
    """Средняя по бумагам даты разность потерь (база − версия) по датам."""
    return pd.Series(Lb["L"].to_numpy() - Lc["L"].to_numpy()).groupby(Lb["date"].to_numpy()).mean().sort_index()


def boot(x: np.ndarray, B: int = 4000, block: int = 1, seed: int = 20261205) -> np.ndarray:
    """Бутстрап по датам: средние разности потерь (база − версия) в B перевыборках; block > 1 — блоки подряд (циклические)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    if block == 1:
        idx = rng.integers(0, n, size=(B, n))
    else:
        nb = int(np.ceil(n / block))
        st = rng.integers(0, n, size=(B, nb))
        idx = ((st[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(B, -1)[:, :n]
    return x[idx].mean(axis=1)
