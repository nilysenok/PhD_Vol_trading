"""Р1-C: таблицы закрытия LSTM и GRU — ряды на общих ключах, контроль «константа по бумаге», М17 / D1 / robust / DM NW.

Только чтение сохранённых рядов M7 (`M7-{LSTM,GRU}-{dev,full}_h*`), HAR-J К0 (`T1-FULL-K0_h*`) и сохранённых рядов диссертации
(`test_2019/{lstm,gru}_h*`). Расчёт не обучает ничего и не пишет в `data/`. Агрегация — только через `common/m17.py`,
`common/evalq.py`, `common/stats.py` (одно определение метрики, Д7).
"""
from __future__ import annotations

import functools
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.gl3v.common import data as D  # noqa: E402
from models_v2.gl3v.common import evalq, m17, stats  # noqa: E402

from ..m7 import gjr, spec  # noqa: E402

T1 = spec.ROOT / "data/regen/gl3v/T1"
SAVED = spec.ROOT / "moex_volatility/data/predictions/test_2019"
HS = spec.HORIZONS
NN = ("lstm", "gru")
MODELS = ("lstm", "gru", "const", "gjrnow", "k0")   # k0 — база: HAR-J К0 (T1-FULL-K0)
LABEL = {"lstm": "LSTM", "gru": "GRU", "const": "константа по бумаге", "gjrnow": "GJR σ² дня t (к1)", "k0": "HAR-J К0"}
YEARS = {"dev": tuple(range(2017, 2022)), "full": tuple(range(2017, 2026)), "y2019": (2019,)}
TOL_EQ = 1e-9   # «равно» в счёте бумаг — как в `m17_table`
# варианты константы: main = среднее RV обучающей части шага NN (t⁺ ≤ 31.12.(Y−2)) — задано листом; остальные — раскрытие чувствительности
# mean_noart (Р2-M7, Н-2) — только диагностика: то же среднее без пар, у которых цель — дата артефакта данных (бар |r| > 20 000 б.п.); в основную строку не входит
CONST_MAIN, CONST_VARIANTS = "mean_tr", ("mean_tr", "mean_cl", "gmean_tr", "mean_noart")


def read_nn(model: str, scope: str, h: int) -> pd.DataFrame:
    d = pd.read_parquet(spec.OUT / f"M7-{model.upper()}-{scope}_h{h}.parquet")
    d["date"] = pd.to_datetime(d["date"])
    return d


def fr(d: pd.DataFrame, rv: str = "y", f: str = "f") -> pd.DataFrame:
    return d.rename(columns={rv: "rv", f: "f"})[["date", "ticker", "rv", "f"]].copy()


def read_k0(h: int) -> pd.DataFrame:
    return fr(pd.read_parquet(T1 / f"T1-FULL-K0_h{h}.parquet")).assign(date=lambda x: pd.to_datetime(x["date"]))


def read_now(scope: str, keys: pd.DataFrame) -> pd.DataFrame:
    now = pd.read_parquet(spec.OUT / f"M7-GJRNOW-{scope}.parquet").rename(columns={"f": "f_now"})
    now["date"] = pd.to_datetime(now["date"])
    return keys[["date", "ticker", "rv"]].merge(now[["date", "ticker", "f_now"]], on=["date", "ticker"], how="left").rename(columns={"f_now": "f"})


def saved(model: str, h: int) -> pd.DataFrame:
    """Печатный ряд диссертации (тест 2019, 3 910 строк) в формате (date, ticker, rv, f)."""
    return evalq.from_saved(pd.read_parquet(SAVED / f"{model}_h{h}.parquet")).assign(date=lambda x: pd.to_datetime(x["date"]))


@functools.lru_cache(maxsize=None)
def artefact_dates(tk: str) -> tuple:
    """Даты баров бумаги с |r| > 20 000 б.п. (правило данных M7: у GJR r := 0; единственный такой бар — IRAO 2015-01-20, RV дня 21,89)."""
    b = gjr.load_bars(tk, "full")
    return tuple(pd.to_datetime(b.loc[b["bad"], "date"].unique()))


def feature_sd(g: pd.DataFrame, h: int, Y: int, col: str = "rv") -> tuple:
    """СКО (ddof = 1) признака `col` по обучающим строкам шага Y (`nn.split`) — с датой артефакта и без неё (строки с датой t = дата артефакта)."""
    from ..m7 import nn
    tr, _, _ = nn.split(g, h, Y)
    x = g[col].to_numpy(dtype=float)[tr]
    art = np.isin(pd.to_datetime(g["date"]).to_numpy()[tr], np.array(artefact_dates(str(g["ticker"].iloc[0])), dtype="datetime64[ns]"))
    return float(np.std(x, ddof=1)), float(np.std(x[~art], ddof=1))


def const_f(g: pd.DataFrame, h: int, Y: int, variant: str) -> float:
    """Константа бумаги на шаге Y. mean_tr — среднее RV пар обучения NN (`nn.split`: t⁺ ≤ 31.12.(Y−2)); mean_cl — среднее RV закрытых
    пар t⁺ ≤ 31.12.(Y−1) (информация HAR-J на начало года Y); gmean_tr — exp(среднее ln RV) пар обучения NN;
    mean_noart — mean_tr без пар, у которых цель — дата артефакта данных (диагностика Н-2)."""
    from ..m7 import nn   # импорт torch — только здесь; потоки уже закреплены в начале модуля
    tr, _, _ = nn.split(g, h, Y)
    y = g[f"y{h}"].to_numpy(dtype=float)
    if variant == "mean_noart":
        art = np.isin(pd.to_datetime(g[f"tp{h}"]).to_numpy(), np.array(artefact_dates(str(g["ticker"].iloc[0])), dtype="datetime64[ns]"))
        return float(y[tr][~art[tr]].mean())
    if variant == "mean_tr":
        return float(y[tr].mean())
    if variant == "gmean_tr":
        return float(np.exp(np.log(y[tr]).mean()))
    if variant == "mean_cl":
        tp, ok = pd.to_datetime(g[f"tp{h}"]).to_numpy(), np.isfinite(y) & (y > 0)
        idx = np.array([i for i in range(spec.SEQ - 1, len(g)) if ok[i] and tp[i] <= np.datetime64(pd.Timestamp(Y - 1, 12, 31))])
        return float(y[idx].mean())
    raise ValueError(f"вариант константы {variant!r}")


def const_series(panel: pd.DataFrame, keys: pd.DataFrame, h: int, variant: str = CONST_MAIN) -> pd.DataFrame:
    """Ряд константы на ключах `keys` (date, ticker, rv): прогноз бумаги на шаге Y = год даты — одно число. Цель — из `keys`."""
    out = []
    for tk, k in keys.groupby("ticker"):
        g = panel[panel["ticker"] == tk].sort_values("date").reset_index(drop=True)
        F = {Y: const_f(g, h, Y, variant) for Y in sorted(k["date"].dt.year.unique())}
        out.append(k.assign(f=k["date"].dt.year.map(F)))
    return pd.concat(out).sort_values(["ticker", "date"]).reset_index(drop=True)


def common_keys(frames: dict) -> pd.MultiIndex:
    ix = None
    for d in frames.values():
        k = pd.MultiIndex.from_frame(d[d["rv"] > 0][["date", "ticker"]])
        ix = k if ix is None else ix.intersection(k)
    return ix


def cut(d: pd.DataFrame, ix) -> pd.DataFrame:
    return d.set_index(["date", "ticker"]).loc[lambda x: x.index.isin(ix)].reset_index()


def build_L(scope: str, h: int, panel: pd.DataFrame, variant: str = CONST_MAIN) -> pd.DataFrame:
    """Таблица потерь `align` на ключах, общих для LSTM, GRU, константы, GJR σ² дня t и HAR-J К0 (K0 режется до ключей M7)."""
    nn_ = {m: fr(read_nn(m, scope, h)) for m in NN}
    k0 = read_k0(h)
    fr_ = {**nn_, "gjrnow": read_now(scope, nn_["lstm"]), "k0": k0}
    ix = common_keys(fr_)
    base = cut(nn_["lstm"], ix)
    fr_["const"] = const_series(panel, base[["date", "ticker", "rv"]], h, variant)
    return evalq.align({m: cut(fr_[m], ix) for m in MODELS})


def keys_3910(h: int) -> pd.MultiIndex:
    """Ключи 3 910 строк диссертации; у LSTM и GRU совпадают (иначе — исключение)."""
    a, b = (pd.MultiIndex.from_frame(saved(m, h)[["date", "ticker"]]) for m in NN)
    if not a.equals(b):
        raise ValueError(f"h={h}: ключи сохранённых LSTM и GRU различаются")
    return a


def restrict(L: pd.DataFrame, ix) -> pd.DataFrame:
    return L[pd.MultiIndex.from_frame(L[["date", "ticker"]]).isin(ix)].reset_index(drop=True)


def metrics(L: pd.DataFrame, names: list, years) -> pd.DataFrame:
    """М17, D1 и D2 каждого ряда окна (через `m17`/`evalq`); индекс — имя ряда."""
    T = m17.m17(m17.per_ticker(L, names, years))
    return pd.DataFrame({"M17": T, "D1": evalq.d1(L, names, years), "D2": evalq.d2(L, names, years)}).loc[names]


def dm_rows(L: pd.DataFrame, years, h: int, pairs: list) -> pd.DataFrame:
    """DM NW (дневной ряд, лаг max(h−1,1)): t > 0 — второй ряд пары лучше первого; p1 — односторонний, p2 — двусторонний."""
    sub = L[L["year"].isin(list(years))]
    rows = []
    for base, alt in pairs:
        d = stats.dm(sub, base, alt, h)
        rows.append({"base": base, "alt": alt, "T": d["T"], "mean_diff": d["mean_diff"], "t_nw": d["nw"]["t"], "p1": d["nw"]["p1"], "p2": d["nw"]["p2"]})
    return pd.DataFrame(rows)


def robust_vs_k0(L: pd.DataFrame, years) -> dict:
    return m17.robust(L, list(MODELS), years, base="k0", tol=TOL_EQ)
