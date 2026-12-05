"""В18-PROV-BAG: общая библиотека независимого проверяющего `H22-60.BAG`. Только dev (t⁺ ≤ 2021-12-31): предикат даты при чтении и отказ в `guard`.

Не импортирует `lgbm_h22bag`, `lgbm_irao`. Свои: сборка матрицы (из `features_all` + `features_pit_v3`), P-деление, параметры, прореживание дат, вызов LightGBM, усреднение.
Слои и календарь — мой прежний код `proverka/H22A|H22C|H22M|H22K` (`h22a_own`, `h22c_own`, `km_own`, `km_cal`); календарь здесь усечён до 2021-12-31 (читаются только строки dev).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.dataset as pads

REPO = Path(__file__).resolve().parents[5]
R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
PD = REPO / "docs/plany/lgbm/proverka"
OUT = REPO / "data/regen/gl3v_lgbm/prov_bag"
AUT = REPO / "data/regen/gl3v_lgbm/h22bag"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/6448fdf1-f6ed-4b0f-a82f-5f6adf9c5a67/scratchpad/prov_bag")
CUT = pd.Timestamp("2021-12-31")
LIM = pd.Timestamp("2022-01-01")  # первая запрещённая дата
BAN = ("full", "fwd", "OTL", "PROTOKOL_OTLOZH", "_add_", "VOROTA_REZULTAT", "itog/", "srav/", "vorota/H22-60.BAG")  # запрещённые входы
EPS = 1e-10
H, B, FRAC = 22, 16, 0.02
SEEDS, YEARS, MEMBERS = (42, 43, 44), (2017, 2018, 2019, 2020, 2021), ("F3", "MON")
MONO = ("rv", "rv_d", "rv_w", "rv_2w", "rv_m", "rv_q", "rv_annualized")  # +1: монотонность MON (t3c7.fit.MONO, прочитано)
OWN = ("rv", "rsv_pos", "rsv_neg", "rv_morning", "rv_midday", "rv_evening", "volume", "close", "bv", "jump", "rskew", "rkurt",
       "rv_annualized", "bv_annualized", "jump_annualized", "rv_d", "rv_w", "rv_2w", "rv_m", "rv_q", "jump_lag1", "jump_lag5", "jump_lag22")
CONFIG = REPO / "moex_volatility/data/prepared/config.json"
TICK = ["AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR"]
for _p in ("H22A", "H22C", "H22K", "H22KF", "H22M"):
    sys.path.insert(0, str(PD / _p))


def check_path(p) -> None:
    if any(b in str(p) for b in BAN):
        raise SystemExit(f"отказ: запрещённый вход {p}")


def guard(df: pd.DataFrame, col: str, what: str) -> pd.DataFrame:
    if len(df) and pd.to_datetime(df[col]).max() >= LIM:
        raise SystemExit(f"отказ: {what}: дата {pd.to_datetime(df[col]).max()} позже {CUT.date()}")
    return df


def read_dev(path, date_col: str = "date", columns: list | None = None) -> pd.DataFrame:
    """parquet с фильтром date ≤ 2021-12-31 на уровне чтения."""
    check_path(path)
    cols = None if columns is None else sorted(set(columns) | {date_col})
    t = pads.dataset(str(path)).to_table(columns=cols, filter=pads.field(date_col) < LIM.to_pydatetime()).to_pandas()
    t[date_col] = pd.to_datetime(t[date_col])
    return guard(t, date_col, str(path))


def csv_dev(path, date_idx: int = 0) -> tuple:
    """Построчно: строка попадает в память, только если её дата (поле date_idx, ISO) < 2022-01-01 (сравнение строк до разбора)."""
    check_path(path)
    out = []
    with open(path, encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        head = next(rd)
        for r in rd:
            if r and r[date_idx][:10] < "2022-01-01":
                out.append(r)
    return head, out


# ---------- матрица, P-деление, параметры ----------
def feature_cols() -> list:
    cols = json.loads(CONFIG.read_text())["feature_cols"]
    assert len(cols) == 234
    return cols


def build_matrix() -> tuple:
    """(pr, X, ylog, cols): моя сборка (по `proverka/PRIZN/g1_matrix.py`): 23 собственных из features_all + 211 внешних из features_pit_v3, медиана ≤ 2017-12-31 → NaN, inf → 0, пары h22 по панели бумаги."""
    cols = feature_cols()
    own, ext = [c for c in cols if c in OWN], [c for c in cols if c not in OWN]
    a = read_dev(R / "moex_volatility/data/features/features_all.parquet", "date", ["date", "ticker", "rv"] + [c for c in own if c != "rv"])
    p = read_dev(R / "data/regen/features_pit_v3.parquet", "date", ["date", "ticker"] + ext)
    df = a.merge(p, on=["date", "ticker"], how="inner", validate="one_to_one")
    df = df[df["ticker"].isin(TICK)].sort_values(["ticker", "date"]).reset_index(drop=True)
    train = df[df["date"] <= "2017-12-31"]
    for c in cols:
        if c != "rv":
            m = train[c].median()
            df[c] = df[c].fillna(float(m) if pd.notna(m) else 0.0)
    g = df.groupby("ticker", sort=False)
    df["y"], df["tp"] = g["rv"].shift(-H), g["date"].shift(-H)
    pr = df[df["y"].notna()].reset_index(drop=True)
    if pr["tp"].max() > CUT or pr["date"].max() > CUT:
        raise SystemExit("отказ: пары позже 2021-12-31")
    X = np.nan_to_num(pr[cols].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    return pr[["date", "ticker", "y", "tp"]], X, np.log(pr["y"].to_numpy(float) + EPS), cols


def split(pr: pd.DataFrame, Y: int) -> tuple:
    """(fit, test): fit — пары с t⁺ ≤ 31.12.(Y−2) (P-деление, блок Y−1 не используется), test — пары с датой t в году Y."""
    fit = np.flatnonzero((pr["tp"] <= pd.Timestamp(Y - 2, 12, 31)).to_numpy())
    test = np.flatnonzero((pr["date"].dt.year == Y).to_numpy())
    return fit, test


def check_window(pr: pd.DataFrame, use: np.ndarray, test: np.ndarray, Y: int) -> None:
    """Мои PIT-границы: обучение — t⁺ ≤ 31.12.(Y−2); тест — год Y; наборы не пересекаются."""
    if len(use) == 0 or pr["tp"].to_numpy()[use].max() > np.datetime64(pd.Timestamp(Y - 2, 12, 31)):
        raise ValueError(f"шаг {Y}: пустое обучение или пара с t⁺ после 31.12.{Y - 2}")
    if not (pr["date"].dt.year.to_numpy()[test] == Y).all() or np.intersect1d(use, test).size:
        raise ValueError(f"шаг {Y}: тест не год {Y} или пересекается с обучением")


def params(cols, seed: int, mono: bool) -> dict:
    """Параметры: json диссертации h22 (gbdt, 1471 дерево, без остановки), n_jobs 1, детерминизм; MON — монотонность по MONO."""
    p = json.loads((REPO / "moex_volatility/models/lightgbm/params_h22.json").read_text())
    p.update(boosting_type="gbdt", random_state=int(seed), n_jobs=1, deterministic=True, force_row_wise=True, metric="None")
    if mono:
        p["monotone_constraints"] = [1 if c in MONO else 0 for c in cols]
    return p


# ---------- прореживание ----------
def drop_dates(fit_dates: np.ndarray, b: int, seed: int, frac: float = FRAC) -> np.ndarray:
    """Даты, выбрасываемые моделью b зерна seed: k = round(frac·n_дат) без возвращения, `default_rng(1000·b + seed)`; только даты обучающей части (никаких целей и тестового года)."""
    u = np.unique(np.asarray(fit_dates))
    k = int(np.floor(frac * len(u) + 0.5))
    return u[np.random.default_rng(1000 * int(b) + int(seed)).choice(len(u), k, replace=False)]


def use_rows(pr: pd.DataFrame, fit: np.ndarray, b: int, seed: int, frac: float = FRAC, mutant: str | None = None, ylog: np.ndarray | None = None) -> np.ndarray:
    """Индексы обучающих строк модели: b = 0 — весь fit; b ≥ 1 — без выброшенных дат. mutant 'maxtgt' — выбрасываются k дат с наибольшей средней целью (ПОДЛОЖЕННАЯ ошибка)."""
    if b == 0:
        return fit
    dts = pr["date"].to_numpy("datetime64[ns]")
    if mutant == "rows":  # контроль схемы (не мутант): те же 2 % по числу СТРОК, но случайные строки, а не блоки-даты
        k = int(np.floor(frac * len(fit) + 0.5))
        return fit[~np.isin(fit, np.random.default_rng(1000 * int(b) + int(seed)).choice(fit, k, replace=False))]
    if mutant == "maxtgt":
        u, inv = np.unique(dts[fit], return_inverse=True)
        k = int(np.floor(frac * len(u) + 0.5))
        mean_t = np.bincount(inv, weights=ylog[fit]) / np.bincount(inv)
        drop = u[np.argsort(-mean_t, kind="stable")[:k]]
    else:
        drop = drop_dates(dts[fit], b, seed, frac)
    return fit[~np.isin(dts[fit], drop)]


def fit_one(pr, X, ylog, cols, member: str, Y: int, seed: int, b: int, frac: float = FRAC, mutant: str | None = None, check: bool = True) -> dict:
    fit, test = split(pr, Y)
    use = use_rows(pr, fit, b, seed, frac, mutant, ylog)
    if mutant in ("leakA", "leakB"):  # подложенные утечки: A — пары блока Y−1 (t⁺ ≤ 31.12.(Y−1)); B — строки первой половины года теста Y (цели теста в обучении)
        extra = (np.flatnonzero(((pr["tp"] <= pd.Timestamp(Y - 1, 12, 31)) & (pr["tp"] > pd.Timestamp(Y - 2, 12, 31))).to_numpy()) if mutant == "leakA"
                 else np.flatnonzero(((pr["date"].dt.year == Y) & (pr["date"] <= pd.Timestamp(Y, 6, 30))).to_numpy()))
        use = np.union1d(use, extra)
    if check and mutant not in ("leakA", "leakB"):  # утечки обучаются без проверки (подложенная ошибка); что проверка их отвергает — g5_pit_mutants.part_leak
        check_window(pr, use, test, Y)
    t0 = time.time()
    m = lgb.LGBMRegressor(**params(cols, seed, member == "MON")).fit(X[use], ylog[use])
    return {"raw": m.predict(X[test]), "meta": {"member": member, "year": Y, "seed": seed, "b": b, "frac": frac, "mutant": mutant, "n_fit": int(len(fit)), "n_use": int(len(use)),
                                                 "n_drop": int(len(fit) - len(use)), "n_trees": int(m.booster_.num_trees()), "wall_s": round(time.time() - t0, 1)}}


def path_of(tag: str, member: str, Y: int, seed: int, b: int, ext: str = "npy") -> Path:
    return OUT / f"{tag}.{member}.y{Y}.s{seed}.b{b:02d}.{ext}"


def jobs() -> list:
    """Детерминированный список заданий (tag, member, Y, seed, b, frac, mutant). Порядок: известный ответ, чувствительность, мутанты, основной счёт."""
    J = [("full", m, Y, s, 0, 0.0, None) for Y in YEARS for s in SEEDS for m in MEMBERS]
    for fr, tg in ((0.01, "f01"), (0.05, "f05"), (0.0025, "f0025")):
        J += [(tg, m, 2020, 42, b, fr, None) for b in range(1, 9) for m in MEMBERS]
    J += [("mut_maxtgt", m, 2020, 42, 1, FRAC, "maxtgt") for m in MEMBERS]
    J += [("mut_leakA", "F3", 2020, 42, 0, 0.0, "leakA"), ("mut_leakB", "F3", 2020, 42, 0, 0.0, "leakB")]
    J += [("main", m, Y, s, b, FRAC, None) for Y in YEARS for s in SEEDS for b in range(1, B + 1) for m in MEMBERS]
    J += [("r02", m, 2020, 42, b, FRAC, "rows") for b in range(1, 9) for m in MEMBERS]  # контроль схемы: 2 % случайных строк вместо дат (добавлено после запуска основных; в конец списка)
    return J


def f_of(raw: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return np.clip(np.exp(raw), EPS, None)


def ql(y, f) -> np.ndarray:
    r = np.asarray(y, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def m17(D: pd.DataFrame, f: np.ndarray, mask=None) -> float:
    q = pd.DataFrame({"t": D["ticker"].to_numpy(), "q": ql(D["rv"].to_numpy(), f)})
    if mask is not None:
        q = q[np.asarray(mask)]
    return float(q.groupby("t")["q"].mean().mean())


def m17_year(D: pd.DataFrame, f: np.ndarray, year: int) -> float:
    return m17(D, f, (D["date"].dt.year == year).to_numpy())


if __name__ == "__main__":  # самопроверка: предикат даты, запрет имён, прореживание
    try:
        guard(pd.DataFrame({"date": pd.to_datetime(["2026-03-02"])}), "date", "тест")
        raise AssertionError("guard не отказал")
    except SystemExit:
        pass
    try:
        check_path("x_full.parquet")
        raise AssertionError("check_path не отказал")
    except SystemExit:
        pass
    d = np.repeat(pd.date_range("2016-01-01", periods=100).to_numpy("datetime64[ns]"), 3)
    a, c = drop_dates(d, 3, 42), drop_dates(d, 3, 42)
    assert len(a) == 2 and np.array_equal(a, c) and not np.array_equal(a, drop_dates(d, 4, 42))
    print("OK: guard / check_path / drop_dates")
