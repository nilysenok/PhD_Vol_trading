"""Л5: разложение прироста избыточного Шарпа C и D над A (S3, S4) на сохранённых позициях. Только чтение.

Портфель — как stage5c_extended_portfolio.py (run_part1): ALL/EW, 17 бумаг, комиссия 0,05 % × |Δпозиции|,
дни без строки бумаги = доходность 0, позиция 0; процент (1 − экспозиция)·ставка·дни; Шарп = mean(excess)·√252/std(total).
Данные с 02.03.2026 не читаются: date <= CUT применяется при чтении parquet.
"""
from __future__ import annotations

import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metriki_lib as ML  # noqa: E402  (только импорт: загрузка и ставка)

CUT = ML.CUT
ROOT = ML.ROOT
STAGE = ROOT / "moex_volatility/results/final/strategies/walkforward"
EXTP = ROOT / "moex_volatility/results/final/strategies/msp/extended_perstrat.csv"
STRATS = {"S3": "S3_Donchian", "S4": "S4_Supertrend"}
APPS = ("A", "C", "D")
COMM = ML.COMM
K = sqrt(ML.BPY)
YEARS = (2022, 2023, 2024, 2025)
SEED = 20260412
REPS = 2000
MIN_SHIFT = 21


def load_frames(strat: str, ext: bool = False) -> dict:
    """{approach: dict(ret, pos)} — таблицы дата x бумага. ext=True: дописаны янв.-03.02.2026 из V4 (справочно)."""
    out, idx = {}, None
    v4 = ML.load_positions() if ext else None
    for app in APPS:
        w = pd.read_parquet(STAGE / f"wf_positions_{app}.parquet",
                            filters=[("date", "<=", CUT), ("strategy", "==", strat)])
        w["date"] = pd.to_datetime(w["date"])
        w = w[w["date"] >= ML.START][["date", "ticker", "position", "daily_gross_return"]]
        if ext:
            x = v4[(v4.strategy == STRATS[strat]) & (v4.approach == app) & (v4.date >= "2026-01-01")]
            w = pd.concat([w, x[["date", "ticker", "position", "daily_gross_return"]]])
        out[app] = w
        idx = w["date"].drop_duplicates() if idx is None else idx
    idx = pd.DatetimeIndex(sorted(out["A"]["date"].unique()))
    tick = sorted(out["A"]["ticker"].unique())
    fr = {}
    for app, w in out.items():
        pv = w.pivot(index="date", columns="ticker", values="position")
        rv = w.pivot(index="date", columns="ticker", values="daily_gross_return")
        fr[app] = dict(pos=pv.reindex(index=idx, columns=tick).fillna(0.0),
                       ret=rv.reindex(index=idx, columns=tick).fillna(0.0))
    return fr


def portfolio(ret: pd.DataFrame, pos: pd.DataFrame, kr: pd.Series, comm: float = COMM) -> dict:
    """Дневные ряды EW-портфеля: gross, comm, exp, fdr, total, excess (как run_part1 + calc_excess_sharpe)."""
    n = ret.shape[1]
    p = pos.to_numpy(float)
    dp = np.abs(np.diff(p, axis=0, prepend=np.zeros((1, n))))
    idx = ret.index
    rf = kr.reindex(idx).ffill().bfill().to_numpy(float) / 100.0 / 365.0
    cd = np.r_[1.0, np.diff(idx.values).astype("timedelta64[D]").astype(float)]
    # равные веса 1/n: среднее по бумагам (без BLAS-matmul — на этой сборке numpy он даёт ложные предупреждения)
    gross, cm, ex = ret.to_numpy(float).mean(axis=1), (dp * comm).mean(axis=1), np.abs(p).mean(axis=1)
    fdr = np.maximum(0.0, 1.0 - ex) * rf * cd
    total = gross - cm + fdr
    return dict(idx=idx, gross=gross, comm=cm, exp=ex, fdr=fdr, total=total, rfcd=rf * cd,
                excess=total - rf * cd)


def cut_period(P: dict, mask: np.ndarray) -> dict:
    return {k: v[mask] for k, v in P.items()}


def sharpe(P: dict) -> float:
    s = np.std(P["total"], ddof=1)
    return float(np.mean(P["excess"]) * K / s) if s > 1e-12 else 0.0


def sharpe_after_comm(P: dict) -> float:
    """Торговый Шарп после комиссии, без ставки и без процента: (gross − comm). Не равен `sharpe_trading` stage5c."""
    r = P["gross"] - P["comm"]
    s = np.std(r, ddof=1)
    return float(np.mean(r) * K / s) if s > 1e-12 else 0.0


def sharpe_stage5c_gross(P: dict) -> float:
    """`sharpe_trading` stage5c: Шарп gross-доходности, до комиссии, без ставки (так напечатан в extended_perstrat.csv)."""
    s = np.std(P["gross"], ddof=1)
    return float(np.mean(P["gross"]) * K / s) if s > 1e-12 else 0.0


ORDERS = ("sym", "vol_first", "num_first")


def decompose(PA: dict, PX: dict, term_fdr: bool = True, order: str = "sym") -> dict:
    """Точное тождество S_X − S_A = Т_торговля + Т_комиссия + Т_процент + Т_волатильность.

    Числитель N = mean(excess) = mean(gross) − mean(comm) + mean(fdr) − mean(rf·cd); σ = std(total); S = K·N/σ.
    Разложение произведения зависит от порядка (доли — не единственные):
      sym        ΔN·(1/σ_A+1/σ_X)/2 + (N_A+N_X)/2·Δ(1/σ)   (симметричный);
      vol_first  N_A·Δ(1/σ) + ΔN/σ_X                       (сначала волатильность, числитель при новой σ);
      num_first  ΔN/σ_A + N_X·Δ(1/σ)                       (сначала числитель, волатильность при новом N).
    term_fdr=False — мутация «слагаемое процента выброшено» (тест обязан поймать)."""
    if order not in ORDERS:
        raise ValueError(order)
    sa, sx = np.std(PA["total"], ddof=1), np.std(PX["total"], ddof=1)
    na, nx = float(PA["excess"].mean()), float(PX["excess"].mean())
    ibar = {"sym": 0.5 * (1 / sa + 1 / sx), "vol_first": 1 / sx, "num_first": 1 / sa}[order]
    nbar = {"sym": 0.5 * (na + nx), "vol_first": na, "num_first": nx}[order]
    d = lambda k: float(PX[k].mean() - PA[k].mean())  # noqa: E731
    t = dict(S_A=sharpe(PA), S_X=sharpe(PX),
             T_trade=K * d("gross") * ibar, T_comm=-K * d("comm") * ibar,
             T_fdr=K * d("fdr") * ibar if term_fdr else 0.0,
             T_vol=K * nbar * (1 / sx - 1 / sa))
    t["dS"] = t["S_X"] - t["S_A"]
    t["residual"] = t["dS"] - (t["T_trade"] + t["T_comm"] + t["T_fdr"] + t["T_vol"])
    return t


def entries(pos: pd.DataFrame) -> np.ndarray:
    """Вход: 0→±1 или смена знака (дата x бумага, bool)."""
    p = pos.to_numpy(float)
    prev = np.vstack([np.zeros((1, p.shape[1])), p[:-1]])
    return (p != 0) & ((prev == 0) | (np.sign(p) != np.sign(prev)))


def runs(pos: pd.DataFrame) -> int:
    """Число серий ненулевой позиции (как «сделок» в calc_excess_sharpe: смена знака без нуля не новая сделка)."""
    p = pos.to_numpy(float)
    prev = np.vstack([np.zeros((1, p.shape[1])), p[:-1]])
    return int(((p != 0) & (prev == 0)).sum())


def year_rows(strat: str, fr: dict, kr: pd.Series, years=YEARS) -> pd.DataFrame:
    P = {a: portfolio(fr[a]["ret"], fr[a]["pos"], kr) for a in APPS}
    ent = {a: entries(fr[a]["pos"]) for a in APPS}
    rows = []
    for y in years:
        m = P["A"]["idx"].year == y
        row = dict(strategy=strat, year=y, days=int(m.sum()))
        for a in APPS:
            q = cut_period(P[a], m)
            row.update({f"sharpe_{a}": sharpe(q), f"ret_{a}": q["total"].mean() * ML.BPY * 100,
                        f"vol_{a}": q["total"].std(ddof=1) * K * 100, f"expo_{a}": q["exp"].mean() * 100,
                        f"trades_{a}": int(ent[a][m].sum()), f"trading_ret_{a}": (q["gross"] - q["comm"]).mean() * ML.BPY * 100})
        for a in ("C", "D"):
            for k in ("sharpe", "ret", "vol", "expo", "trades", "trading_ret"):
                row[f"d{k}_{a}"] = row[f"{k}_{a}"] - row[f"{k}_A"]
        rows.append(row)
    return pd.DataFrame(rows)


def _trade_stats(gross: np.ndarray, p: np.ndarray, rfcd: np.ndarray) -> tuple:
    """EW-портфель: (чистая торговая доходность годовых %, торговый Шарп после комиссии, избыточный Шарп со ставкой на свободный капитал)."""
    dp = np.abs(np.diff(p, axis=0, prepend=np.zeros((1, p.shape[1]))))
    r = (gross - dp * COMM).mean(axis=1)
    tot = r + (1.0 - np.abs(p).mean(axis=1)) * rfcd
    s, st = r.std(ddof=1), tot.std(ddof=1)
    return (float(r.mean() * ML.BPY * 100), (float(r.mean() / s * K) if s > 1e-12 else 0.0),
            float((tot - rfcd).mean() / st * K) if st > 1e-12 else 0.0)


def masked_stats(fr: dict, app: str, shift: int, rfcd: np.ndarray) -> tuple:
    """Статистика контроля: A, умноженная на маску «в позиции у app», циклически сдвинутую на shift дней."""
    A, rA = fr["A"]["pos"].to_numpy(float), fr["A"]["ret"].to_numpy(float)
    keep = np.roll((fr[app]["pos"].to_numpy(float) != 0).astype(float), shift, axis=0)
    return _trade_stats(rA * keep, A * keep, rfcd)


def random_cut_control(fr: dict, app: str, kr: pd.Series, reps: int = REPS, seed: int = SEED, min_shift: int = MIN_SHIFT) -> dict:
    """Контроль без модели: маска «в позиции/отсечено» X сдвигается по времени циклически (общий сдвиг для всех бумаг).

    Нулевой сдвиг запрещён (min_shift ≥ 1): иначе контроль воспроизводит сам фильтр. p = (1 + #{сдвигов ≥ факта}) / (1 + reps);
    минимум возможного p = 1/(1 + reps). Три статистики: чистая торговая доходность, торговый Шарп, избыточный Шарп (со ставкой)."""
    if min_shift < 1:
        raise ValueError("нулевой сдвиг воспроизводит фактический фильтр")
    n = len(fr["A"]["pos"])
    A, X = fr["A"]["pos"].to_numpy(float), fr[app]["pos"].to_numpy(float)
    rfcd = portfolio(fr["A"]["ret"], fr["A"]["pos"], kr)["rfcd"]
    base = np.array(_trade_stats(fr["A"]["ret"].to_numpy(float), A, rfcd))
    gain = np.array(_trade_stats(fr[app]["ret"].to_numpy(float), X, rfcd)) - base
    rng = np.random.default_rng(seed)
    sh = rng.integers(min_shift, n - min_shift + 1, size=reps)
    ng = np.array([masked_stats(fr, app, int(s), rfcd) for s in sh]) - base
    p = [(1 + int((ng[:, i] >= gain[i]).sum())) / (1 + reps) for i in range(3)]
    out = dict(reps=reps, seed=seed, share_days_kept=float(((X != 0).sum()) / max((A != 0).sum(), 1)))
    for i, nm in enumerate(("ret", "sharpe_after_comm", "sharpe_excess")):
        out.update({f"gain_{nm}": gain[i], f"null_{nm}_mean": float(ng[:, i].mean()), f"null_{nm}_q95": float(np.quantile(ng[:, i], .95)),
                    f"p_{nm}": p[i]})
    return out


def variant_rows(strat: str, ew: dict) -> pd.DataFrame:
    """Вклад выбора варианта: best_variant напечатанного (extended_perstrat.csv, inst) против ALL/EW (пересчёт)."""
    d = pd.read_csv(EXTP)
    d = d[(d.strategy == strat) & (d.comm_label == "inst") & d.approach.isin(APPS)]
    rows = []
    for a in APPS:
        b = d[(d.approach == a) & (d.best_variant == True)].iloc[0]  # noqa: E712
        e = d[(d.approach == a) & (d.selection == "ALL") & (d.weight_scheme == "EW")].iloc[0]
        rows.append(dict(strategy=strat, approach=a, printed_best=b.sharpe_excess,
                         best_variant=f"{b.selection}/{b.weight_scheme}", printed_all_ew=e.sharpe_excess,
                         recomputed_all_ew=ew[a], variant_gain=b.sharpe_excess - e.sharpe_excess))
    return pd.DataFrame(rows)
