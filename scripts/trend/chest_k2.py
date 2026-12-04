"""Л13 (Т-003, круг 2): блок «потолок и контроль» для лучшего из 36 — DSR (Бейли — Лопес де Прадо), честная половина по подпериодам.
Счёт пишет csv в docs/plany/trend/chest/krug2/; текст CHEST_KRUG2.md — chest_doc2.py из этих csv и реестра. Ничего не подбирается.
"""
from __future__ import annotations

import sys
from math import e, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_itog_lib as AI  # noqa: E402
import chest_lib as CL  # noqa: E402

DIR = CL.OUT / "krug2"
HALVES = {"2022–2023": (2022, 2023), "2024–2025": (2024, 2025)}
EULER = 0.5772156649015329
KEY = ("A", "ALL", "EW", "inst")                      # ячейка stage5c: подход A, все бумаги, равные веса, комиссия оценки


def moments(x):
    """Асимметрия и эксцесс (НЕ избыточный: нормаль = 3) по моментам выборки (деление на n)."""
    x = np.asarray(x, float)
    d = x - x.mean()
    m2 = np.mean(d ** 2)
    return float(np.mean(d ** 3) / m2 ** 1.5), float(np.mean(d ** 4) / m2 ** 2)


def dsr(sr_ann, trials_ann, n_obs, skew, kurt, n_trials=None, ppy=252):
    """Deflated Sharpe Ratio (Bailey, López de Prado 2014). Всё в шкале одного дня: SR = SR_год/√ppy, V = дисперсия Шарпов испытаний (ddof=1)/ppy.
    SR0 = √V · ((1−γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e))); DSR = Φ((SR − SR0)·√(T−1) / √(1 − skew·SR + (kurt−1)/4·SR²)).
    Возвращает (DSR, SR0 в годовой шкале)."""
    n = int(n_trials or len(trials_ann))
    if n < 2:
        raise ValueError("DSR требует N ≥ 2 испытаний")
    nd = NormalDist()
    v = float(np.var(np.asarray(trials_ann, float), ddof=1)) / ppy
    sr0 = sqrt(v) * ((1 - EULER) * nd.inv_cdf(1 - 1 / n) + EULER * nd.inv_cdf(1 - 1 / (n * e)))
    sr = sr_ann / sqrt(ppy)
    den2 = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    if den2 <= 0:
        raise ValueError(f"знаменатель DSR не положителен: {den2}")
    return nd.cdf((sr - sr0) * sqrt(n_obs - 1) / sqrt(den2)), sr0 * sqrt(ppy)


def sub_indicators(pos, years):
    """12 показателей на подпериоде (годы years): Шарп избыточный — stage5c с OOS_YEARS = years (Δпозиции по всей истории); остальные пять —
    compute_per_ticker_stats по строкам подпериода (среднее по 17 бумагам; Δпозиции первого дня подпериода — от нуля)."""
    p = pos[pos["date"].dt.year.isin(years)]
    agg = AI.agg_indicators(AI.per_ticker_table(p))
    res, _ = AI.run_cells(pos, CL.kr_diss(), years=tuple(years), light=True)
    out = {}
    for s in CL.STRATS:
        out[(s, "sharpe")] = float(AI.pick(res, s, "ALL", "EW")["sharpe_excess"])
        out.update({(s, k): float(agg[s][k]) for k in CL.IND[1:]})
    return out


def honest_half(mera_a, mera_b, free):
    """Честная половина: вариант выбирается по мере на подпериоде A, оценивается на подпериоде B. mera_a, mera_b — {имя: мера}; free — {имя: число
    свободных решений} (при равенстве меры — проще). Возвращает (имя, мера на A, мера на B, место на B среди всех по мере, 1 = лучший)."""
    pick = min(mera_a, key=lambda n: (mera_a[n], free[n], n))
    rank_b = 1 + sum(1 for n in mera_b if mera_b[n] < mera_b[pick])
    return pick, mera_a[pick], mera_b[pick], rank_b


def best36(r):
    rk = r[~r["name"].str.endswith("-zap") & (r["num"] > 0) & (r["num"] <= 36)]
    if len(rk) != 36 or sorted(rk["num"]) != list(range(1, 37)):
        raise SystemExit(f"в реестре {len(rk)} вариантов, нужно 36 (№ 1–36): сначала chest.py --run krug2")
    return rk


def run():
    DIR.mkdir(parents=True, exist_ok=True)
    rk = best36(CL.read_reestr())
    allc = CL.all_cfgs()
    rows = []
    for x in rk.sort_values("num").itertuples():
        pos = CL.read_pos(CL.OUT / x.name / "daily_positions.parquet")
        for h, yrs in HALVES.items():
            v = sub_indicators(pos, yrs)
            dev = CL.deviations(v)
            rows.append({"name": x.name, "num": x.num, "half": h, **{f"{s}_{k}": v[(s, k)] for s in CL.STRATS for k in CL.IND},
                         "mera_pct": CL.mera(dev), "free": CL.free_decisions(allc[x.name])})
        print(x.num, x.name, "подпериоды посчитаны", flush=True)
    sp = pd.DataFrame(rows)
    sp.to_csv(DIR / "podperiody.csv", index=False)
    hh = []
    h1, h2 = list(HALVES)
    free = dict(zip(rk["name"], [CL.free_decisions(allc[n]) for n in rk["name"]]))
    for a, b in ((h1, h2), (h2, h1)):
        ma = dict(sp[sp["half"] == a].set_index("name")["mera_pct"])
        mb = dict(sp[sp["half"] == b].set_index("name")["mera_pct"])
        n, m_a, m_b, rank_b = honest_half(ma, mb, free)
        row = sp[(sp["half"] == b) & (sp["name"] == n)].iloc[0]
        hh.append({"choose_on": a, "evaluate_on": b, "name": n, "mera_choose": m_a, "mera_eval": m_b, "rank_on_eval": rank_b,
                   "best_on_eval": min(mb, key=mb.get), "mera_best_on_eval": min(mb.values()),
                   **{f"{s}_{k}": row[f"{s}_{k}"] for s in CL.STRATS for k in CL.IND}})
    pd.DataFrame(hh).to_csv(DIR / "chestnaya_polovina.csv", index=False)
    dsr_rows(rk)
    return 0


def dsr_rows(rk):
    """DSR избыточного Шарпа портфеля ALL/EW лучшего из 36 по обеим стратегиям; N = 36, дисперсия — по Шарпам 36 вариантов той же стратегии."""
    b = CL.best(rk)
    pos = CL.read_pos(CL.OUT / b["name"] / "daily_positions.parquet")
    _, ser = AI.run_cells(pos, CL.kr_diss(), light=True)
    out = []
    for s in CL.STRATS:
        c = ser[(s,) + KEY]
        ex, tot = c["excess_ret"].to_numpy(float), c["total_ret"].to_numpy(float)
        sr = float(ex.mean() * sqrt(252) / tot.std(ddof=1))
        sk, ku = moments(ex)
        trials = rk[f"{s}_sharpe"].to_numpy(float)
        d, sr0 = dsr(sr, trials, len(ex), sk, ku, n_trials=len(trials))
        out.append({"strategy": s, "name": b["name"], "sharpe_series": sr, "sharpe_reestr": float(b[f"{s}_sharpe"]), "T": len(ex), "skew": sk,
                    "kurt": ku, "N": len(trials), "var_trials_annual": float(np.var(trials, ddof=1)), "sr0_annual": sr0, "dsr": d,
                    "trials_min": float(trials.min()), "trials_max": float(trials.max())})
    pd.DataFrame(out).to_csv(DIR / "dsr.csv", index=False)


if __name__ == "__main__":
    # самопроверка формулы на известном ответе: V = 0, SR0 = 0 → DSR = Φ(SR·√(T−1)) при нормальных данных (skew 0, kurt 3): den = √(1 + SR²/2)
    d, sr0 = dsr(1.0, [1.0, 1.0, 1.0], 253, 0.0, 3.0)
    sr = 1 / sqrt(252)
    assert sr0 == 0.0 and abs(d - NormalDist().cdf(sr * sqrt(252) / sqrt(1 + sr * sr / 2))) < 1e-12
    print("OK")
