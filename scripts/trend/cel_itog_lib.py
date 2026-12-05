"""Т-004, Л26: чистые функции итога по лучшему варианту (открытие 13) — портфельные ряды, Шарп по периодам, бутстрап, DSR, дни-выбросы, таблица бумаг, комиссия.
Данные баров не читает: только сохранённые ряды открытых пар (`cel/vorota/<№>/`) и таблицы. Определения — `cel_metr` (Шарп, шесть показателей), `chest_boot` (бутстрап),
`chest_k2` (DSR), `cel_wrt` (исправленная доля прибыльных дней) — те же, что в Т-003 и на воротах."""
from __future__ import annotations

import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_wrt as W  # noqa: E402
import chest_boot as CB  # noqa: E402
import chest_k2 as K2  # noqa: E402

WIN = (pd.Timestamp("2022-01-03"), D.LAST["vorota"])
SEED, BLOCK, REPEATS = 20261205, 20, 2000
PERIODS = [("2022", "2022-01-01", "2022-12-31"), ("2023", "2023-01-01", "2023-12-31"), ("2024", "2024-01-01", "2024-12-31"), ("2025", "2025-01-01", "2025-12-31"),
           ("янв–фев 2026", "2026-01-01", "2026-02-03")]
OUTLIER_WINDOW = ("2022-02-21", "2022-04-15")
OUTLIER_DAY = "2022-02-24"
MIN_N = 30                                      # меньше сессий в периоде — Шарп и годовая доходность не считаются («—», как `cel_metr.sharpe`); январь–февраль 2026 — 27 сессий


def port_series(w, rows, kr):
    """Портфель 1/17 на днях окна `rows` — те же формулы, что `cel_metr.sharpe` (stage5c): {dates, net, expo, rf, ex (избыточная), tot (полная)}.
    Ставка и календарные дни берутся по ВСЕМУ окну (для среза года ставка не теряется: ряд диссертации кончается 30.12.2025, дальше — протяжка вперёд)."""
    dates = pd.DatetimeIndex(w.dates[rows])
    wt = np.full(M.NT, 1.0 / M.NT)
    net = (w.G[rows] - w.C[rows]) @ wt
    expo = np.abs(w.P[rows]) @ wt
    cd = M.AI.cal_days(dates)
    kra = kr.reindex(dates).ffill().bfill().values
    rf = kra / 365.0
    tot = net + np.maximum(0.0, 1.0 - expo) * rf * cd - np.maximum(0.0, expo - 1.0) * (kra + 0.02) / 365.0
    return {"dates": dates, "net": net, "expo": expo, "rate": kra, "ex": tot - rf * cd, "tot": tot}


def fact_rate(kind, last=None):
    """Фактическая ключевая ставка (`macro` — `key_rate_cbr`, как в абсолютном фильтре; `vladelec` — ряд владельца) по календарным дням до `last` (по умолчанию — конец окна ворот): значение действует до следующего изменения.
    Читает файл ставок, не бары."""
    last = D.LAST["vorota"] if last is None else last
    k = D.L.kr_series(kind)
    k = k[k.index <= last]
    return k.reindex(pd.date_range(k.index[0], last, freq="D"), method="ffill")


def sharpe_at_rate(w, kr):
    """Шарп портфеля на окне ворот при ряде ставки `kr` (тот же счёт, что у основного Шарпа, подменена только ставка)."""
    ps = port_series(w, M.rows_of(w, *WIN), kr)
    return sharpe_of(ps["ex"], ps["tot"])


def sharpe_of(ex, tot, min_n=2):
    """Избыточный Шарп: mean(ex)·√252 / std(tot, ddof = 1); меньше min_n наблюдений — NaN; нулевой разброс — 0."""
    ex, tot = np.asarray(ex, float), np.asarray(tot, float)
    if len(tot) < min_n or len(tot) < 2:
        return float("nan")
    sd = float(np.std(tot, ddof=1))
    return float(np.mean(ex) * sqrt(252) / sd) if sd > 1e-12 else 0.0


def ret_of(net, n=None):
    """Доходность %/год как `ret` карточки: сумма дневных доходностей / (число сессий / 252)."""
    n = len(net) if n is None else n
    return float(np.sum(net)) / max(n / 252.0, 0.01) * 100.0


def period_rows(wc, wn, kr, periods=PERIODS, win=WIN):
    """Шарп и доходность по периодам, оба исполнения (close, next): сессий, ставка (среднее, %), Шарп, доходность %/год, сумма за период %."""
    rows = M.rows_of(wc, *win)
    pc, pn = port_series(wc, rows, kr), port_series(wn, rows, kr)
    out = []
    for name, a, b in periods:
        m = (pc["dates"] >= pd.Timestamp(a)) & (pc["dates"] <= pd.Timestamp(b))
        n = int(m.sum())
        row = {"period": name, "n": n, "rate": float(pc["rate"][m].mean() * 100) if n else float("nan"), "expo": float(pc["expo"][m].mean() * 100) if n else float("nan")}
        for tag, ps in (("c", pc), ("n", pn)):
            row[f"sharpe_{tag}"] = sharpe_of(ps["ex"][m], ps["tot"][m], MIN_N)
            row[f"ret_{tag}"] = ret_of(ps["net"][m]) if n >= MIN_N else float("nan")      # годовое выражение короткого периода — шум: печатается только сумма
            row[f"sum_{tag}"] = float(ps["net"][m].sum() * 100)
        out.append(row)
    return out


def bootstrap(ps, target, seed=SEED, block=BLOCK, repeats=REPEATS):
    """Блочный бутстрап по дням портфеля (блок 20 сессий, 2000 повторов): точка, 90 %-е интервалы Шарпа и доходности, доли повторов выше цели и выше нуля."""
    sh, rt = CB.boot_stats(ps["ex"], ps["tot"], ps["net"], seed=seed, block=block, repeats=repeats)
    return {"sharpe": sharpe_of(ps["ex"], ps["tot"]), "ret": float(ps["net"].mean() * 252 * 100), "target": target, "seed": seed, "block": block, **CB.summarize(sh, rt, target)}


def dsr(ps, trials, n_trials=None):
    """DSR избыточного Шарпа портфеля при испытаниях `trials` (годовые Шарпы) — функция Т-003 `chest_k2.dsr`; g3, g4 — по дневному ряду `ex`. Возвращает словарь."""
    sr = sharpe_of(ps["ex"], ps["tot"])
    sk, ku = K2.moments(ps["ex"])
    d, sr0 = K2.dsr(sr, trials, len(ps["ex"]), sk, ku, n_trials=n_trials or len(trials))
    return {"sharpe": sr, "T": len(ps["ex"]), "skew": sk, "kurt": ku, "N": int(n_trials or len(trials)), "var": float(np.var(np.asarray(trials, float), ddof=1)), "sr0": sr0, "dsr": d}


def top_days(ps, k=5):
    """Вклад k лучших дней: (доля в сумме дневных доходностей портфеля, даты, их доходности %, сумма за окно %)."""
    net, dates = ps["net"], ps["dates"]
    i = np.argsort(-net, kind="stable")[:k]
    tot = float(net.sum())
    return {"share": float(net[i].sum() / tot) if abs(tot) > 1e-12 else float("nan"), "dates": [str(dates[j].date()) for j in i], "vals": [float(net[j] * 100) for j in i],
            "total": tot * 100, "sharpe_wo": sharpe_of(np.delete(ps["ex"], i), np.delete(ps["tot"], i))}


def without_window(ps, start, end):
    """Шарп и доходность без дней окна [start, end] (наблюдения удаляются, ставка и календарь остаются как в полном ряду): (Шарп, %/год, число удалённых дней)."""
    m = (ps["dates"] >= pd.Timestamp(start)) & (ps["dates"] <= pd.Timestamp(end))
    k = ~m
    return {"sharpe": sharpe_of(ps["ex"][k], ps["tot"][k]), "ret": ret_of(ps["net"][k]), "removed": int(m.sum())}


def without_day(ps, day):
    m = ps["dates"] == pd.Timestamp(day)
    k = ~m
    return {"sharpe": sharpe_of(ps["ex"][k], ps["tot"][k]), "removed": int(m.sum()), "day_pct": float(ps["net"][m].sum() * 100) if m.any() else float("nan")}


def scaled(w, mult=1.0, unit=False):
    """Копия Wide: комиссия × mult (0,10 % вместо 0,05 % — mult = 2); unit — позиция единичного веса (деление на scale, просадка и доход бумаги — на единицу позиции)."""
    s = w.scale if unit else 1.0
    return M.Wide(dates=w.dates, P=w.P / s, G=w.G / s, C=w.C * mult / s, Ct=w.Ct * mult / s, E=None if w.E is None else w.E / s, M=w.M, scale=1.0 if unit else w.scale)


def ses(n):
    """«21 сессия», «63 сессии», «126 сессий»."""
    n = int(n)
    return f"{n} " + ("сессия" if n % 10 == 1 and n % 100 != 11 else "сессии" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else "сессий")


def full_ind(wc, wn, kr, strat, win=WIN):
    """Показатели точки на окне: шесть (close), Шарп и доходность next, отставания, доля прибыльных дней исправленная (`wr_t`), мера по ней (`mera_t`), просадка портфеля."""
    r = R.eval_wides(wc, wn, kr, strat, win={"full": win})
    rows = M.rows_of(wc, *win)
    _, wrt = W.wr_pair(wc, rows)
    lw = W.lag_wr_t(strat, wrt)
    r.update(wr_t=wrt, lag_wr_t=lw, mera_t=W.mera_t(r["lag_sharpe"], r["lag_ret"], r["lag_dd"], lw), dd_port=M.dd_port(wc, rows))
    return {k: (float(v) if not isinstance(v, (bool, str)) else v) for k, v in r.items()}


def ticker_table(wc, rows, shares=None):
    """Строки по 17 бумагам для одной стратегии: доля месяцев в отборе, экспозиция и сделок в год единичной позиции, вклад в портфель (%/год: Σ(G−C)/17 / (сессий/252)),
    Шарп единичной позиции (не избыточный: `sharpe_trading`), просадка и доля прибыльных дней (по дням в позиции; нет дней в позиции — NaN)."""
    u = scaled(wc, unit=True)
    tr = M.ticker_rows(u, rows, D.TICKERS).set_index("ticker")
    n = int(rows.sum())
    out = []
    for j, t in enumerate(D.TICKERS):
        contrib = float(((wc.G[rows, j] - wc.C[rows, j]).sum()) / M.NT) / max(n / 252.0, 0.01) * 100
        held = bool((np.abs(wc.P[rows & wc.M[:, j], j]) > 0).any())
        r = tr.loc[t]
        out.append({"ticker": t, "share": None if shares is None else shares.get(t, float("nan")), "expo": float(r["exposure"]), "tpy": float(r["trades_yr"]),
                    "contrib": contrib, "sharpe": float(r["sharpe_trading"]) if held else float("nan"), "dd": -float(r["max_dd_pct"]), "wr": float(r["win_rate"]) if held else float("nan")})
    return out


def load_pair(num, row, root):
    """Сохранённые ряды открытой пары `vorota/<№>/<имя>.parquet` → {S3: (wc, wn), S4: (wc, wn)}; в бары ворот не заходит."""
    return {s: R.load_series(Path(root) / str(num) / f"{row[s.lower()]}.parquet") for s in ("S3", "S4")}


def spearman(x, y):
    """Ранговая корреляция Спирмена (средние ранги при равенстве); меньше трёх пар или нулевой разброс рангов — NaN."""
    a, b = pd.Series(x, dtype=float).rank().to_numpy(), pd.Series(y, dtype=float).rank().to_numpy()
    if len(a) < 3 or a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


if __name__ == "__main__":
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12 and abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
    print("OK")
