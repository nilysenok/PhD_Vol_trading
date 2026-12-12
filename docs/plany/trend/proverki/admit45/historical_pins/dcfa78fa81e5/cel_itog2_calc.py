"""Т-005/Т-006, Л33: чистые функции итога кругов 8–10 (`CEL_ITOG2.md`) — выбор лучшего варианта по основному периоду, показатели в двух периодах и строка января–февраля 2026,
таблица бумаг, блочный бутстрап пары (Шарп каждой стратегии и мера пары), DSR, корреляция открытых точек, разработка против ворот. Бары не читают: сохранённые ряды открытий и таблицы."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_itog_lib as L  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_metr as M  # noqa: E402
import chest_boot as CB  # noqa: E402

MAIN, P25, P26 = K.MAIN, "2022_2025", "2026"
STRATS = K.STRATS
DIV_TAGS = ("+dv", "+dvs", "+exd", "+runA", "+runB")


def best_num(kmap, period=MAIN):
    """Номер открытия с наименьшей `mera_pair_k` периода `period` (по умолчанию — основной, 03.01.2022 … 03.02.2026); равенство — раньше. Период без меры (строка 2026) — отказ: по ней ничего не выбирается."""
    vals = {}
    for n, d in kmap.items():
        x = d[period]["mera_pair_k"]
        if x in ("", None):
            raise ValueError(f"период {period}: меры нет, по нему лучший вариант не выбирается")
        vals[n] = (round(float(x), 9), int(n))
    return min(vals.values())[1]


def compact(wc, wn, kr, strat):
    """Показатели точки по её рядам: {период: {c: …, n: …}} для основного периода и 2022–2025 (close и next); ключи — `cel_kal.KEYS` (+ ret_per, ntr)."""
    out = {}
    for key in (MAIN, P25):
        c, n = K.strat_values(wc, kr, strat, key)[0], K.strat_values(wn, kr, strat, key)[0]
        out[key] = {"c": {k: _num(v) for k, v in c.items()}, "n": {k: _num(v) for k, v in n.items()}}
    return out


def _num(v):
    return None if v is None or (isinstance(v, float) and v != v) else float(v)


def pair_mera(a, b):
    """Мера пары по двум мерам стратегий; одна из них не определена — None."""
    return None if a is None or b is None else max(a, b)


def year_rows(wc, wn, kr):
    """Шарп и доходность по периодам 2022, 2023, 2024, 2025 и янв–фев 2026 (`cel_itog_lib.period_rows`): у 2026 Шарп не печатается (27 сессий); сумма за период и число сессий — всегда."""
    return L.period_rows(wc, wn, kr)


def ticker_rows(wc, key, share=None):
    """17 бумаг одной стратегии в периоде `key`: доля дней в отборе, вклад в доходность портфеля (%/год, календарная шкала; Σ(G − C)/17 / лет), число сделок (входов; вес входа делится на k = 17/N)."""
    _, start, end, years = next(p for p in K.PERIODS if p[0] == key)
    rows = M.rows_of(wc, start, end)
    out = []
    for j, t in enumerate(D.TICKERS):
        contrib = float((wc.G[rows, j] - wc.C[rows, j]).sum()) / M.NT / years * 100
        out.append({"ticker": t, "share": None if share is None else share.get(t), "contrib": contrib, "ntr": float(wc.E[rows, j].sum()) / wc.scale})
    return out


def entries_per_ticker_year(wc, key=MAIN):
    """Сделок (входов) на бумагу в год по единичной позиции: Σ входов 17 бумаг (вес входа делится на scale = 17/N, `ticker_rows`) / 17 / календарные годы периода. Показатель карточки `tpy_k` — тот же счёт,
    но с весом позиции (вход весит scale), поэтому у весов 1/N он в scale раз больше."""
    years = next(p for p in K.PERIODS if p[0] == key)[3]
    return sum(r["ntr"] for r in ticker_rows(wc, key)) / M.NT / years


def boot_inputs(w, kr, key=MAIN):
    """Всё, что нужно бутстрапу пары от одной стратегии: портфельные ряды окна и ряды бумаг (единичная позиция: делятся на scale)."""
    _, start, end, years = next(p for p in K.PERIODS if p[0] == key)
    rows = M.rows_of(w, start, end)
    ps = L.port_series(w, rows, kr)
    unit = (w.G[rows] - w.Ct[rows]) / w.scale
    act = np.abs(w.P[rows]) > 0
    return {"ps": ps, "unit": unit, "act": act, "years": years, "T": int(rows.sum()), "inpos": act.any(axis=0)}


def boot_values(bi, strat, idx):
    """Шарп, доходность (%/год), просадка (среднее по бумагам, %), доля прибыльных дней (%) и мера стратегии по каждому повтору (idx: повторы × T индексов дней). Определения — `cel_kal.stats_kal`."""
    ps, t = bi["ps"], M.TARGETS[strat]
    ex, tot, net = ps["ex"][idx], ps["tot"][idx], ps["net"][idx]
    sd = tot.std(axis=1, ddof=1)
    sharpe = np.where(sd > 1e-12, ex.mean(axis=1) * np.sqrt(252) / np.where(sd > 1e-12, sd, 1.0), 0.0)
    ret = net.sum(axis=1) / bi["years"] * 100
    dds, wrs = [], []
    for j in np.flatnonzero(bi["inpos"]):
        u, a = bi["unit"][:, j][idx], bi["act"][:, j][idx]
        cum = np.cumsum(u, axis=1)
        dds.append((np.maximum.accumulate(cum, axis=1) - cum).max(axis=1) * 100)
        n_act = a.sum(axis=1)
        wrs.append(np.where(n_act > 0, ((u > 0) & a).sum(axis=1) / np.maximum(n_act, 1) * 100, np.nan))
    dd = -np.mean(dds, axis=0)
    wr = np.nanmean(wrs, axis=0)
    lag = np.stack([np.maximum(0.0, (t["sharpe"] - sharpe) / t["sharpe"]), np.maximum(0.0, (t["ret"] - ret) / t["ret"]),
                    np.maximum(0.0, (np.abs(dd) - abs(t["dd"])) / abs(t["dd"])), np.maximum(0.0, (t["wr"] - wr) / t["wr"])])
    return {"sharpe": sharpe, "ret": ret, "dd": dd, "wr": wr, "mera": lag.max(axis=0)}


def bootstrap_pair(w3, w4, kr, seed=L.SEED, block=L.BLOCK, repeats=L.REPEATS):
    """Блочный бутстрап по дням (блок 20 сессий, 2000 повторов, `seed`; одни и те же дни у S3 и S4): точка и 90 %-й интервал Шарпа каждой стратегии и меры пары; доля повторов с мерой ≤ 50 %."""
    bis = {"S3": boot_inputs(w3, kr), "S4": boot_inputs(w4, kr)}
    T = bis["S3"]["T"]
    idx = CB.block_indices(T, block, repeats, np.random.default_rng(seed))
    pt = np.arange(T)[None, :]
    rep, point = {s: boot_values(bis[s], s, idx) for s in STRATS}, {s: boot_values(bis[s], s, pt) for s in STRATS}
    pr, pp = np.maximum(rep["S3"]["mera"], rep["S4"]["mera"]), max(float(point["S3"]["mera"][0]), float(point["S4"]["mera"][0]))
    q = lambda x: [float(np.percentile(x, 5)), float(np.percentile(x, 95))]  # noqa: E731
    out = {"seed": seed, "block": block, "repeats": repeats, "T": T, "mera_pair": {"point": pp, "lo_hi": q(pr), "share_le_50": float((pr <= 0.5).mean())}}
    for s in STRATS:
        out[s] = {"sharpe": {"point": float(point[s]["sharpe"][0]), "lo_hi": q(rep[s]["sharpe"])}, "share_above_zero": float((rep[s]["sharpe"] > 0).mean()),
                  "mera": {"point": float(point[s]["mera"][0]), "lo_hi": q(rep[s]["mera"])}, "ret": {"point": float(point[s]["ret"][0]), "lo_hi": q(rep[s]["ret"])}}
    return out


def subset_pair(w3, w4, kr, drop_from=L.OUTLIER_WINDOW[0], drop_to=L.OUTLIER_WINDOW[1]):
    """Те же показатели пары без сессий окна [drop_from, drop_to] (по умолчанию — 21.02 … 15.04.2022): ряды укорачиваются, число лет — пропорционально оставшимся дням. {S3: {…}, S4: {…}, pair, removed}."""
    bis = {"S3": boot_inputs(w3, kr), "S4": boot_inputs(w4, kr)}
    d = bis["S3"]["ps"]["dates"]
    keep = ~((d >= pd.Timestamp(drop_from)) & (d <= pd.Timestamp(drop_to)))
    idx, out = np.flatnonzero(keep)[None, :], {}
    for s in STRATS:
        v = boot_values(dict(bis[s], years=bis[s]["years"] * idx.shape[1] / bis[s]["T"]), s, idx)
        out[s] = {k: float(x[0]) for k, x in v.items()}
    return {**out, "pair": max(out["S3"]["mera"], out["S4"]["mera"]), "removed": int((~keep).sum())}


def dsr_table(ws, rows, attempts, kr):
    """DSR пары по двум стратегиям при N = число открытий и N = попытки + открытия; разброс — по Шарпам всех открытий (повторы точек считаются) и по разным точкам. ws — {S3: wc, S4: wc} лучшей пары."""
    out = []
    for s in STRATS:
        ps = L.port_series(ws[s], M.rows_of(ws[s], *L.WIN), kr)
        seen = {}
        for r in rows:
            seen.setdefault(r[s.lower()], float(r[f"{s}_sharpe"]))
        for kind, trials in (("все открытия", [float(r[f"{s}_sharpe"]) for r in rows]), ("разные точки", list(seen.values()))):
            for n in (len(rows), attempts + len(rows)):
                try:
                    out.append({"strat": s, "kind": kind, "N": n, "trials": len(trials), **L.dsr(ps, trials, n_trials=n)})
                except ValueError:
                    out.append({"strat": s, "kind": kind, "N": n, "trials": len(trials), "dsr": None})
    return out


def median_corr(series):
    """Медиана попарных корреляций (Пирсон) дневных рядов; ряды разной длины или меньше двух — NaN. series: список массивов одной длины."""
    if len(series) < 2 or len({len(x) for x in series}) != 1:
        return float("nan"), len(series)
    c = np.corrcoef(np.vstack(series))
    return float(np.median(c[np.triu_indices(len(series), 1)])), len(series)


def is_div(name):
    return any(name.endswith(t) for t in DIV_TAGS)


def dev_vs_gate(reestr, rows):
    """Разработка против ворот по разным открытым точкам: для S3, S4 и вместе — отдельно с дивидендным правилом и без и всего: число точек, средний Шарп разработки и ворот, Спирмен, совпадение знака."""
    dev, seen = dict(zip(reestr["name"], reestr["sharpe"])), {}
    for r in rows:
        for s in STRATS:
            seen.setdefault((s, r[s.lower()]), float(r[f"{s}_sharpe"]))
    out = {}
    for grp, pick in (("S3", lambda s, n: s == "S3"), ("S4", lambda s, n: s == "S4"), ("вместе", lambda s, n: True)):
        for sub, flt in (("без дивидендов", lambda n: not is_div(n)), ("с дивидендами", is_div), ("все", lambda n: True)):
            xs = [(dev[n], g) for (s, n), g in seen.items() if pick(s, n) and flt(n)]
            if not xs:
                continue
            a, b = [x[0] for x in xs], [x[1] for x in xs]
            out[(grp, sub)] = {"n": len(xs), "dev": float(np.mean(a)), "gate": float(np.mean(b)), "rho": L.spearman(a, b),
                               "same": sum((x > 0) == (y > 0) and (x < 0) == (y < 0) for x, y in xs)}
    return out


if __name__ == "__main__":
    assert best_num({"1": {MAIN: {"mera_pair_k": "0.5"}}, "2": {MAIN: {"mera_pair_k": "0.4"}}}) == 2
    assert pd.isna(median_corr([np.ones(3)])[0])
    print("OK")
