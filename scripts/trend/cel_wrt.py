"""Т-004, Л24: исправленная доля прибыльных дней («Уточнения 4» карточки) и производные столбцы реестра: wr_t, lag_wr_t, mera_t, K_t.

Дефект (замечание П12): у бумаги, ни разу не бывшей в позиции в окне оценки, доля прибыльных дней считалась нулём и входила в среднее по бумагам (при отборе бумаг это занижало показатель).
Исправление: wr_t — среднее по бумагам, у которых в окне были дни в позиции (|позиция| > 0); бумага с днями в позиции, но без прибыльных дней, входит нулём. Без отбора (все бумаги торгуют) wr_t = wr.
Остальное — как раньше: lag_wr_t = max(0; (цель − wr_t)/цель); mera_t — наибольшее из lag_sharpe, lag_ret, lag_dd, lag_wr_t; K_t — среднее mera_t по точке и её соседям (те же соседи, что у K).
Прежние столбцы и строки реестра не меняются: новые столбцы дописываются в конец (`add_columns`, текстовая правка).
"""
from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402

WRT_COLS = ["wr_t", "lag_wr_t", "mera_t", "K_t"]


def in_position(w, rows, j):
    """У бумаги j (Wide) в окне rows были дни в позиции."""
    m = rows & w.M[:, j]
    return bool((np.abs(w.P[m, j]) > 0).any())


def wr_pair(w, rows, tickers=D.TICKERS):
    """(wr, wr_t) окна: wr — прежнее среднее по всем бумагам с ≥ 30 днями окна (как `a_itog_lib.agg_indicators`); wr_t — только по бумагам, у которых были дни в позиции.
    Нет ни одной бумаги в позиции — wr_t = 0 (пустая лента: хуже всего, не NaN)."""
    tr = M.ticker_rows(w, rows, tickers)
    allw = [float(r.win_rate) for r in tr.itertuples()]
    got = [float(r.win_rate) for r in tr.itertuples() if in_position(w, rows, tickers.index(r.ticker))]
    return (float(np.mean(allw)) if allw else float("nan")), (float(np.mean(got)) if got else 0.0)


def wr_t(w, rows, tickers=D.TICKERS):
    return wr_pair(w, rows, tickers)[1]


def lag_wr_t(strat, x):
    t = M.TARGETS[strat]["wr"]
    return max(0.0, (t - x) / t)


def mera_t(lag_sharpe, lag_ret, lag_dd, lag_wr):
    """Мера стратегии с исправленной долей прибыльных дней — наибольшее из четырёх отставаний."""
    return max(lag_sharpe, lag_ret, lag_dd, lag_wr)


def columns_of(strat, wr, lag_sharpe, lag_ret, lag_dd):
    """{wr_t, lag_wr_t, mera_t} по значению wr_t и прежним отставаниям (K_t — по соседям, отдельно)."""
    lw = lag_wr_t(strat, wr)
    return {"wr_t": wr, "lag_wr_t": lw, "mera_t": mera_t(lag_sharpe, lag_ret, lag_dd, lw)}


def k_t(mera_by_name, neighbours_by_name):
    """K_t = среднее mera_t по точке и её соседям (меньше — лучше); соседи — те же, что у K."""
    import cel_grid49 as G49
    if set(mera_by_name) & {p.name for p in G49.krug49()}:
        import cel_run49 as R49
        return R49.k_values49(mera_by_name, neighbours_by_name)
    import cel_grid48 as G48
    if set(mera_by_name) & {p.name for p in G48.krug48()}:
        import cel_run48 as R48
        return R48.k_values48(mera_by_name, neighbours_by_name)
    import cel_grid47 as G47
    if set(mera_by_name) & {p.name for p in G47.krug47()}:
        import cel_run47 as R47
        return R47.k_values47(mera_by_name, neighbours_by_name)
    return M.k_values(mera_by_name, neighbours_by_name)


def neighbours_of(name, krug):
    """Имена соседей точки для K — по сетке её круга (как при счёте K этого круга)."""
    import cel_grid as G
    import cel_grid2 as G2
    import cel_grid3 as G3
    import cel_grid4 as G4
    import cel_grid5 as G5
    import cel_grid6 as G6
    import cel_grid7 as G7
    import cel_grid8 as G8
    import cel_grid9 as G9
    import cel_grid10 as G10
    import cel_grid11 as G11
    import cel_grid12 as G12
    import cel_grid13 as G13
    import cel_grid14 as G14
    import cel_grid15 as G15
    import cel_grid16 as G16
    import cel_grid17 as G17
    import cel_grid18 as G18
    import cel_grid19 as G19
    import cel_grid20 as G20
    import cel_grid21 as G21
    import cel_grid22 as G22
    import cel_grid23 as G23
    import cel_grid24 as G24
    import cel_grid25 as G25
    import cel_grid26 as G26
    import cel_grid27 as G27
    import cel_grid28 as G28
    import cel_grid29 as G29
    import cel_grid30 as G30
    import cel_grid31 as G31
    import cel_grid32 as G32
    import cel_grid33 as G33
    import cel_grid34 as G34
    import cel_grid35 as G35
    import cel_grid36 as G36
    import cel_grid37 as G37
    import cel_grid38 as G38
    import cel_grid39 as G39
    import cel_grid40 as G40
    import cel_grid41 as G41
    import cel_grid42 as G42
    import cel_grid43 as G43
    import cel_grid44 as G44
    import cel_grid45 as G45
    import cel_grid46 as G46
    import cel_grid47 as G47
    import cel_grid48 as G48
    import cel_grid49 as G49
    if krug == 1:
        return [x.name for x in G.neighbours(G.by_name()[name])]
    return {2: G2, 3: G3, 4: G4, 5: G5, 6: G6, 7: G7, 8: G8, 9: G9, 10: G10, 11: G11, 12: G12, 13: G13, 14: G14, 15: G15, 16: G16, 17: G17, 18: G18, 19: G19, 20: G20, 21: G21, 22: G22, 23: G23, 24: G24, 25: G25, 26: G26, 27: G27, 28: G28, 29: G29, 30: G30, 31: G31, 32: G32, 33: G33, 34: G34, 35: G35, 36: G36, 37: G37, 38: G38, 39: G39, 40: G40, 41: G41, 42: G42, 43: G43, 44: G44, 45: G45, 46: G46, 47: G47, 48: G48, 49: G49}[krug].neighbours_names(name)


def k_t_all(df):
    """{имя: K_t} по строкам реестра df (столбцы name, krug, mera_t): соседи — по сетке круга строки."""
    mera = dict(zip(df["name"], df["mera_t"]))
    krug = df["krug"].fillna(1).astype(int) if "krug" in df else None
    return k_t(mera, {n: neighbours_of(n, int(k)) for n, k in zip(df["name"], krug)})


def add_columns(path, cols):
    """Добавить в конец реестра столбцы cols = {столбец: {имя точки: значение}}: заголовок и каждая строка получают `,значение`; текст прежних столбцов не меняется.
    Повтор (столбец уже есть) или нет значения для имени — отказ."""
    raw = Path(path).read_bytes()
    lines = raw.split(b"\n")
    head = lines[0].decode("utf-8").split(",")
    if not raw.endswith(b"\n") or set(cols) & set(head):
        raise SystemExit("реестр: столбцы уже есть либо нет перевода строки в конце файла")
    out = [lines[0] + b"," + ",".join(cols).encode()]
    for ln in lines[1:-1]:
        name = next(csv.reader(io.StringIO(ln.decode("utf-8"))))[1]
        out.append(ln + b"," + ",".join(f"{v[name]:.10g}" for v in cols.values()).encode())
    Path(path).write_bytes(b"\n".join(out) + b"\n")
