"""Т-009, Л68: дополнительные разделы CEL_KRUG35.md — как круга 33 (`cel_doc33c`: выходы и входы, разные бумаги, доля по всем дням вместе и по бумагам, оборот отбора, состав мест, бумаго-дни, которых нет у одной из
точек) плюс разделы круга 35: корреляция дневного ряда точки с S4x и с S4r и доля общих дней, доля пересмотров с составом мест, отличным от S4x, просадка портфеля и её даты, сумма весов в сессиях, перед которыми
индекс ниже средней за 100 сессий (`cel/bear_krug35.json`), доходность по годам. Всё — по сохранённым рядам разработки; прибыльный день — доходность дня после комиссии больше нуля."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_doc14 as DOC14  # noqa: E402
import cel_doc33c as C33  # noqa: E402
import cel_doc35b as B35  # noqa: E402
import cel_run as R  # noqa: E402

S4W, S4X, S4R = B35.S4W, B35.S4X, B35.S4R
NT = 17


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}"


def link_rows(ids, names, path_of, stats):
    """Строки: id, корреляция дневного ряда с S4x, доля общих дней в позиции с S4x, %, то же с S4r, доля пересмотров с составом мест, отличным от S4x, %."""
    out = []
    for n in names:
        sx, cx = DOC14.overlap(path_of(n), path_of(S4X))
        sr, cr = DOC14.overlap(path_of(n), path_of(S4R))
        c = stats.get(n, {}).get("compose_x")
        out.append([ids[n], f"{cx:.3f}", pct(sx), f"{cr:.3f}", pct(sr), pct(None if c is None else 1 - c)])
    return out


def net_by_date(path):
    """Дневная доходность портфеля (среднее по 17 бумагам, после комиссии) по сохранённому ряду: Series по датам (сумма по бумагам / 17)."""
    q = pd.read_parquet(path)
    return ((q["g_close"] - q["cost"]).groupby(q["date"]).sum() / NT).sort_index()


def drawdown_dates(net):
    """(просадка, %; день максимума; день дна) накопленной суммы дневных доходностей: наибольшее падение от прежнего максимума (знак минус; нет падения — 0); максимум — день, где сумма была наибольшей до дна."""
    cum = net.cumsum()
    run = cum.cummax()
    dd = run - cum
    j = int(np.argmax(dd.values))
    if dd.iloc[j] <= 0:
        return 0.0, None, None
    i = int(np.argmax(cum.values[:j + 1]))
    return -round(float(dd.iloc[j]) * 100, 2), cum.index[i].date().isoformat(), cum.index[j].date().isoformat()


def dd_rows(ids, names, path_of):
    """Строки: id, просадка портфеля по сохранённому ряду, %, день максимума («от»), день дна («до»), число календарных дней между ними."""
    out = []
    for n in names:
        dd, a, b = drawdown_dates(net_by_date(path_of(n)))
        out.append([ids[n], f"{dd:.1f}", a or "—", b or "—", "—" if a is None else str((pd.Timestamp(b) - pd.Timestamp(a)).days)])
    return out


def load_bear(path):
    """Даты сессий периода оценки, перед которыми индекс ниже средней за 100 сессий (`cel/bear_krug35.json`); нет файла — пустой список."""
    return pd.DatetimeIndex(json.loads(Path(path).read_text(encoding="utf-8"))["days"]) if Path(path).exists() else pd.DatetimeIndex([])


def weight_sums(path):
    """Сумма весов по сессиям (сумма |позиции| по бумагам / 17) по сохранённому ряду: Series по датам."""
    q = pd.read_parquet(path)
    return (q["pos"].abs().groupby(q["date"]).sum() / NT).sort_index()


def bear_row(w, bear, all_days):
    """(Σвес в бер. сессиях, доля бер. сессий с позицией, Σвес в прочих сессиях) — w: Series сумм весов по датам (нет даты — 0), bear — даты бер. сессий, all_days — все сессии окна; нет сессий — None."""
    w = w.reindex(all_days, fill_value=0.0)
    inb = all_days.isin(bear)
    f = lambda m: float(w[m].mean()) if m.any() else None  # noqa: E731
    return f(inb), (float((w[inb] > 0).mean()) if inb.any() else None), f(~inb)


def bear_rows(ids, names, path_of, bear_path):
    """Строки: id, число бер. сессий (общее), Σвес в них, %, доля бер. сессий с позицией, %, Σвес в прочих сессиях, %."""
    bear = load_bear(bear_path)
    all_days = pd.DatetimeIndex(sorted(set().union(*[set(weight_sums(path_of(n)).index) for n in names])))
    out = []
    for n in names:
        b, held, o = bear_row(weight_sums(path_of(n)), bear, all_days)
        out.append([ids[n], str(int(all_days.isin(bear).sum())), pct(b), pct(held), pct(o)])
    return out


def year_return_rows(ids, names, path_of):
    """Строки: id, доходность портфеля по годам 2015–2021 (сумма дневных доходностей года, %), среднее в год за период (сумма / 7), %."""
    out = []
    for n in names:
        net = net_by_date(path_of(n))
        yr = [100 * float(net[net.index.year == y].sum()) for y in DOC.YEARS]
        out.append([ids[n]] + [str(int(round(v))) for v in yr] + [f"{sum(yr) / len(yr):.1f}"])
    return out


def sections(ids, nodes, path_of, stats, bear_path):
    """Разделы круга 33 (`cel_doc33c.sections`, S4r — первая из точек) и разделы круга 35."""
    blk, shown = B35.block, [S4R, *nodes]
    out = C33.sections(ids, shown, path_of, stats)
    out += ["", "Связь с S4x и S4r: корреляция дневных рядов доходности, доля общих дней в позиции (среди дней в позиции хотя бы у одной), %; доля пересмотров, где состав мест отличается от S4x, %:", "",
            blk(["id", "корр.x", "общ.x", "корр.r", "общ.r", "сост≠x"], link_rows(ids, [*nodes, S4W, S4X], path_of, stats)), "",
            "Просадка портфеля по сохранённому ряду, % (знак минус), день максимума накопленной суммы («от»), день дна («до») и дней между ними:", "",
            blk(["id", "просад.", "от", "до", "дней"], dd_rows(ids, [S4W, S4X, S4R, *nodes], path_of)), "",
            "Сессии, перед которыми индекс ниже средней за 100 сессий (бер.): их число; средняя сумма весов в них, %; доля таких сессий с позицией, %; средняя сумма весов в остальных сессиях, %:", "",
            blk(["id", "бер.", "Σвес", "с поз.", "проч."], bear_rows(ids, [S4W, S4X, S4R, *nodes], path_of, bear_path)), "",
            "Доходность портфеля по годам (сумма дневных доходностей года, %) и среднее в год за 2015–2021, %:", "",
            blk(["id"] + [str(y)[2:] for y in DOC.YEARS] + ["ср."], year_return_rows(ids, [S4W, S4X, S4R, *nodes], path_of))]
    return out


if __name__ == "__main__":
    net = pd.Series([0.01, -0.02, -0.03, 0.04, -0.01], index=pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"]))
    assert drawdown_dates(net) == (-5.0, "2020-01-01", "2020-01-03") and drawdown_dates(net.abs()) == (0.0, None, None)
    w = pd.Series([0.5, 1.0], index=pd.to_datetime(["2020-01-02", "2020-01-04"]))
    days = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"])
    assert bear_row(w, pd.to_datetime(["2020-01-01", "2020-01-02"]), days) == (0.25, 0.5, 0.5) and bear_row(w, pd.DatetimeIndex([]), days)[0] is None
    print("OK")
