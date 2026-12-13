"""Т-009, Л69: дополнительные разделы CEL_KRUG36.md — как круга 33 (`cel_doc33c`: выходы и входы, разные бумаги, доля по всем дням вместе и по бумагам, оборот отбора, состав мест и пустые места, бумаго-дни, которых
нет у S4w и у S4x) и круга 34 (`cel_doc34c`: корреляция дневного ряда с S4x, доля общих дней, доля пересмотров с составом мест, отличным от S4x) плюс разделы круга 36: Шарп и доля прибыльных дней по годам
2015–2021 рядом с S4x; у `ce` — заходы на место, средняя задержка входа в сессиях и доля отменённых входов (`cel/vol_krug36.json`); у `lvQ` — доля пересмотров с пустыми местами. Всё — по сохранённым рядам
разработки; прибыльный день — доходность дня после комиссии больше нуля."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_doc as DOC  # noqa: E402
import cel_doc27c as C27  # noqa: E402
import cel_doc33c as C33  # noqa: E402
import cel_doc34c as C34  # noqa: E402
import cel_doc36b as B36  # noqa: E402
import cel_grid36 as G36  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402

S4W, S4X = B36.S4W, B36.S4X
pct, link_rows = C34.pct, C34.link_rows


def year_share(net, years=DOC.YEARS):
    """Доля прибыльных среди бумаго-дней с позицией по годам (net — доходность дня после комиссии, индекс (дата, бумага)), %: список строк; нет дней в позиции за год — тире."""
    yr = net.index.get_level_values(0).year
    return [("—" if not (yr == y).any() else f"{100 * float((net[yr == y] > 0).mean()):.1f}") for y in years]


def year_rows(ids, names, path_of):
    """(строки Шарпа по годам и за окно, строки доли прибыльных по годам и за окно): id, 15…21, 15-21."""
    kr, sh, wr = D.read_rate("razrabotka"), [], []
    wins = [(f"{y}-01-01", f"{y}-12-31") for y in DOC.YEARS] + [R.WIN["full"]]
    for n in names:
        wc, _ = R.load_series(path_of(n))
        sh.append([ids[n]] + [f"{M.sharpe(wc, M.rows_of(wc, *w), kr):.2f}" for w in wins])
        net = C27.ticker_days(path_of(n))
        wr.append([ids[n]] + year_share(net) + [f"{100 * float((net > 0).mean()):.1f}"])
    return sh, wr


def ce_rows(ids, names, stats):
    """Строки F6C: id, заходов бумаги на место при длинном состоянии основы, средняя задержка входа в сессиях, доля отменённых входов, %."""
    return [[ids[n], str(stats[n]["ce_runs"]), f"{stats[n]['ce_delay']:.2f}", pct(stats[n]["ce_cancel"])] for n in names if "ce_runs" in stats.get(n, {})]


def empty_rows(ids, names, stats):
    """Строки F6B: id, доля пересмотров с пустыми местами у точки, %, у S4x, % (`_S4x` — пустые места основы в статистике, если нет — тире)."""
    ref = stats.get(S4X, {}).get("empty")
    return [[ids[n], pct(stats[n].get("empty")), pct(ref)] for n in names if "empty" in stats.get(n, {})]


def sections(ids, nodes, path_of, stats):
    """Разделы круга 33 (`cel_doc33c.sections`) и разделы круга 36."""
    blk, ce = B36.block, G36.family_nodes("F6C")
    sh, wr = year_rows(ids, [S4X, *nodes], path_of)
    head = ["id"] + [str(y)[2:] for y in DOC.YEARS] + ["15-21"]
    out = C33.sections(ids, nodes, path_of, stats)
    out += ["", "Связь с S4x: корреляция дневных рядов доходности, доля общих дней в позиции (среди дней в позиции хотя бы у одной), %, доля пересмотров, где состав мест отличается от S4x, %:", "",
            blk(["id", "корр.", "общ.дн", "сост≠S4x"], link_rows(ids, nodes, path_of, stats)), "",
            "Шарп по годам 2015–2021 и за окно, первая строка — S4x:", "", blk(head, sh), "",
            "Доля прибыльных дней по годам 2015–2021 (среди бумаго-дней с позицией) и за окно, %, первая строка — S4x:", "", blk(head, wr), "",
            "F6C: заходов бумаги на место при длинном состоянии основы за период оценки, средняя задержка входа в сессиях (вошедшие), доля заходов, в которых позиция не открылась, %:", "",
            blk(["id", "заходов", "задержка", "отмен."], ce_rows(ids, ce, stats)), "",
            "F6B: доля пересмотров с пустыми местами (занято меньше трёх), % — точка и S4x (основа S4x без допуска):", "",
            blk(["id", "пустых", "S4x"], empty_rows(ids, G36.family_nodes("F6B"), {**stats, S4X: stats.get(S4X, {})}))]
    return out


if __name__ == "__main__":
    import pandas as pd
    net = pd.Series([1.0, -1.0, 2.0, 1.0], index=pd.MultiIndex.from_arrays([pd.to_datetime(["2015-01-05", "2015-01-06", "2016-01-05", "2016-01-06"]), ["A", "A", "A", "B"]]))
    assert year_share(net, [2015, 2016, 2017]) == ["50.0", "100.0", "—"]
    assert ce_rows({"a": "F6C01"}, ["a"], {"a": {"ce_runs": 10, "ce_delay": 0.5, "ce_cancel": 0.1}}) == [["F6C01", "10", "0.50", "10.0"]]
    print("OK")
