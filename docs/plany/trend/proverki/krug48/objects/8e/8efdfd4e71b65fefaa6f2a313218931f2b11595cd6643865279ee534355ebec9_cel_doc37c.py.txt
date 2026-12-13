"""Т-009, Л70: дополнительные разделы CEL_KRUG37.md — как круга 33 (`cel_doc33c`: выходы и входы, разные бумаги, доля по всем дням вместе и по бумагам, оборот отбора, состав мест и пустые места, бумаго-дни, которых нет
у S4w и у S4x), круга 34 (`cel_doc34c.link_rows`: корреляция дневного ряда с S4x, доля общих дней, доля пересмотров с составом мест, отличным от S4x) и круга 36 (`cel_doc36c`: Шарп и доля прибыльных дней по годам
2015–2021) плюс разделы круга 37: число и доля бумаго-дней S4x, убранных правилом, доля прибыльных среди убранных и среди оставшихся; у `eqK` — доля выключенных сессий по годам и число переключений; у `wpa252` /
`wpr252` — доля пересмотров с пустыми местами и с составом, отличным от S4x; у `xuK` — пропуски на 100 бумаго-дней. Всё — по сохранённым рядам разработки и `cel/vol_krug37.json`; прибыльный день — доходность дня
после комиссии больше нуля."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_doc27c as C27  # noqa: E402
import cel_doc33c as C33  # noqa: E402
import cel_doc34c as C34  # noqa: E402
import cel_doc36c as C36  # noqa: E402
import cel_doc37b as B37  # noqa: E402
import cel_grid37 as G37  # noqa: E402

S4W, S4X = B37.S4W, B37.S4X
pct, link_rows, year_rows = C34.pct, C34.link_rows, C36.year_rows


def removed_rows(ids, names, path_of):
    """Строки: id, число бумаго-дней S4x (пары бумага × день с позицией), которых нет у точки, их доля в бумаго-днях S4x, %, доля прибыльных среди убранных (по доходности S4x в эти дни), %, доля прибыльных среди
    оставшихся бумаго-дней S4x (есть и у точки), %; тире — таких дней нет."""
    ref, out = C27.ticker_days(path_of(S4X)), []
    win = lambda x: pct(float((x > 0).mean()) if len(x) else None)  # noqa: E731
    for n in names:
        gone = ~ref.index.isin(C27.ticker_days(path_of(n)).index)
        out.append([ids[n], str(int(gone.sum())), pct(float(gone.mean())), win(ref[gone]), win(ref[~gone])])
    return out


def eq_rows(ids, names, stats):
    """Строки G7A: id, доля сессий «выключено» по годам 2015–2021 (тире — года нет в статистике) и за период оценки, %, число переключений."""
    out = []
    for n in names:
        s = stats.get(n, {})
        if "eq_off" in s:
            out.append([ids[n]] + [pct(s["eq_off"].get(str(y))) for y in DOC.YEARS] + [str(s["eq_sw"])])
    return out


def wp_rows(ids, names, stats):
    """Строки G7B: id, доля пересмотров с пустыми местами у точки, %, у S4x, %, доля пересмотров, где состав мест отличается от S4x, %."""
    ref = stats.get(S4X, {}).get("empty")
    return [[ids[n], pct(stats[n].get("empty")), pct(ref), pct(None if "compose_x" not in stats[n] else 1 - stats[n]["compose_x"])] for n in names if "empty" in stats.get(n, {})]


def xu_rows(ids, names, stats):
    """Строки G7C: id, выбросов (пропусков) на 100 бумаго-дней периода оценки, число выбросов, пропусков при месте на 100 бумаго-дней с местом, число пропусков при месте."""
    return [[ids[n], f"{100 * s['xu_trig'] / s['xu_days']:.2f}", str(s["xu_trig"]), f"{100 * s['xu_hit'] / s['xu_pos']:.2f}", str(s["xu_hit"])] for n in names
            for s in [stats.get(n, {})] if "xu_trig" in s and s.get("xu_days") and s.get("xu_pos")]


def sections(ids, nodes, path_of, stats):
    """Разделы круга 33 (`cel_doc33c.sections`), связь с S4x, годы и разделы круга 37."""
    blk, fam = B37.block, G37.family_nodes
    sh, wr = year_rows(ids, [S4X, *nodes], path_of)
    head = ["id"] + [str(y)[2:] for y in DOC.YEARS] + ["15-21"]
    out = C33.sections(ids, nodes, path_of, stats)
    out += ["", "Связь с S4x: корреляция дневных рядов доходности, доля общих дней в позиции (среди дней в позиции хотя бы у одной), %, доля пересмотров, где состав мест отличается от S4x, %:", "",
            blk(["id", "корр.", "общ.дн", "сост≠S4x"], link_rows(ids, nodes, path_of, stats)), "",
            "Бумаго-дни S4x, убранные правилом: число, доля бумаго-дней S4x, %, доля прибыльных среди убранных, %, среди оставшихся (есть и у точки), %:", "",
            blk(["id", "убрано", "доля", "приб.убр", "приб.ост"], removed_rows(ids, nodes, path_of)), "",
            "Шарп по годам 2015–2021 и за окно, первая строка — S4x:", "", blk(head, sh), "",
            "Доля прибыльных дней по годам 2015–2021 (среди бумаго-дней с позицией) и за окно, %, первая строка — S4x:", "", blk(head, wr), "",
            "G7A: доля сессий «выключено» по годам 2015–2021, % (тире — нет сессий года), и число переключений «включено / выключено» за период оценки:", "",
            blk(["id"] + [str(y)[2:] for y in DOC.YEARS] + ["перекл."], eq_rows(ids, fam("G7A"), stats)), "",
            "G7B: доля пересмотров с пустыми местами (занято меньше трёх), % — точка и S4x; доля пересмотров, где состав мест отличается от S4x, %:", "",
            blk(["id", "пустых", "S4x", "сост≠S4x"], wp_rows(ids, fam("G7B"), {**stats, S4X: stats.get(S4X, {})})), "",
            "G7C: выбросов (пропусков сессии) на 100 бумаго-дней периода оценки, их число, пропусков при месте на 100 бумаго-дней с местом, их число:", "",
            blk(["id", "проп/100", "проп.", "при мест/100", "при м."], xu_rows(ids, fam("G7C"), stats))]
    return out


if __name__ == "__main__":
    ids = {"a": "G7A01", "b": "G7C01"}
    assert eq_rows(ids, ["a"], {"a": {"eq_off": {"2015": 0.5, "2016": 0.25}, "eq_sw": 7}}) == [["G7A01", "50.0", "25.0", "—", "—", "—", "—", "—", "7"]]
    assert xu_rows(ids, ["b"], {"b": {"xu_days": 200, "xu_trig": 5, "xu_pos": 50, "xu_hit": 2}}) == [["G7C01", "2.50", "5", "4.00", "2"]]
    assert xu_rows(ids, ["b"], {}) == []
    print("OK")
