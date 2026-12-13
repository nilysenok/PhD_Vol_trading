"""Т-009, Л66: дополнительные разделы CEL_KRUG34.md — как круга 33 (`cel_doc33c`: выходы и входы, разные бумаги, доля по всем дням вместе и по бумагам, оборот отбора, состав мест, бумаго-дни, которых нет у одной
из точек) плюс разделы круга 34: корреляция дневного ряда точки с S4x и доля общих дней, доля пересмотров, где состав мест отличается от S4x; для D4B (`wkR`) — сколько раз в год бумага теряла место; для D4C
(`ncC`) — доля пересмотров с пропуском бумаги по корреляции и с пустыми местами. Всё — по сохранённым рядам разработки и `cel/vol_krug34.json`."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc14 as DOC14  # noqa: E402
import cel_doc33c as C33  # noqa: E402
import cel_doc34b as B34  # noqa: E402
import cel_grid34 as G34  # noqa: E402

S4W, S4X = B34.S4W, B34.S4X


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}"


def link_rows(ids, names, path_of, stats):
    """Строки: id, корреляция дневного ряда с S4x, доля общих дней в позиции с S4x, %, доля пересмотров с составом мест, отличным от S4x, %."""
    out = []
    for n in names:
        share, corr = DOC14.overlap(path_of(n), path_of(S4X))
        cx = stats.get(n, {}).get("compose_x")
        out.append([ids[n], f"{corr:.3f}", pct(share), pct(None if cx is None else 1 - cx)])
    return out


def wk_rows(ids, names, stats):
    """Строки D4B: id, потерь места в год (бумага × неделя), недельных проверок за период оценки, доля проверок хотя бы с одной потерей, %."""
    return [[ids[n], f"{stats[n]['wk_per_year']:.1f}", str(stats[n]["wk_checks"]), pct(stats[n]["wk_share"])] for n in names if "wk_events" in stats.get(n, {})]


def nc_rows(ids, names, stats):
    """Строки D4C: id, доля пересмотров с пропуском бумаги по корреляции, %, пропусков на пересмотр, доля пересмотров с пустыми местами, %."""
    return [[ids[n], pct(stats[n]["nc_skip"]), f"{stats[n]['nc_skips']:.2f}", pct(stats[n].get("empty"))] for n in names if "nc_skip" in stats.get(n, {})]


def sections(ids, nodes, path_of, stats):
    """Разделы круга 33 (`cel_doc33c.sections`) и разделы круга 34."""
    blk, wk, nc = B34.block, [n for n in G34.family_nodes("D4B")], [n for n in G34.family_nodes("D4C")]
    out = C33.sections(ids, nodes, path_of, stats)
    out += ["", "Связь с S4x: корреляция дневных рядов доходности, доля общих дней в позиции (среди дней в позиции хотя бы у одной), %, доля пересмотров, где состав мест отличается от S4x, %:", "",
            blk(["id", "корр.", "общ.дн", "сост≠S4x"], link_rows(ids, nodes, path_of, stats)), "",
            "D4B: недельная проверка на выбывание — потерь места в год (бумага × неделя), недельных проверок в периоде оценки, доля проверок хотя бы с одной потерей, %:", "",
            blk(["id", "потерь/год", "проверок", "доля нед."], wk_rows(ids, wk, stats)), "",
            "D4C: запрет связанных бумаг — доля пересмотров с пропуском бумаги по корреляции, %, пропусков на пересмотр, доля пересмотров с пустыми местами, %:", "",
            blk(["id", "пропуск", "проп./пер.", "пустых"], nc_rows(ids, nc, stats))]
    return out


if __name__ == "__main__":
    ids = {"a": "D4B01", "b": "D4C01"}
    st = {"a": {"wk_per_year": 14.25, "wk_checks": 324, "wk_share": 0.27, "wk_events": 99}, "b": {"nc_skip": 0.05, "nc_skips": 0.05, "empty": 0.1}}
    assert wk_rows(ids, ["a", "b"], st) == [["D4B01", "14.2", "324", "27.0"]] and nc_rows(ids, ["a", "b"], st) == [["D4C01", "5.0", "0.05", "10.0"]]
    print("OK")
