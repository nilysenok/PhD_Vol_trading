"""Т-009, Л52: дополнительные разделы CEL_KRUG21.md. По всем узлам: число разных бумаг, побывавших в позиции за 2015–2021, число бумаг с менее чем 50 днями в позиции и их доля прибыльных дней против основы; доля
прибыльных дней по всем дням вместе и как среднее по бумагам (точка и основа). QA: доля пар бумага × день основы, снятых условием, и доля прибыльных дней основы среди снятых; QB, QC: доля сессий с включённым
ограничением (`cel/vol_krug21.json`). Всё — по сохранённым рядам разработки; прибыльный день — доходность дня после комиссии больше нуля."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc16c as C16  # noqa: E402
import cel_doc19c as C19  # noqa: E402
import cel_doc21b as B21  # noqa: E402
import cel_grid21 as G21  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402

pct = C16.pct


def share_rows(ids, names, path_of):
    """(строки «разные бумаги»: id, разных бумаг точки и основы, бумаг <50 дней точки и основы, их доля прибыльных дней точки и основы, %; строки «доля»: id, по всем дням вместе и среднее по бумагам — точка и основа, %)."""
    few, share = [], []
    for n in names:
        d, b = C16.decompose(path_of(n)), C16.decompose(path_of(B21.ref_of(n)))
        (kd, wd), (kb, wb) = C19.few_share(d), C19.few_share(b)
        few.append([ids[n], C19.distinct(d), C19.distinct(b), kd, kb, wd, wb])
        share.append([ids[n], pct(sum(d["win"]), d["n"]), f"{d['mean']:.1f}", pct(sum(b["win"]), b["n"]), f"{b['mean']:.1f}"])
    return few, share


def removed_days(p_pt, p_base):
    """Пары бумага × день основы с позицией: (всего, снято — у точки позиции нет, прибыльных среди снятых по доходности основы после комиссии, прибыльных среди оставшихся, оставшихся); сверка календарей — обязательна."""
    (a, _), (b, _) = R.load_series(p_pt), R.load_series(p_base)
    assert np.array_equal(a.dates, b.dates) and np.array_equal(a.M, b.M), "календари рядов точки и основы различаются"
    rows = M.rows_of(b, *R.WIN["full"])[:, None] & b.M
    on = rows & (b.P > 0)
    cut = on & ~(a.P > 0)
    win = (b.G - b.C) > 0
    return int(on.sum()), int(cut.sum()), int((cut & win).sum()), int(((on & ~cut) & win).sum()), int((on & ~cut).sum())


def qa_rows(ids, names, path_of):
    """Строки QA: id, дней основы (бумага × день), снято условием %, прибыльных среди снятых %, прибыльных среди оставшихся %."""
    out = []
    for n in names:
        tot, cut, wcut, wkeep, keep = removed_days(path_of(n), path_of(B21.ref_of(n)))
        out.append([ids[n], tot, pct(cut, tot), pct(wcut, cut), pct(wkeep, keep)])
    return out


def lim_rows(ids, names, stats):
    """Строки QB, QC: id, доля сессий с включённым ограничением 2015–2021, %; нет статистики — тире."""
    return [[ids[n], f"{100 * stats[n]['lim']:.1f}" if "lim" in stats.get(n, {}) else "—"] for n in names]


def sections(ids, nodes, path_of, stats):
    """Разделы: разные бумаги и малые заходы, доля по всем дням вместе и по бумагам, QA (снятые дни), QB и QC (доля сессий с ограничением)."""
    few, share = share_rows(ids, nodes, path_of)
    blk = B21.block
    return ["Число разных бумаг, побывавших в позиции за 2015–2021 (точка, основа), бумаг с менее чем 50 днями в позиции (точка, основа) и доля прибыльных среди их дней, % (точка, основа):", "",
            blk(["id", "разных", "осн", "<50", "осн", "приб.<50", "осн"], few), "",
            "Доля прибыльных дней по всем дням вместе и среднее по бумагам (определение карточки), % — точка, основа:", "",
            blk(["id", "общая", "ср.бум", "общ.осн", "ср.осн"], share), "",
            "QA: пары бумага × день основы с позицией за 2015–2021, доля снятых условием, доля прибыльных дней основы среди снятых и среди оставшихся, %:", "",
            blk(["id", "дней", "снято", "приб.сн", "приб.ост"], qa_rows(ids, G21.family_nodes("QA"), path_of)), "",
            "QB, QC: доля сессий календаря рынка 2015–2021, на которых ограничение включено (ширина < 0,5; ставка повышалась за W сессий), %:", "",
            blk(["id", "огранич."], lim_rows(ids, G21.family_nodes("QB") + G21.family_nodes("QC"), stats))]


if __name__ == "__main__":
    assert lim_rows({"a": "QB01"}, ["a"], {"a": {"lim": 0.25}}) == [["QB01", "25.0"]] and lim_rows({"a": "QB01"}, ["a"], {}) == [["QB01", "—"]]
    print("OK")
