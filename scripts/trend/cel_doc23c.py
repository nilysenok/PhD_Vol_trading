"""Т-009, Л54: дополнительные разделы CEL_KRUG23.md. По всем узлам: число разных бумаг, побывавших в позиции за 2015–2021, число бумаг с менее чем 50 днями в позиции и их доля прибыльных дней против основы; доля
прибыльных дней по всем дням вместе и как среднее по бумагам (точка и основа); доля пар бумага × день основы, снятых правилом, доля прибыльных дней основы среди снятых и среди оставшихся, сумма доходности снятых;
SA: среднее число допущенных бумаг на дату пересмотра; SB: оборот отбора (доля мест, сменивших бумагу за пересмотр; точка и основа) — `cel/vol_krug23.json`. Всё — по сохранённым рядам разработки; прибыльный
день — доходность дня после комиссии больше нуля."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc16c as C16  # noqa: E402
import cel_doc19c as C19  # noqa: E402
import cel_doc23b as B23  # noqa: E402
import cel_grid23 as G23  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402

pct = C16.pct


def share_rows(ids, names, path_of):
    """(строки «разные бумаги»: id, разных бумаг точки и основы, бумаг <50 дней точки и основы, их доля прибыльных дней точки и основы, %; строки «доля»: id, по всем дням вместе и среднее по бумагам — точка и основа, %)."""
    few, share = [], []
    for n in names:
        d, b = C16.decompose(path_of(n)), C16.decompose(path_of(B23.ref_of(n)))
        (kd, wd), (kb, wb) = C19.few_share(d), C19.few_share(b)
        few.append([ids[n], C19.distinct(d), C19.distinct(b), kd, kb, wd, wb])
        share.append([ids[n], pct(sum(d["win"]), d["n"]), f"{d['mean']:.1f}", pct(sum(b["win"]), b["n"]), f"{b['mean']:.1f}"])
    return few, share


def removed_days(p_pt, p_base):
    """Пары бумага × день основы с позицией: (всего, снято — у точки позиции нет, прибыльных среди снятых по доходности основы после комиссии, прибыльных среди оставшихся, оставшихся, сумма (G − C) снятых / 17,
    доли капитала); сверка календарей — обязательна."""
    (a, _), (b, _) = R.load_series(p_pt), R.load_series(p_base)
    assert np.array_equal(a.dates, b.dates) and np.array_equal(a.M, b.M), "календари рядов точки и основы различаются"
    rows = M.rows_of(b, *R.WIN["full"])[:, None] & b.M
    on = rows & (b.P > 0)
    cut = on & ~(a.P > 0)
    net = b.G - b.C
    win = net > 0
    return int(on.sum()), int(cut.sum()), int((cut & win).sum()), int(((on & ~cut) & win).sum()), int((on & ~cut).sum()), float(net[cut].sum()) / M.NT


def removed_rows(ids, names, path_of):
    """Строки: id, дней основы (бумага × день), снято правилом %, прибыльных среди снятых %, прибыльных среди оставшихся %, сумма доходности снятых (п. п. капитала за период)."""
    out = []
    for n in names:
        tot, cut, wcut, wkeep, keep, s = removed_days(path_of(n), path_of(B23.ref_of(n)))
        out.append([ids[n], tot, pct(cut, tot), pct(wcut, cut), pct(wkeep, keep), f"{100 * s:+.1f}"])
    return out


def adm_rows(ids, names, stats):
    """Строки SA: id, среднее число допущенных бумаг (из 17) на дату пересмотра 2015–2021, число заходов в отбор точки и основы; нет статистики — тире."""
    return [[ids[n], f"{stats[n]['adm_n']:.1f}", stats[n]["sel_runs"], stats[B23.ref_of(n)]["sel_runs"]] if "adm_n" in stats.get(n, {}) else [ids[n], "—", "—", "—"] for n in names]


def turn_rows(ids, names, stats):
    """Строки SB: id, оборот отбора за пересмотр 2015–2021 (доля мест, сменивших бумагу), % — точка и основа; число заходов в отбор точки и основы."""
    return [[ids[n], f"{100 * stats[n]['turn']:.1f}", f"{100 * stats[B23.ref_of(n)]['turn']:.1f}", stats[n]["sel_runs"], stats[B23.ref_of(n)]["sel_runs"]] if "turn" in stats.get(n, {}) else [ids[n], "—", "—", "—", "—"]
            for n in names]


def sections(ids, nodes, path_of, stats):
    """Разделы: разные бумаги и малые заходы, доля по всем дням вместе и по бумагам, снятые дни, допуск (SA), оборот отбора (SB)."""
    few, share = share_rows(ids, nodes, path_of)
    blk = B23.block
    return ["Число разных бумаг, побывавших в позиции за 2015–2021 (точка, основа), бумаг с менее чем 50 днями в позиции (точка, основа) и доля прибыльных среди их дней, % (точка, основа):", "",
            blk(["id", "разных", "осн", "<50", "осн", "приб.<50", "осн"], few), "",
            "Доля прибыльных дней по всем дням вместе и среднее по бумагам (определение карточки), % — точка, основа:", "",
            blk(["id", "общая", "ср.бум", "общ.осн", "ср.осн"], share), "",
            "Пары бумага × день основы с позицией за 2015–2021: доля снятых правилом, доля прибыльных дней основы среди снятых и среди оставшихся, %; сумма доходности снятых, п. п. капитала:", "",
            blk(["id", "дней", "снято", "приб.сн", "приб.ост", "сумма"], removed_rows(ids, nodes, path_of)), "",
            "SA: среднее число допущенных бумаг (из 17) на дату пересмотра 2015–2021; заходов бумаг в отбор у точки и у основы:", "",
            blk(["id", "допущ.", "заходов", "осн"], adm_rows(ids, G23.family_nodes("SA"), stats)), "",
            "SB: оборот отбора за пересмотр 2015–2021 (доля мест, сменивших бумагу), % — точка, основа; заходов бумаг в отбор у точки и у основы:", "",
            blk(["id", "оборот", "осн", "заходов", "осн"], turn_rows(ids, G23.family_nodes("SB"), stats))]


if __name__ == "__main__":
    assert adm_rows({"a": "SA01"}, ["a"], {}) == [["SA01", "—", "—", "—"]] and turn_rows({"a": "SB01"}, ["a"], {}) == [["SB01", "—", "—", "—", "—"]]
    print("OK")
