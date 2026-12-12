"""Т-009, Л56: дополнительные разделы CEL_KRUG24.md. По всем узлам: число разных бумаг, побывавших в позиции за 2015–2021, число бумаг с менее чем 50 днями в позиции и их доля прибыльных дней против основы;
доля прибыльных дней по всем дням вместе и как среднее по бумагам (точка и основа); оборот отбора (доля мест, сменивших бумагу за пересмотр; точка и основа) — `cel/vol_krug24.json`; для TC — карта
«бумага → отрасль» (`cel_grid24.INDUSTRY`) и доля пересмотров, на которых ограничение по отрасли сменило состав мест. Всё — по сохранённым рядам разработки; прибыльный день — доходность дня после комиссии
больше нуля."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc16c as C16  # noqa: E402
import cel_doc19c as C19  # noqa: E402
import cel_doc24b as B24  # noqa: E402
import cel_grid24 as G24  # noqa: E402

pct = C16.pct


def share_rows(ids, names, path_of):
    """(строки «разные бумаги»: id, разных бумаг точки и основы, бумаг <50 дней точки и основы, их доля прибыльных дней точки и основы, %; строки «доля»: id, по всем дням вместе и среднее по бумагам — точка и основа, %)."""
    few, share = [], []
    for n in names:
        d, b = C16.decompose(path_of(n)), C16.decompose(path_of(B24.ref_of(n)))
        (kd, wd), (kb, wb) = C19.few_share(d), C19.few_share(b)
        few.append([ids[n], C19.distinct(d), C19.distinct(b), kd, kb, wd, wb])
        share.append([ids[n], pct(sum(d["win"]), d["n"]), f"{d['mean']:.1f}", pct(sum(b["win"]), b["n"]), f"{b['mean']:.1f}"])
    return few, share


def turn_rows(ids, names, stats):
    """Строки: id, оборот отбора за пересмотр 2015–2021 (доля мест, сменивших бумагу), % — точка, основа; заходы бумаг в отбор у точки и у основы; нет статистики — тире."""
    return [[ids[n], f"{100 * stats[n]['turn']:.1f}", f"{100 * stats[B24.ref_of(n)]['turn']:.1f}", stats[n]["sel_runs"], stats[B24.ref_of(n)]["sel_runs"]] if "turn" in stats.get(n, {}) else [ids[n], "—", "—", "—", "—"]
            for n in names]


def industry_lines(industry=G24.INDUSTRY):
    """Карта «отрасль: бумаги» строками не шире 60 знаков (отрасли — в порядке первого появления в карте)."""
    out = {}
    for t, a in industry.items():
        out.setdefault(a, []).append(t)
    return [f"{a}: {', '.join(ts)}" for a, ts in out.items()]


def chg_rows(ids, names, stats):
    """Строки TC: id, доля пересмотров 2015–2021, на которых ограничение по отрасли сменило состав мест (до `a63`), %; нет статистики — тире."""
    return [[ids[n], f"{100 * stats[n]['chg']:.1f}"] if "chg" in stats.get(n, {}) else [ids[n], "—"] for n in names]


def sections(ids, nodes, path_of, stats):
    """Разделы: разные бумаги и малые заходы, доля по всем дням вместе и по бумагам, оборот отбора, карта отраслей и доля смен состава (TC)."""
    few, share = share_rows(ids, nodes, path_of)
    blk = B24.block
    return ["Число разных бумаг, побывавших в позиции за 2015–2021 (точка, основа), бумаг с менее чем 50 днями в позиции (точка, основа) и доля прибыльных среди их дней, % (точка, основа):", "",
            blk(["id", "разных", "осн", "<50", "осн", "приб.<50", "осн"], few), "",
            "Доля прибыльных дней по всем дням вместе и среднее по бумагам (определение карточки), % — точка, основа:", "",
            blk(["id", "общая", "ср.бум", "общ.осн", "ср.осн"], share), "",
            "Оборот отбора за пересмотр 2015–2021 (доля мест, сменивших бумагу), % — точка, основа; заходов бумаг в отбор у точки и у основы:", "",
            blk(["id", "оборот", "осн", "заходов", "осн"], turn_rows(ids, nodes, stats)), "",
            "TC: карта «бумага → отрасль» (составлена по эмитенту до счёта, `cel_grid24.INDUSTRY`):", "", "```", *industry_lines(), "```", "",
            "TC: доля пересмотров 2015–2021, на которых ограничение «не больше одной бумаги на отрасль» сменило состав трёх мест (до условия `a63`), %:", "",
            blk(["id", "сменил состав"], chg_rows(ids, G24.family_nodes("TC"), stats))]


if __name__ == "__main__":
    assert turn_rows({"a": "TA01"}, ["a"], {}) == [["TA01", "—", "—", "—", "—"]] and chg_rows({"a": "TC01"}, ["a"], {}) == [["TC01", "—"]]
    assert len(industry_lines()) == len(set(G24.INDUSTRY.values())) == 9 and max(map(len, industry_lines())) <= 60
    print("OK")
