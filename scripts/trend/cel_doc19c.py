"""Т-009, Л48: дополнительные разделы CEL_KRUG19.md. NB (устойчивость отбора, Г30): число разных бумаг, побывавших в позиции за 2015–2021, число бумаг с менее чем 50 днями в позиции и их доля прибыльных дней
против основы; доля прибыльных дней по всем дням вместе и как среднее по бумагам (точка и основа). NA, ND: число дней «полного выхода» (последний день позиции бумаги, `cel_doc15c.day_kinds`) против основы и
доля прибыльных среди них. Всё — по сохранённым рядам разработки; прибыльный день — доходность дня после комиссии больше нуля."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc16c as C16  # noqa: E402
import cel_doc19b as B19  # noqa: E402
import cel_grid19 as G19  # noqa: E402

pct = C16.pct


def distinct(d):
    """Число разных бумаг, побывавших в позиции (хотя бы один день), по `decompose['tick']`."""
    return sum(1 for n, _ in d["tick"] if n > 0)


def few_share(d):
    """(бумаг с менее чем 50 днями в позиции, доля прибыльных дней среди их дней, %) по `decompose['tick']`."""
    k, _, w, n = C16.few_days(d)
    return k, pct(w, n)


def nb_rows(ids, names, path_of):
    """(строки «разные бумаги»: id, разных бумаг точки и основы, бумаг <50 дней точки и основы, их доля прибыльных дней точки и основы, %; строки «доля»: id, по всем дням вместе и среднее по бумагам — точка и основа, %)."""
    few, share = [], []
    for n in names:
        d, b = C16.decompose(path_of(n)), C16.decompose(path_of(B19.ref_of(n)))
        (kd, wd), (kb, wb) = few_share(d), few_share(b)
        few.append([ids[n], distinct(d), distinct(b), kd, kb, wd, wb])
        share.append([ids[n], pct(sum(d["win"]), d["n"]), f"{d['mean']:.1f}", pct(sum(b["win"]), b["n"]), f"{b['mean']:.1f}"])
    return few, share


def exit_rows(ids, names, path_of):
    """Строки: id, дней полного выхода точки, у основы, доля прибыльных среди дней выхода точки и основы, %."""
    out = []
    for n in names:
        d, b = C16.decompose(path_of(n)), C16.decompose(path_of(B19.ref_of(n)))
        out.append([ids[n], d["cnt"][1], b["cnt"][1], pct(d["win"][1], d["cnt"][1]), pct(b["win"][1], b["cnt"][1])])
    return out


def sections(ids, path_of):
    """Разделы NB (разные бумаги, малые заходы, доля по всем дням и по бумагам), NA и ND (дни полного выхода)."""
    few, share = nb_rows(ids, G19.family_nodes("NB"), path_of)
    ex = [n for f in ("NA", "ND") for n in G19.family_nodes(f)]
    return ["NB: число разных бумаг, побывавших в позиции за 2015–2021 (точка, основа), бумаг с менее чем 50 днями в позиции (точка, основа) и доля прибыльных среди их дней, % (точка, основа):", "",
            B19.block(["id", "разных", "осн", "<50", "осн", "приб.<50", "осн"], few), "",
            "NB: доля прибыльных дней по всем дням вместе и среднее по бумагам (определение карточки), % — точка, основа:", "",
            B19.block(["id", "общая", "ср.бум", "общ.осн", "ср.осн"], share), "",
            "Дни полного выхода (последний день позиции бумаги) за 2015–2021, NA и ND: точка, её основа; доля прибыльных среди этих дней, %: точка, основа:", "",
            B19.block(["id", "дней", "осн", "приб.%", "осн.%"], exit_rows(ids, ex, path_of))]


if __name__ == "__main__":
    d = {"tick": [[0, 0], [10, 4], [49, 20], [50, 30]], "win": [1, 2, 3], "n": 10}
    assert distinct(d) == 3 and few_share(d) == (3, "40.7")
    print("OK")
