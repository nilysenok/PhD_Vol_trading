"""Т-009, Л58: дополнительные разделы CEL_KRUG26.md. По всем узлам: число разных бумаг, побывавших в позиции за 2015–2021, число бумаг с менее чем 50 днями в позиции и их доля прибыльных дней против S4u;
доля прибыльных дней по всем дням вместе и как среднее по бумагам (точка и S4u); оборот отбора (доля мест, сменивших бумагу за пересмотр; точка и S4u) — `cel/vol_krug26.json`; у VB и VC — доля месяцев, в
которых тройка ранга совпадает с тройкой S4c. Всё — по сохранённым рядам разработки; прибыльный день — доходность дня после комиссии больше нуля. Основа точки — `cel_doc26b.ref_of` (S4u)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc16c as C16  # noqa: E402
import cel_doc19c as C19  # noqa: E402
import cel_doc26b as B26  # noqa: E402

pct = C16.pct


def share_rows(ids, names, path_of):
    """(строки «разные бумаги»: id, разных бумаг точки и основы, бумаг <50 дней точки и основы, их доля прибыльных дней точки и основы, %; строки «доля»: id, по всем дням вместе и среднее по бумагам — точка и основа, %)."""
    few, share = [], []
    for n in names:
        d, b = C16.decompose(path_of(n)), C16.decompose(path_of(B26.ref_of(n)))
        (kd, wd), (kb, wb) = C19.few_share(d), C19.few_share(b)
        few.append([ids[n], C19.distinct(d), C19.distinct(b), kd, kb, wd, wb])
        share.append([ids[n], pct(sum(d["win"]), d["n"]), f"{d['mean']:.1f}", pct(sum(b["win"]), b["n"]), f"{b['mean']:.1f}"])
    return few, share


def turn_rows(ids, names, stats):
    """Строки: id, оборот отбора за пересмотр 2015–2021 (доля мест, сменивших бумагу), % — точка, основа; заходы бумаг в отбор у точки и у основы; нет статистики — тире."""
    out = []
    for n in names:
        s, b = stats.get(n, {}), stats.get(B26.ref_of(n), {})
        out.append([ids[n], f"{100 * s['turn']:.1f}", f"{100 * b['turn']:.1f}" if "turn" in b else "—", s["sel_runs"], b.get("sel_runs", "—")] if "turn" in s else [ids[n], "—", "—", "—", "—"])
    return out


def triple_rows(ids, names, stats):
    """Строки: id, доля месяцев с тройкой, совпадающей с тройкой S4c, % (у точек VB, VC; у прочих — тире)."""
    return [[ids[n], f"{100 * stats[n]['tm_c']:.1f}" if "tm_c" in stats.get(n, {}) else "—"] for n in names]


def sections(ids, nodes, path_of, stats):
    """Разделы: разные бумаги и малые заходы, доля по всем дням вместе и по бумагам, оборот отбора, совпадение тройки с S4c."""
    few, share = share_rows(ids, nodes, path_of)
    blk = B26.block
    return ["Число разных бумаг, побывавших в позиции за 2015–2021 (точка, S4u), бумаг с менее чем 50 днями в позиции (точка, S4u) и доля прибыльных среди их дней, % (точка, S4u):", "",
            blk(["id", "разных", "осн", "<50", "осн", "приб.<50", "осн"], few), "",
            "Доля прибыльных дней по всем дням вместе и среднее по бумагам (определение карточки), % — точка, S4u:", "",
            blk(["id", "общая", "ср.бум", "общ.осн", "ср.осн"], share), "",
            "Оборот отбора за пересмотр 2015–2021 (доля мест, сменивших бумагу), % — точка, S4u; заходов бумаг в отбор у точки и у S4u:", "",
            blk(["id", "оборот", "осн", "заходов", "осн"], turn_rows(ids, nodes, stats)), "",
            "Доля месяцев пересмотра 2015–2021, в которых тройка бумаг ранга совпадает с тройкой S4c (до `a63`), % — у VB и VC:", "",
            blk(["id", "тройка=S4c"], triple_rows(ids, nodes, stats))]


if __name__ == "__main__":
    assert turn_rows({"a": "VA01"}, ["a"], {}) == [["VA01", "—", "—", "—", "—"]] and triple_rows({"a": "VB01"}, ["a"], {"a": {"tm_c": 0.25}}) == [["VB01", "25.0"]]
    print("OK")
