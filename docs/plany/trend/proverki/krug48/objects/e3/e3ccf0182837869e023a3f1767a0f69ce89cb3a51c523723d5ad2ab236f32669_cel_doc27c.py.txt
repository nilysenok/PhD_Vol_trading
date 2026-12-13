"""Т-009, Л59: дополнительные разделы CEL_KRUG27.md. По всем узлам: число разных бумаг, побывавших в позиции за 2015–2021, число бумаг с менее чем 50 днями в позиции и их доля прибыльных дней против S4w; доля
прибыльных дней по всем дням вместе и как среднее по бумагам (точка и S4w); оборот отбора (точка и S4w) — `cel/vol_krug27.json`; доля бумаго-дней S4w, которых нет у точки, и доля прибыльных дней S4w среди них;
у WB — доля пересмотров с пустыми местами (точка и S4w). Всё — по сохранённым рядам разработки; прибыльный день — доходность дня после комиссии больше нуля. Основа точки — `cel_doc27b.ref_of` (S4w)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc16c as C16  # noqa: E402
import cel_doc19c as C19  # noqa: E402
import cel_doc27b as B27  # noqa: E402

pct = C16.pct


def share_rows(ids, names, path_of):
    """(строки «разные бумаги»: id, разных бумаг точки и S4w, бумаг <50 дней точки и S4w, их доля прибыльных дней точки и S4w, %; строки «доля»: id, по всем дням вместе и среднее по бумагам — точка и S4w, %)."""
    few, share = [], []
    ref = C16.decompose(path_of(B27.S4W))
    (kb, wb), nb = C19.few_share(ref), C19.distinct(ref)
    for n in names:
        d = C16.decompose(path_of(n))
        kd, wd = C19.few_share(d)
        few.append([ids[n], C19.distinct(d), nb, kd, kb, wd, wb])
        share.append([ids[n], pct(sum(d["win"]), d["n"]), f"{d['mean']:.1f}", pct(sum(ref["win"]), ref["n"]), f"{ref['mean']:.1f}"])
    return few, share


def ticker_days(path):
    """DataFrame (дата, бумага) → net (доходность дня после комиссии) для дней с позицией (|поз.| > 0) по сохранённому ряду."""
    q = pd.read_parquet(path)
    q = q[q["pos"].abs() > 0]
    return (q["g_close"] - q["cost"]).set_axis(pd.MultiIndex.from_frame(q[["date", "ticker"]]))


def lost_row(ref, other):
    """(доля бумаго-дней S4w, которых нет у точки (позиция нулевая или дня нет), доля прибыльных дней S4w среди них) — доли, 0…1; нет таких дней — (0, None)."""
    lost = ref[~ref.index.isin(other.index)]
    return len(lost) / len(ref), (float((lost > 0).mean()) if len(lost) else None)


def lost_rows(ids, names, path_of):
    """Строки: id, число бумаго-дней S4w, нет у точки (число и %), доля прибыльных среди них, % (тире — нет таких дней); и обратная: бумаго-дней точки, которых нет у S4w, %."""
    ref, out = ticker_days(path_of(B27.S4W)), []
    for n in names:
        pt = ticker_days(path_of(n))
        share, win = lost_row(ref, pt)
        extra = float((~pt.index.isin(ref.index)).mean()) if len(pt) else 0.0
        out.append([ids[n], len(ref), f"{100 * share:.1f}", "—" if win is None else f"{100 * win:.1f}", f"{100 * extra:.1f}"])
    return out


def turn_rows(ids, names, stats):
    """Строки: id, оборот отбора за пересмотр 2015–2021, % — точка, S4w; заходы бумаг в отбор у точки и у S4w; нет статистики — тире."""
    out, b = [], stats.get(B27.S4W, {})
    for n in names:
        s = stats.get(n, {})
        out.append([ids[n], f"{100 * s['turn']:.1f}", f"{100 * b['turn']:.1f}" if "turn" in b else "—", s["sel_runs"], b.get("sel_runs", "—")] if "turn" in s else [ids[n], "—", "—", "—", "—"])
    return out


def empty_rows(ids, names, stats):
    """Строки: id, доля пересмотров 2015–2021 с пустыми местами, % — точка и S4w (у WB; у прочих — тире)."""
    ref = stats.get("_S4w", {}).get("empty")
    return [[ids[n], f"{100 * stats[n]['empty']:.1f}" if "empty" in stats.get(n, {}) else "—", "—" if ref is None else f"{100 * ref:.1f}"] for n in names]


def sections(ids, nodes, path_of, stats):
    """Разделы: разные бумаги и малые заходы, доля по всем дням вместе и по бумагам, оборот отбора, бумаго-дни S4w, которых нет у точки, пустые места у WB."""
    few, share = share_rows(ids, nodes, path_of)
    blk, wb = B27.block, [n for n in nodes if ids[n].startswith("WB")]
    return ["Число разных бумаг, побывавших в позиции за 2015–2021 (точка, S4w), бумаг с менее чем 50 днями в позиции (точка, S4w) и доля прибыльных среди их дней, % (точка, S4w):", "",
            blk(["id", "разных", "осн", "<50", "осн", "приб.<50", "осн"], few), "",
            "Доля прибыльных дней по всем дням вместе и среднее по бумагам (определение карточки), % — точка, S4w:", "",
            blk(["id", "общая", "ср.бум", "общ.осн", "ср.осн"], share), "",
            "Оборот отбора за пересмотр 2015–2021 (доля мест, сменивших бумагу), % — точка, S4w; заходов бумаг в отбор у точки и у S4w:", "",
            blk(["id", "оборот", "осн", "заходов", "осн"], turn_rows(ids, nodes, stats)), "",
            "Бумаго-дни S4w (пары бумага × день с позицией): нет у точки, %; доля прибыльных дней S4w среди них, %; и обратное: бумаго-дни точки, которых нет у S4w, % её дней:", "",
            blk(["id", "дней S4w", "нет у т.", "приб.", "нет у S4w"], lost_rows(ids, nodes, path_of)), "",
            "Доля пересмотров 2015–2021 с пустыми местами (занято меньше n мест), % — у WB: точка, S4w:", "",
            blk(["id", "пустых", "осн"], empty_rows(ids, wb, stats))]


if __name__ == "__main__":
    a = pd.Series([1.0, -1.0, 2.0, 3.0], index=pd.MultiIndex.from_tuples([(1, "A"), (2, "A"), (1, "B"), (2, "B")]))
    b = pd.Series([1.0], index=pd.MultiIndex.from_tuples([(1, "A")]))
    assert lost_row(a, b) == (0.75, 2 / 3) and lost_row(a, a) == (0.0, None)
    assert turn_rows({"a": "WA01"}, ["a"], {}) == [["WA01", "—", "—", "—", "—"]] and empty_rows({"a": "WB01"}, ["a"], {"a": {"empty": 0.25}, "_S4w": {"empty": 0.1}}) == [["WB01", "25.0", "10.0"]]
    print("OK")
