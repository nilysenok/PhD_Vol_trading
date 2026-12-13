"""Т-009, Л44: вспомогательные разделы CEL_KRUG16.md — блоки ``` шириной ≤ 60 знаков (`cel_doc11b.block`), перечень id → имя (две строки на точку: имена длиннее 55 знаков), таблицы точек (точка и рядом та же точка
без дивидендов), экспозиция, веса и волатильность, разность доли прибыльных дней и отношения Шарпа, доходности, экспозиции и волатильности к СВОЕЙ основе (S4u, S4ux, S3f, S3x), медианы по семействам, Шарп и
экспозиция по годам. Всё считается из реестра, `cel/vol_krug16.json` и сохранённых рядов; руками ничего не печатается."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc11b as B11  # noqa: E402
import cel_doc12b as B12  # noqa: E402
import cel_doc14b as B14  # noqa: E402
import cel_grid16 as G16  # noqa: E402

block, med, year_blocks, WIDTH = B11.block, B11.med, B12.year_blocks, B11.WIDTH
BASE_IDS = {G16.S4U: "S4u", G16.S4UX: "S4ux", G16.S3F: "S3f", G16.S3X: "S3x"}
HEADS = {**B14.HEADS, "ratio": ["id", "Δприб", "Ш/осн", "Д/осн", "Э/осн", "вол/осн"]}
RULES16 = [
    "- Движок: рынок круга 9 (`cel_run9.Bundle`, дневные бары из часовых 10…18), правила — `cel_sel16` (P16) поверх `cel_sel15`, `cel_sel14`, `cel_sel13`; `dv`: сигнал и отбор — на сырых ценах, дивиденд × 0,87 "
    "зачисляется держателю на закрытии последнего дня с дивидендом. Плеча нет: сумма весов на любом баре не больше 1 от капитала стратегии (проверка-утверждение в счёте позиций).",
    "- Основы: S4u = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv`, S4ux — она же с `xd`, S3f = `S3-H1-N50-MN-L-f0+dm63a63top3wNu+dv`, S3x — она же с `xd`. Каждая точка круга 16 — основа с одним "
    "новым правилом; «осн» в таблицах — основа этой точки (у основы без дивидендов — основа без дивидендов).",
    "- KA `hyK`: в день пересмотра бумага прошлого отбора (в рынке, то есть на месте и с выполненным условием абсолютного моментума) остаётся, если её ранг (по доходности за 63 сессии среди бумаг с историей) не "
    "хуже K и условие выполнено сейчас; свободные места занимают лучшие по рангу из остальных; место без условия — в деньгах, как у основы. K = 3 — сама основа. KB `qr`: пересмотр в первую сессию квартала.",
    "- KC `lqM`: ранг — только среди M бумаг с наибольшей медианой дневного оборота в рублях (объём × закрытие дневных баров) за 252 сессии по прошлую сессию (история короче — окно усекается; пересчёт в день "
    "пересмотра). У VTBR цены ряда приведены к единицам после обратного сплита 5000:1 (15.07.2024), объём — нет: до этой даты объём делится на 5000 (`cel_div.UNIT_FIX`, как дивиденд).",
    "- KD `eo`: вход (первое длинное состояние) исполняется на первом баре сессии, следующей за сессией бара сигнала, если на нём состояние ещё длинное; иначе отменён. KE `mhH`: сессия бара входа — первая из H; "
    "выход не исполняется на барах сессий входа … входа + H − 1; позиция закрывается на первом баре, где состояние не длинное, начиная с сессии входа + H. Порядок: объединение сигналов под фильтром → `xd` → `eo` | `mhH`.",
    "- Показатели: `wr_t`, `mera_k`, `K_k` — как в круге 15; «Σвес» — средняя сумма весов в дни с позицией, «макс» — наибольший вес одной бумаги за день; «вол» — годовая волатильность портфельного ряда "
    "(std дневной доходности после комиссии, среднее по 17 бумагам, ddof = 1, × √252, окно 2015–2021). Δприб — разность доли прибыльных дней с основой (п. п.); Ш/осн, Д/осн, Э/осн, вол/осн — Шарп, доходность "
    "(кал.), экспозиция, волатильность к основе. Просадка по правилу — на масштабе 17/n, рядом просадка портфеля.",
    "- «Из чего складывается доля прибыльных дней»: по сохранённым рядам разработки, по всем парам бумага × день с позицией (|поз.| > 0). День входа — первый день позиции; день выхода — последний день позиции "
    "(последний день окна выходом не считается); остальные — прочие; однодневная позиция — день входа. Прибыльный день — доходность дня после комиссии больше нуля. «Общая» — по всем парам вместе, «ср.бум» — "
    "среднее по 17 бумагам доли прибыльных дней каждой (бумага без дней — ноль), `wr_t` — определение карточки. «Бумаг <50» — бумаги с менее чем 50 днями в позиции за 2015–2021 (в том числе без дней). "
    "«Заходы» — серии подряд идущих периодов пересмотра, в которых бумага в рынке (на месте отбора и с выполненным условием), по 17 бумагам за 2015–2021; «ср.длина» — в сессиях, «ср.период» — в периодах пересмотра.",
    "- Ворота этим кругом НЕ открывались; бары, индекс и дивиденды позже 30.12.2021 не читались. Ряды названных точек и их основ без дивидендов — `docs/plany/trend/cel/<имя>/daily.parquet`; ряды открытых точек, "
    "которых не было среди сохранённых, — `cel/otkr_razrabotka/<имя>/daily.parquet`.",
]


def make_ids():
    ids = {}
    for fam in G16.FAMILY_RU16:
        for i, n in enumerate(G16.family_nodes(fam), 1):
            ids[n] = f"{fam}{i:02d}"
    return {**ids, **BASE_IDS}


def legend(ids, names):
    """Перечень id → имя: id и имя на разных строках (имя с отступом 2 знака ≤ ширины блока)."""
    lines = [x for n in names for x in (ids[n], "  " + n)]
    over = [x for x in lines if len(x) > WIDTH]
    if over:
        raise ValueError(f"имя длиннее блока: {over[0]}")
    return "```\n" + "\n".join(lines) + "\n```"


def ref_of(n):
    """Основа точки n (имя с `dv`) — S4u, S4ux, S3f, S3x; у основы — None."""
    return None if n in BASE_IDS else G16.all_by_name16()[n].bs


def ratio_row(by, stats, nm, ref):
    """[Δприб, Ш/ref, Д/ref, Э/ref, вол/ref] точки nm к точке ref; нет статистики — тире."""
    r, rs, st, st0 = by.loc[nm], by.loc[ref], stats.get(nm), stats.get(ref, {})
    if st is None or not st0:
        return ["—"] * 5
    return [f"{r['wr_t'] - rs['wr_t']:+.1f}", f"{r['sharpe'] / rs['sharpe']:.2f}", f"{r['ret_k'] / rs['ret_k']:.2f}", f"{r['expo'] / rs['expo']:.2f}", f"{st['vol'] / st0['vol']:.2f}"]


def point_rows(by, ids, stats, names, kind):
    """Строки блока `kind`: точка и рядом та же точка без дивидендов (`<id>б`); отношения — к основе (для `<id>б` — к основе без дивидендов)."""
    out = []
    for n in names:
        for nm, i in ((n, ids[n]), (by.loc[n, "base"], ids[n] + "б")):
            if nm not in by.index:
                continue
            r, st, ref = by.loc[nm], stats.get(nm), ref_of(n)
            ref = None if ref is None else (ref if nm == n else by.loc[ref, "base"])
            v0 = stats.get(ref, {}).get("vol") if ref else None
            if kind == "ratio":
                row = ["—"] * 5 if ref is None else ratio_row(by, stats, nm, ref)
            elif kind == "wts":
                row = ["—"] * 4 if st is None else [f"{r['expo']:.1f}", f"{100 * st['wsum']:.1f}", f"{100 * st['wmax']:.1f}", f"{st['vol']:.1f}"]
            elif kind == "tail":
                row = B11.tail(r, {nm: st["vol"]} if st is not None else {}, v0)
            else:
                row = {"perf": B11.perf, "lags": B11.lags}[kind](r)
            out.append([i] + row)
    return out


def blocks_of(by, ids, stats, names):
    return [block(HEADS[k], point_rows(by, ids, stats, names, k)) for k in ("perf", "lags", "tail", "wts", "ratio")]


def family_blocks(by, ids, stats, fam):
    nodes = G16.family_nodes(fam)
    out = [legend(ids, nodes), ""]
    for b in blocks_of(by, ids, stats, nodes):
        out += [b, ""]
    return out[:-1]


def summary(by, stats):
    """Медианы по семействам против своих основ: точек, экс/осн, вол/осн, ΔШарп, Δдох. (кал.), Δприб, число точек с Шарпом не ниже основы; строки — семейства, затем S4 и S3 отдельно."""
    rows, allp = [], G16.all_by_name16()
    groups = [(f, [n for n in G16.family_nodes(f)]) for f in G16.FAMILY_RU16]
    groups += [(s, [n for f in G16.FAMILY_RU16 for n in G16.family_nodes(f) if allp[n].strat == s]) for s in ("S4", "S3")]
    for fam, names in groups:
        x = []
        for n in names:
            ref = ref_of(n)
            if n in by.index and n in stats and ref in stats:
                a, r0 = by.loc[n], by.loc[ref]
                x.append((a["expo"] / r0["expo"], stats[n]["vol"] / stats[ref]["vol"], a["sharpe"] - r0["sharpe"], a["ret_k"] - r0["ret_k"], a["wr_t"] - r0["wr_t"]))
        if x:
            c = list(zip(*x))
            rows.append([fam, len(x), f"{med(c[0]):.2f}", f"{med(c[1]):.2f}", f"{med(c[2]):+.3f}", f"{med(c[3]):+.1f}", f"{med(c[4]):+.1f}", sum(v >= 0 for v in c[2])])
    return block(["сем.", "точек", "экс/R", "вол/R", "ΔШарп", "Δдох.", "Δприб", "Ш≥R"], rows)


if __name__ == "__main__":
    ids = make_ids()
    assert np.isclose(med([1.0, 2.0, 4.0]), 2.0) and ids[G16.S4U] == "S4u" and len(set(ids.values())) == len(ids) and ref_of(G16.S4U) is None
    assert legend(ids, [G16.S3F]).count("\n") == 3 and all(ref_of(n) in BASE_IDS for f in G16.FAMILY_RU16 for n in G16.family_nodes(f))
    print("OK")
