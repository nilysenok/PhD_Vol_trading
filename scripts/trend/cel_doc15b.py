"""Т-009, Л43: вспомогательные разделы CEL_KRUG15.md — блоки ``` шириной ≤ 60 знаков (`cel_doc11b.block`), перечень id → имя, таблицы точек (точка и рядом та же точка без дивидендов), экспозиция, веса и
волатильность, разность доли прибыльных дней и отношения к S4u (JA–JD), разность с S3f (JE), медианы по семействам, Шарп и экспозиция по годам. Всё считается из реестра, `cel/vol_krug15.json` и
сохранённых рядов; руками ничего не печатается."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc11b as B11  # noqa: E402
import cel_doc12b as B12  # noqa: E402
import cel_doc13b as B13  # noqa: E402
import cel_doc14b as B14  # noqa: E402
import cel_grid15 as G15  # noqa: E402

block, med, year_blocks = B11.block, B11.med, B12.year_blocks
S4U, S3F = G15.S4U, G15.S3_FIXED
HEADS = {**B14.HEADS, "ratio": ["id", "Δприб", "Ш/S4u", "Д/S4u", "Э/S4u", "вол/S4u"], "diff": B13.HEADS["diff"]}
S4_FAMS = ("JA", "JB", "JC", "JD")
RULES15 = [
    "- Движок: рынок круга 9 (`cel_run9.Bundle`, дневные бары из часовых 10…18), правила — `cel_sel15` (P15), `cel_sel14` (канал `uDN`, ранги), `cel_sel13` (S3); `dv`: сигнал и отбор — на сырых ценах, дивиденд × 0,87 "
    "зачисляется держателю на закрытии последнего дня с дивидендом. Плеча нет: сумма весов на любом баре не больше 1 от капитала стратегии (проверка-утверждение в счёте позиций).",
    "- JA: фильтр рынка `mfLe` (вход принимается, только если IMOEX прошлой сессии выше SMA L; открытая позиция держится до выхода) и `mfLeF` (вход при индексе ниже средней — с весом × F, без доращивания) при "
    "втором сигнале `uDN50`. JB: канал Дончиана H1 N {50, 100, 200} и множитель полосы m {3, 4, 5} (H4 p40) под `mf100e50`.",
    "- JC: `xd` — позиция (полоса ЛИБО канал, под фильтром) закрывается только на последнем баре сессии, если на нём сигнал не длинный; вход — как раньше. `ed` — и вход, и выход только на последнем баре сессии. "
    "Последний бар сессии — бар, за которым в ряду бумаги идёт бар другого дня; решение — по состоянию этого бара. Множитель неполного входа считается по состоянию после правила.",
    "- JD, JE: доля растущих дней — число сессий с закрытием выше предыдущего за последние W сессий по прошлую сессию, делённое на W. `puW` — ранг по этой доле (равенство — по порядку списка бумаг) с условием "
    "`dm63a63`; `dm63a63pQ` — прежний ранг по доходности за 63 сессии, условие: доходность за 63 сессии выше накопленной ставки и доля растущих дней за 63 сессии не ниже Q % (число × 100 ≥ Q × 63). "
    "Непрошедшая бумага не заменяется (место — в деньгах). JE: канал выхода M {75, 100} — точки круга 13 (`cel_grid13`, mx), `xd` — как в JC для S3f.",
    "- Показатели: `wr_t`, `mera_k`, `K_k` — как в круге 14; «Σвес» — средняя сумма весов в дни с позицией, «макс» — наибольший вес одной бумаги за день; «вол» — годовая волатильность портфельного ряда "
    "(std дневной доходности после комиссии, среднее по 17 бумагам, ddof = 1, × √252, окно 2015–2021). Δприб — разность доли прибыльных дней с S4u (п. п.); Ш/S4u, Д/S4u, Э/S4u, вол/S4u — Шарп, доходность "
    f"(кал.), экспозиция, волатильность к S4u (`{S4U}`, id S4u). Для JE — разности с S3f (`{S3F}`). Просадка по правилу — на масштабе 17/n, рядом просадка портфеля.",
    "- «Из чего складывается доля прибыльных дней»: по сохранённым рядам разработки, по всем парам бумага × день с позицией (|поз.| > 0) пакетом по 17 бумагам. День входа — первый день позиции (день до него "
    "без позиции); день выхода — последний день позиции (следующий день без позиции; последний день окна выходом не считается); остальные — прочие. Однодневная позиция — день входа. Прибыльный день — доходность "
    "дня после комиссии больше нуля. Общая доля — по всем парам (не среднее по бумагам, как `wr_t`), поэтому с `wr_t` совпадает приближённо.",
    "- Ворота этим кругом НЕ открывались; бары, индекс и дивиденды позже 30.12.2021 не читались. Ряды названных точек и их основ без дивидендов — `docs/plany/trend/cel/<имя>/daily.parquet`; ряды открытых точек, "
    "которых не было среди сохранённых, — `cel/otkr_razrabotka/<имя>/daily.parquet`.",
]


def make_ids():
    ids = {}
    for fam in G15.FAMILY_RU15:
        for i, n in enumerate(G15.family_nodes(fam), 1):
            ids[n] = f"{fam}{i:02d}"
    ids.update({S3F: "S3", S4U: "S4u"})
    return ids


def ratio_row(by, stats, n, ref):
    """[Δприб, Ш/ref, Д/ref, Э/ref, вол/ref] точки n к точке ref; нет статистики — тире."""
    r, rs, st, st0 = by.loc[n], by.loc[ref], stats.get(n), stats.get(ref, {})
    if st is None or not st0:
        return ["—"] * 5
    return [f"{r['wr_t'] - rs['wr_t']:+.1f}", f"{r['sharpe'] / rs['sharpe']:.2f}", f"{r['ret_k'] / rs['ret_k']:.2f}", f"{r['expo'] / rs['expo']:.2f}", f"{st['vol'] / st0['vol']:.2f}"]


def point_rows(by, ids, stats, names, kind, ref):
    """Строки блока `kind`: точка и рядом та же точка без дивидендов (`<id>б`); ref — S4u (JA–JD) или S3f (JE)."""
    if kind != "ratio":
        return B14.point_rows(by, ids, stats, names, kind, ref)
    return [[i] + ratio_row(by, stats, nm, ref) for n in names for nm, i in ((n, ids[n]), (by.loc[n, "base"], ids[n] + "б")) if nm in by.index]


def blocks_of(by, ids, stats, names, fam):
    ref, last = (S3F, "diff") if fam == "JE" else (S4U, "ratio")
    return [block(HEADS[k], point_rows(by, ids, stats, names, k, ref)) for k in ("perf", "lags", "tail", "wts", last)]


def family_blocks(by, ids, stats, fam):
    nodes = G15.family_nodes(fam)
    out = ["```\n" + "\n".join(f"{ids[n]}  {n}" for n in nodes) + "\n```", ""]
    for b in blocks_of(by, ids, stats, ([S3F] if fam == "JE" else [S4U]) + [n for n in nodes if n != S4U], fam):
        out += [b, ""]
    return out[:-1]


def summary(by, stats):
    """Медианы по семействам против S4u (JA–JD и все S4) и S3f (JE): точек, экс/ref, вол/ref, ΔШарп, Δдох. (кал.), Δприб, число точек с Шарпом не ниже ref."""
    rows = []
    for fam, ref in [(f, S4U) for f in S4_FAMS] + [("JE", S3F), ("S4", S4U)]:
        x = []
        for f in (S4_FAMS if fam == "S4" else [fam]):
            for n in G15.family_nodes(f):
                if n in by.index and n in stats and ref in stats and n != ref:
                    a, r0 = by.loc[n], by.loc[ref]
                    x.append((a["expo"] / r0["expo"], stats[n]["vol"] / stats[ref]["vol"], a["sharpe"] - r0["sharpe"], a["ret_k"] - r0["ret_k"], a["wr_t"] - r0["wr_t"]))
        if x:
            c = list(zip(*x))
            rows.append([fam, len(x), f"{med(c[0]):.2f}", f"{med(c[1]):.2f}", f"{med(c[2]):+.3f}", f"{med(c[3]):+.1f}", f"{med(c[4]):+.1f}", sum(v >= 0 for v in c[2])])
    return block(["сем.", "точек", "экс/R", "вол/R", "ΔШарп", "Δдох.", "Δприб", "Ш≥R"], rows)


if __name__ == "__main__":
    ids = make_ids()
    assert np.isclose(med([1.0, 2.0, 4.0]), 2.0) and ids[S4U] == "S4u" and len(set(ids.values())) == len(ids)
    print("OK")
