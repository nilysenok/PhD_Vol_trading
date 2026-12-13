"""Т-009, Л48: вспомогательные разделы CEL_KRUG19.md — блоки ``` шириной ≤ 60 знаков (`cel_doc11b.block`), перечень id → имя, таблицы точек (точка и рядом та же точка без дивидендов), экспозиция, веса и
волатильность, разность доли прибыльных дней и отношения Шарпа, доходности, экспозиции и волатильности к СВОЕЙ основе (S4u, S4ux, S3f, S3x; основа узла — `cel_grid19.base_of`), медианы по семействам. Всё считается
из реестра, `cel/vol_krug19.json` и сохранённых рядов; руками ничего не печатается."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc11b as B11  # noqa: E402
import cel_doc16b as B16  # noqa: E402
import cel_grid19 as G19  # noqa: E402

block, med, year_blocks, legend, HEADS, ratio_row = B16.block, B16.med, B16.year_blocks, B16.legend, B16.HEADS, B16.ratio_row
BASE_IDS = {G19.S4U: "S4u", G19.S4UX: "S4ux", G19.S3F: "S3f", G19.S3X: "S3x"}
RULES19 = [
    "- Движок: рынок круга 9 (`cel_run9.Bundle`, дневные бары из часовых 10…18), правила — `cel_sel19` (P19) поверх `cel_sel18`, `cel_sel16`, `cel_sel14`, `cel_sel13`; `dv`: сигнал и отбор — на сырых ценах, дивиденд × 0,87 "
    "зачисляется держателю на закрытии последнего дня с дивидендом. Плеча нет: сумма весов на любом баре не больше 1 от капитала стратегии (проверка-утверждение в счёте позиций); три места по 1/3.",
    "- Основы: S4u = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv`, S4ux — она же с `xd`, S3f = `S3-H1-N50-MN-L-f0+dm63a63top3wNu+dv`, S3x — она же с `xd`. «осн» в таблицах — основа этой точки: "
    "NA — S3x; NB — своя из четырёх; NC — S4u и S3x; ND — S4u и S3f; у основы без дивидендов — основа без дивидендов.",
    "- NA (S3x, лотерея, названа открыто): `nt{T}g{g}` — через T сессий после входа закрытие не выше цены входа × (1 + g) — выход на этом закрытии (на последнем баре сессии), новый вход — по новому пробою; `be{G}` — после "
    "закрытия не ниже входа × (1 + G) выход при закрытии не выше входа; затем, как у основы, выход каждой позиции — только на последнем баре сессии (`xd`). K_k у точек NA — собственная мера (соседей нет).",
    "- NB `p2` / `pq5`: тройка по рангу — первые три бумаги ранга (доходность за 63 сессии) на пересмотре, до условия абсолютного моментума. `p2`: в отбор попадает бумага, бывшая в тройке на этом и на прошлом пересмотре; "
    "`pq5`: бумага тройки, бывшая на прошлом пересмотре в первой пятёрке. Условие абсолютного моментума — сейчас, как у основы; на первом пересмотре отбора нет; свободные места — в деньгах. Соседи для K — `p2` и `pq5` друг для друга.",
    "- NC `rbW`: ранг — log C[i]/C[i−W] бумаги минус бета × log J[i]/J[i−W] индекса IMOEX (J — закрытие индекса на дату сессии бумаги), i — последняя сессия строго раньше пересмотра; бета — по дневным log-доходностям "
    "бумаги и индекса за 126 сессий до i включительно; истории короче 126 сессий нет — бумага в ранг не входит. Условие абсолютного моментума — `dm63a63`. Соседи для K — W 63 и 126 при той же основе.",
    "- ND `xo`: выход, возникший на баре t (состояние стало не длинным), исполняется на первом баре следующей сессии; если на нём состояние снова длинное — выход отменяется; вход — как раньше. K_k — собственная мера.",
    "- Показатели: `wr_t`, `mera_k`, `K_k` — как в круге 18; «Σвес» — средняя сумма весов в дни с позицией, «макс» — наибольший вес одной бумаги за день; «вол» — годовая волатильность портфельного ряда "
    "(std дневной доходности после комиссии, среднее по 17 бумагам, ddof = 1, × √252, окно 2015–2021). Δприб — разность доли прибыльных дней с основой (п. п.); Ш/осн, Д/осн, Э/осн, вол/осн — Шарп, доходность "
    "(кал.), экспозиция, волатильность к основе. Просадка по правилу — на масштабе позиции полного веса места (17 / 3), рядом просадка портфеля.",
    "- «Доля по всем дням вместе» — по парам бумага × день с позицией (|поз.| > 0), «среднее по бумагам» — определение карточки (среднее по 17 бумагам долей прибыльных дней, бумага без дней — ноль; `wr_t` — "
    "среднее по бумагам с днями в позиции). «Число разных бумаг» — бумаги с хотя бы одним днём в позиции за 2015–2021; «<50 дней» — бумаги с менее чем 50 днями в позиции (в том числе без дней).",
    "- Кандидаты (карточка, «К воротам»): по одной лучшей по K_k допущенной точке каждой стратегии на семейство (NA — только S3; NB, NC, ND — S3 и S4) с условием «доля прибыльных дней выше основы не меньше чем на "
    "0,1 п. п.»; S3 — в паре с S4u, S4 — в паре с S3f; без условия лучшая по K_k точка каждого семейства названа справочно.",
    "- Ворота этим кругом НЕ открывались; бары, индекс и дивиденды позже 30.12.2021 не читались. Ряды узлов семейств, названных точек и их основ без дивидендов — "
    "`docs/plany/trend/cel/<имя>/daily.parquet`; ряды открытых точек, которых не было среди сохранённых, — `cel/otkr_razrabotka/<имя>/daily.parquet`.",
]


def make_ids():
    ids = {}
    for fam in G19.FAMILY_RU19:
        for i, n in enumerate(G19.family_nodes(fam), 1):
            ids[n] = f"{fam}{i:02d}"
    return {**ids, **BASE_IDS}


def ref_of(n):
    """Основа точки n (имя с `dv`) — S4u, S4ux, S3f, S3x; у основы — None."""
    return None if n in BASE_IDS else G19.base_of(n)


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
    nodes = G19.family_nodes(fam)
    out = [legend(ids, nodes), ""]
    for b in blocks_of(by, ids, stats, nodes):
        out += [b, ""]
    return out[:-1]


def summary(by, stats):
    """Медианы по семействам против своих основ: точек, экс/осн, вол/осн, ΔШарп, Δдох. (кал.), Δприб, число точек с Шарпом не ниже основы; строки — семейства, затем S4 и S3 отдельно."""
    rows, allp = [], G19.all_by_name19()
    groups = [(f, list(G19.family_nodes(f))) for f in G19.FAMILY_RU19]
    groups += [(s, [n for f in G19.FAMILY_RU19 for n in G19.family_nodes(f) if allp[n].strat == s]) for s in ("S4", "S3")]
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
    assert ids[G19.S4U] == "S4u" and len(set(ids.values())) == len(ids) and ref_of(G19.S4U) is None and ids[G19.family_nodes("NA")[0]] == "NA01"
    assert all(ref_of(n) in BASE_IDS for f in G19.FAMILY_RU19 for n in G19.family_nodes(f)) and legend(ids, [G19.S3F]).count("\n") == 3
    print("OK")
