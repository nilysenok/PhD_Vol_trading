"""Т-009, Л45: вспомогательные разделы CEL_KRUG17.md — блоки ``` шириной ≤ 60 знаков (`cel_doc11b.block`), перечень id → имя, таблицы точек (точка и рядом та же точка без дивидендов), экспозиция, веса и
волатильность, разность доли прибыльных дней и отношения Шарпа, доходности, экспозиции и волатильности к СВОЕЙ основе (S4u, S4ux, S3f, S3x; основа узла — `cel_grid17.base_of`), медианы по семействам. Всё считается
из реестра, `cel/vol_krug17.json` и сохранённых рядов; руками ничего не печатается."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc11b as B11  # noqa: E402
import cel_doc16b as B16  # noqa: E402
import cel_grid17 as G17  # noqa: E402

block, med, year_blocks, legend, HEADS, ratio_row = B16.block, B16.med, B16.year_blocks, B16.legend, B16.HEADS, B16.ratio_row
BASE_IDS = {G17.S4U: "S4u", G17.S4UX: "S4ux", G17.S3F: "S3f", G17.S3X: "S3x"}
RULES17 = [
    "- Движок: рынок круга 9 (`cel_run9.Bundle`, дневные бары из часовых 10…18), правила — `cel_sel16` (P16) с `tpG` (`cel_sel17`) и весами `wS50` (`cel_sel12.hold_weight`); `dv`: сигнал и отбор — на сырых ценах, "
    "дивиденд × 0,87 зачисляется держателю на закрытии последнего дня с дивидендом. Плеча нет: сумма весов на любом баре не больше 1 от капитала стратегии (проверка-утверждение в счёте позиций).",
    "- Основы: S4u = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv`, S4ux — она же с `xd`, S3f = `S3-H1-N50-MN-L-f0+dm63a63top3wNu+dv`, S3x — она же с `xd`. «осн» в таблицах — основа этой точки: S4u (без `xd`), "
    "S4ux (с `xd`), S3x (все точки S3 круга 17); у основы без дивидендов — основа без дивидендов.",
    "- LA: S3x с длиной канала N (M = N). LB: жёсткий фильтр на вход `mfLe` (позиция открывается, только если IMOEX прошлой сессии выше средней за L сессий; открытая позиция держится до выхода стратегии) вместо "
    "неполного входа `mf100e50`; из шести узлов четыре уже были в реестре (JA, JC) — новых два (карточка называет три). LE: канал N (`uDN`) и период полосы p (m = 3) по одному изменению.",
    "- LC `tpG`: позиция закрывается на баре, где ЗАКРЫТИЕ не ниже цены входа × (1 + G) (цена входа — закрытие бара, где состояние стало длинным; максимум бара не смотрится); новый вход — только по новому сигналу: "
    "состояние сначала становится не длинным (переворот полосы вниз, выход по каналу), затем снова длинным. Порядок: объединение сигналов под фильтром → `xd` → `tpG` → множитель неполного входа.",
    "- LD `wS50`: капитал делится поровну между бумагами отбора, у которых длинное состояние объединённого сигнала с учётом фильтра (1/k, k ≤ 3), не больше 50 % на бумагу; при неполном входе вес бумаги = доля "
    "× 0,5 (множитель `mf100e50` остаётся); сумма весов не больше 1.",
    "- Показатели: `wr_t`, `mera_k`, `K_k` — как в круге 16; «Σвес» — средняя сумма весов в дни с позицией, «макс» — наибольший вес одной бумаги за день; «вол» — годовая волатильность портфельного ряда (std дневной "
    "доходности после комиссии, среднее по 17 бумагам, ddof = 1, × √252, окно 2015–2021). Δприб — разность доли прибыльных дней с основой (п. п.); Ш/осн, Д/осн, Э/осн, вол/осн — Шарп, доходность (кал.), "
    "экспозиция, волатильность к основе. Просадка по правилу — на масштабе 17/n, рядом просадка портфеля.",
    "- «Из чего складывается доля прибыльных дней» — как в круге 16 (дни входа, выхода, прочие; общая доля по парам; среднее по 17 бумагам; бумаги с менее чем 50 днями в позиции; заходы в отбор). Для LC добавлено: "
    "число (бумага, день) в позиции, когда сработала цель, и доля прибыльных среди этих дней; рядом — доля прибыльных среди всех дней выхода (последний день позиции) точки.",
    "- Кандидаты (карточка, «К воротам»): условие «доля прибыльных дней выше основы не меньше чем на 0,1 п. п.» — у всех семейств, кроме LB; LA читается с условием (задание Л45, п. 3); без условия лучшая по K_k "
    "точка каждого семейства названа справочно.",
    "- Ворота этим кругом НЕ открывались; бары, индекс и дивиденды позже 30.12.2021 не читались. Ряды названных точек и их основ без дивидендов — `docs/plany/trend/cel/<имя>/daily.parquet`; ряды открытых точек, "
    "которых не было среди сохранённых, — `cel/otkr_razrabotka/<имя>/daily.parquet`.",
]


def make_ids():
    ids = {}
    for fam in G17.FAMILY_RU17:
        for i, n in enumerate(G17.family_nodes(fam), 1):
            ids[n] = f"{fam}{i:02d}"
    return {**ids, **BASE_IDS}


def ref_of(n):
    """Основа точки n (имя с `dv`) — S4u, S4ux, S3x; у основы — None."""
    return None if n in BASE_IDS else G17.base_of(n)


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
    nodes = G17.family_nodes(fam)
    out = [legend(ids, nodes), ""]
    for b in blocks_of(by, ids, stats, nodes):
        out += [b, ""]
    return out[:-1]


def summary(by, stats):
    """Медианы по семействам против своих основ: точек, экс/осн, вол/осн, ΔШарп, Δдох. (кал.), Δприб, число точек с Шарпом не ниже основы; строки — семейства, затем S4 и S3 отдельно."""
    rows, allp = [], G17.all_by_name17()
    groups = [(f, list(G17.family_nodes(f))) for f in G17.FAMILY_RU17]
    groups += [(s, [n for f in G17.FAMILY_RU17 for n in G17.family_nodes(f) if allp[n].strat == s]) for s in ("S4", "S3")]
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
    assert ids[G17.S4U] == "S4u" and len(set(ids.values())) == len(ids) and ref_of(G17.S4U) is None
    assert all(ref_of(n) in BASE_IDS for f in G17.FAMILY_RU17 for n in G17.family_nodes(f)) and legend(ids, [G17.S3F]).count("\n") == 3
    print("OK")
