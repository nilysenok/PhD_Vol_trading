"""Т-009, Л58: вспомогательные разделы CEL_KRUG26.md — блоки ``` шириной ≤ 60 знаков (`cel_doc11b.block`), перечень id → имя, таблицы точек (точка и рядом та же точка без дивидендов), экспозиция, веса и
волатильность, разность доли прибыльных дней и отношения Шарпа, доходности, экспозиции и волатильности к S4u (основа условия карточки; `cel_grid26.base_of`) и к S4c (`ch126` круга 25), медианы по семействам.
Всё считается из реестра, `cel/vol_krug26.json` и сохранённых рядов; руками ничего не печатается. Форматы блоков — как в круге 25 (`cel_doc25b`)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc11b as B11  # noqa: E402
import cel_doc25b as B25  # noqa: E402
import cel_grid26 as G26  # noqa: E402

block, med, year_blocks, ratio_row, legend = B25.block, B25.med, B25.year_blocks, B25.ratio_row, B25.legend
S4U, S4C = G26.S4U, G26.S4C
BASE_IDS = {S4U: "S4u", S4C: "S4c"}
HEADS = {**B25.HEADS, "ratioh": ["id", "Δприб", "Ш/S4c", "Д/S4c", "Э/S4c", "вол/S4c"]}
KINDS = B25.KINDS
RULES26 = [
    "- Движок: рынок круга 9 (`cel_run9.Bundle`, дневные бары из часовых 10…18), правила — `cel_sel25` (P25) со счётом составного ранга `cel_sel26` (P26) поверх `cel_sel22`, `cel_sel19`, `cel_sel16`; `dv`: сигнал и "
    "отбор — на сырых ценах, дивиденд × 0,87 зачисляется держателю на закрытии последнего дня с дивидендом. Плеча нет: сумма весов на любом баре не больше 1 от капитала стратегии (проверка-утверждение в счёте "
    "позиций); три места; состояния бумаг (сигнал основы, `xd`, множитель `mf100e50`) — основы.",
    "- Основы: S4u = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv`; S4c = S4u с рангом `ch126` (круг 25). «осн» — S4u у всех точек (карточка: «не меньше 0,1 п. п. к S4u»; поле `bs`; второе прочтение — "
    "S4ux у точек с `xd`, как в круге 25, — не считалось); «S4c» — `ch126` круга 25 (не узел круга 26); у основы без дивидендов — основа без дивидендов.",
    "- VA: S4c с весами `wS50` вместо `wNu` (вес бумаги 1/k по k занятым местам с сигналом, не больше 50 %: одна бумага — 50 %, две — по 50 %, три — по 1/3, как в круге 17), S4c + `xd` (выход только на последнем "
    "баре сессии) и S4c + `xd` + `wS50`; точка S4c + `xd` уже была в реестре (круг 25, UB02) — не пересчитывалась, её строка взята как есть (в таблицах — VA02). Соседи — между собой.",
    "- Составной ранг: среднее перцентильных мест среди бумаг, у которых есть ВСЕ слагаемые; место — (строго меньших + (равных − 1) / 2) / (n − 1), как у `cr` круга 20; условие `a63` — как у основы. "
    "VB `c3`: места `hh126`, доходности за 63 сессии и остаточного моментума `rb126` (круг 19); `cq126`: места `hh126` и `rb126`. VC `chA.B`: места `hhA` и доходности за B сессий; `ch126` = `ch126.63` — S4c. "
    "`hhW`: закрытие последней сессии строго раньше даты / наибольшее закрытие за W сессий по ту же сессию включительно. Соседи VB — между собой; VC — между собой и S4c.",
    "- Показатели: `wr_t`, `mera_k`, `K_k` — как в круге 19; «Σвес» — средняя сумма весов в дни с позицией, «макс» — наибольший вес одной бумаги за день; «вол» — годовая волатильность портфельного ряда "
    "(std дневной доходности после комиссии, среднее по 17 бумагам, ddof = 1, × √252, окно 2015–2021). Δприб — разность доли прибыльных дней (п. п.); Ш/осн, Д/осн, Э/осн, вол/осн — Шарп, доходность (кал.), "
    "экспозиция, волатильность к S4u; то же к S4c. Просадка — на масштабе позиции места 1/3 (17 / 3), рядом просадка портфеля.",
    "- «Доля по всем дням вместе» — по парам бумага × день с позицией (|поз.| > 0), «среднее по бумагам» — определение карточки; «оборот отбора» — средняя доля мест (из трёх), сменивших бумагу за пересмотр; "
    "«тройка = S4c» — доля месяцев пересмотра 2015–2021, в которых три первых бумаги ранга (до `a63`) те же, что у S4c (месяц, где в одном из рангов меньше трёх бумаг, не считается).",
    "- Кандидаты (карточка, «К воротам» круга 26): по одной лучшей по K_k допущенной точке на семейство, с условием «доля прибыльных дней выше S4u не меньше чем на 0,1 п. п.» и «Шарп и доходность (кал.) на "
    "разработке не ниже цели S4 (0,92 и 14,8 %)»; каждая — в паре с S3h `S3-H1-N50-MN-L-f0+xd+hh126a63top3wNu+dv`; без условий лучшая по K_k точка семейства названа справочно.",
    "- Ворота этим кругом НЕ открывались; бары, индекс, ставка и дивиденды позже 30.12.2021 не читались. Ряды узлов, названных точек и их основ без дивидендов — `docs/plany/trend/cel/<имя>/daily.parquet`; ряды "
    "открытых точек (S4c, S4h, S4ux) — `cel/otkr_razrabotka/<имя>/` либо `cel/<имя>/`.",
]


def make_ids():
    ids = {}
    for fam in G26.FAMILY_RU26:
        for i, n in enumerate(G26.family_nodes(fam), 1):
            ids[n] = f"{fam}{i:02d}"
    return {**ids, **BASE_IDS}


def ref_of(n):
    """Основа точки n — S4u (у S4c тоже; у S4u — None)."""
    return G26.base_of(n) if n != S4C else S4U


def point_rows(by, ids, stats, names, kind):
    """Строки блока `kind`: точка и рядом та же точка без дивидендов (`<id>б`); отношения — к S4u (`ratioh` — к S4c); для `<id>б` — к основе без дивидендов."""
    out = []
    for n in names:
        for nm, i in ((n, ids[n]), (by.loc[n, "base"], ids[n] + "б")):
            if nm not in by.index:
                continue
            r, st, ref = by.loc[nm], stats.get(nm), S4C if kind == "ratioh" else ref_of(n)
            ref = None if ref is None or ref == n else (ref if nm == n else by.loc[ref, "base"])
            v0 = stats.get(ref, {}).get("vol") if ref else None
            if kind in ("ratio", "ratioh"):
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
    return [block(HEADS[k], point_rows(by, ids, stats, names, k)) for k in KINDS]


def family_blocks(by, ids, stats, fam):
    """Блоки семейства; у VC — рядом строка S4c (`ch126` = `ch126.63` круга 25): плато по паре окон."""
    nodes = G26.family_nodes(fam) + ([S4C] if fam == "VC" else [])
    out = [legend(ids, nodes), ""]
    for b in blocks_of(by, ids, stats, nodes):
        out += [b, ""]
    return out[:-1]


def summary(by, stats):
    """Медианы по семействам против S4u: точек, экс/осн, вол/осн, ΔШарп, Δдох. (кал.), Δприб, число точек с Шарпом не ниже S4u; последняя строка — все точки круга."""
    rows = []
    for fam, names in [(f, G26.family_nodes(f)) for f in G26.FAMILY_RU26] + [("S4", [n for f in G26.FAMILY_RU26 for n in G26.family_nodes(f)])]:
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
    assert ids[S4U] == "S4u" and ids[S4C] == "S4c" and len(set(ids.values())) == len(ids) and ref_of(S4U) is None and ref_of(S4C) == S4U and ids[G26.family_nodes("VA")[0]] == "VA01"
    assert all(ref_of(n) == S4U for f in G26.FAMILY_RU26 for n in G26.family_nodes(f)) and legend(ids, [S4C]).count("\n") == 3
    print("OK")
