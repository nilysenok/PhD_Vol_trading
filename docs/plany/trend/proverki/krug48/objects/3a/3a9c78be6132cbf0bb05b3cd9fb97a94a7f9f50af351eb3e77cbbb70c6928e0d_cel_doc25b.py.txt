"""Т-009, Л57: вспомогательные разделы CEL_KRUG25.md — блоки ``` шириной ≤ 60 знаков (`cel_doc11b.block`), перечень id → имя, таблицы точек (точка и рядом та же точка без дивидендов), экспозиция, веса и
волатильность, разность доли прибыльных дней и отношения Шарпа, доходности, экспозиции и волатильности к основе точки (S4u; у точек с `xd` — S4ux; `cel_grid25.base_of`) и к S4h (`hh126` круга 24), медианы по
семействам. Всё считается из реестра, `cel/vol_krug25.json` и сохранённых рядов; руками ничего не печатается. Форматы блоков — как в круге 24 (`cel_doc24b`)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc11b as B11  # noqa: E402
import cel_doc24b as B24  # noqa: E402
import cel_grid25 as G25  # noqa: E402

block, med, year_blocks, ratio_row, legend = B24.block, B24.med, B24.year_blocks, B24.ratio_row, B24.legend
S4U, S4UX, S4H = G25.S4U, G25.S4UX, G25.S4H
BASE_IDS = {S4U: "S4u", S4UX: "S4ux", S4H: "S4h"}
HEADS = {**B24.HEADS, "ratioh": ["id", "Δприб", "Ш/S4h", "Д/S4h", "Э/S4h", "вол/S4h"]}
KINDS = ("perf", "lags", "tail", "wts", "ratio", "ratioh")
RULES25 = [
    "- Движок: рынок круга 9 (`cel_run9.Bundle`, дневные бары из часовых 10…18), правила — `cel_sel25` (P25) поверх `cel_sel22`, `cel_sel19`, `cel_sel16`; `dv`: сигнал и отбор — на сырых ценах, дивиденд × 0,87 "
    "зачисляется держателю на закрытии последнего дня с дивидендом. Плеча нет: сумма весов на любом баре не больше 1 от капитала стратегии (проверка-утверждение в счёте позиций); три места; состояния бумаг "
    "(сигнал основы, `xd`, множитель `mf100e50`) — основы.",
    "- Основы: S4u = `S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv`, S4ux = S4u с `xd`; S4h = S4u с рангом `hh126` (круг 24). «осн» — S4u, у точек с `xd` — S4ux (поле `bs`); «S4h» — `hh126` круга 24 "
    "(не узел круга 25); у основы без дивидендов — основа без дивидендов.",
    "- `hhW`: счёт бумаги на пересмотре — закрытие последней сессии строго раньше даты / наибольшее закрытие за W сессий по ту же сессию включительно; история короче W — бумага не в ранге. UA: `xd` — выход только "
    "на последнем баре сессии; `wS50` — вес бумаги 1/k по k занятым местам (бумаги с местом и длинным сигналом), не больше 50 % (одна бумага — 50 %, две — по 50 %, три — по 1/3), как в круге 17; соседи — между собой "
    "(каждая точка — сосед двух других; второе прочтение «цепочка» не считалось).",
    "- UB `ch126`: среднее двух перцентильных мест среди бумаг, у которых есть оба значения: места `hh126` и доходности за 63 сессии; место — (строго меньших + (равных − 1) / 2) / (n − 1), как у `cr` круга 20. "
    "Условие `a63` — как у основы. Соседи — между собой.",
    "- UC: `hh63`, `hh189` — ранг `hhW` с другим окном, соседи — друг друга и S4h; `hh126` без `mf100e50` — множитель неполного входа равен 1 (состояние основы без фильтра рынка), собственная мера.",
    "- Показатели: `wr_t`, `mera_k`, `K_k` — как в круге 19; «Σвес» — средняя сумма весов в дни с позицией, «макс» — наибольший вес одной бумаги за день; «вол» — годовая волатильность портфельного ряда "
    "(std дневной доходности после комиссии, среднее по 17 бумагам, ddof = 1, × √252, окно 2015–2021). Δприб — разность доли прибыльных дней (п. п.); Ш/осн, Д/осн, Э/осн, вол/осн — Шарп, доходность (кал.), "
    "экспозиция, волатильность к основе; то же к S4h. Просадка — на масштабе позиции места 1/3 (17 / 3), рядом просадка портфеля.",
    "- «Доля по всем дням вместе» — по парам бумага × день с позицией (|поз.| > 0), «среднее по бумагам» — определение карточки; «оборот отбора» — средняя доля мест (из трёх), сменивших бумагу за пересмотр.",
    "- Кандидаты (карточка, «К воротам» круга 25): по одной лучшей по K_k допущенной точке на семейство, с условием «доля прибыльных дней выше основы не меньше чем на 0,1 п. п.» и «Шарп и доходность (кал.) на "
    "разработке не ниже цели S4 (0,92 и 14,8 %)»; каждая — в паре с S3h `S3-H1-N50-MN-L-f0+xd+hh126a63top3wNu+dv`; без условий лучшая по K_k точка семейства названа справочно.",
    "- Ворота этим кругом НЕ открывались; бары, индекс, ставка и дивиденды позже 30.12.2021 не читались. Ряды узлов, названных точек и их основ без дивидендов — `docs/plany/trend/cel/<имя>/daily.parquet`; ряды "
    "открытых точек (S4h, S4ux) — `cel/otkr_razrabotka/<имя>/` либо `cel/<имя>/`.",
]


def make_ids():
    ids = {}
    for fam in G25.FAMILY_RU25:
        for i, n in enumerate(G25.family_nodes(fam), 1):
            ids[n] = f"{fam}{i:02d}"
    return {**ids, **BASE_IDS}


def ref_of(n):
    """Основа точки n (S4u; у точек с `xd` — S4ux); у основ (S4u, S4ux) — None; у S4h — S4u."""
    return None if n in (S4U, S4UX) else S4U if n == S4H else G25.base_of(n)


def point_rows(by, ids, stats, names, kind):
    """Строки блока `kind`: точка и рядом та же точка без дивидендов (`<id>б`); отношения — к основе (`ratioh` — к S4h); для `<id>б` — к основе без дивидендов."""
    out = []
    for n in names:
        for nm, i in ((n, ids[n]), (by.loc[n, "base"], ids[n] + "б")):
            if nm not in by.index:
                continue
            r, st, ref = by.loc[nm], stats.get(nm), S4H if kind == "ratioh" else ref_of(n)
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
    """Блоки семейства; у UC — рядом строка S4h (`hh126` круга 24): окно 63 — 126 — 189."""
    nodes = G25.family_nodes(fam) + ([S4H] if fam == "UC" else [])
    out = [legend(ids, nodes), ""]
    for b in blocks_of(by, ids, stats, nodes):
        out += [b, ""]
    return out[:-1]


def summary(by, stats):
    """Медианы по семействам против своей основы: точек, экс/осн, вол/осн, ΔШарп, Δдох. (кал.), Δприб, число точек с Шарпом не ниже основы; последняя строка — все точки круга."""
    rows = []
    for fam, names in [(f, G25.family_nodes(f)) for f in G25.FAMILY_RU25] + [("S4", [n for f in G25.FAMILY_RU25 for n in G25.family_nodes(f)])]:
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
    assert ids[S4U] == "S4u" and ids[S4H] == "S4h" and len(set(ids.values())) == len(ids) and ref_of(S4U) is None and ref_of(S4H) == S4U and ids[G25.family_nodes("UA")[0]] == "UA01"
    assert all(ref_of(n) in (S4U, S4UX) for f in G25.FAMILY_RU25 for n in G25.family_nodes(f)) and legend(ids, [S4H]).count("\n") == 3
    print("OK")
