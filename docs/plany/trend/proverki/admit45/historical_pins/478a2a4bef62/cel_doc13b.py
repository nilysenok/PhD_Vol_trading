"""Т-009, Л41: вспомогательные разделы CEL_KRUG13.md — блоки ``` шириной ≤ 60 знаков (`cel_doc11b.block`), перечень id → имя, таблицы точек (точка и рядом та же точка без дивидендов), экспозиция, веса и волатильность,
отношения к точкам открытий 48 и 55 (GB–GE), разность с S3f (GA), медианы по семействам, Шарп и экспозиция по годам. Всё считается из реестра, `cel/vol_krug13.json` и сохранённых рядов; руками ничего не печатается."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc11b as B11  # noqa: E402
import cel_doc12b as B12  # noqa: E402
import cel_grid13 as G13  # noqa: E402

block, med, year_blocks = B11.block, B11.med, B12.year_blocks
R48, R55 = G13.REF13
HEADS = {**B11.HEADS, "wts": ["id", "экс.%", "Σвес%", "макс%", "вол.%"], "ratio": ["id", "Ш/48", "Д/48", "Э/48", "Ш/55", "Д/55", "Э/55"], "diff": ["id", "ΔШ", "Δдох.", "Δприб", "Э/S3", "вол/S3"]}
RULES13 = [
    "- Движок: рынок круга 9 (`cel_run9.Bundle`, дневные бары из часовых 10…18), правила — `cel_sel13` (P13), `cel_sel12` (GB); `dv`: сигнал и отбор — на сырых ценах, дивиденд × 0,87 зачисляется держателю на закрытии "
    "последнего дня с дивидендом. Плеча нет: сумма весов на любом баре не больше 1 от капитала стратегии (проверка-утверждение в счёте позиций).",
    "- GA: правила поверх S3f (канал N50, отбор `dm63a63`, три места): M — канал выхода; `ntT_g` — выход по времени (T сессий, закрытие не выше входа × (1 + g), новый вход только по новому пробою); `mfLe`, `mfLe50` — "
    "фильтр на вход; `cfH4p40m3x1|x2` — вход по пробою, только если Supertrend H4 p40 m3 (последний закрытый бар H4) вверх, выход по каналу (x1) либо и при повороте полосы вниз (x2); `beG` — после закрытия не ниже "
    "входа × (1 + G) выход при закрытии не выше входа, новый вход — только по новому пробою.",
    "- GC: `mxSTp` — Supertrend IMOEX (p, множитель 3) по дневным high, low, close прошлой сессии вверх; `brQ` — доля из 17 бумаг, у которых направление собственной полосы B4x на закрытии прошлой сессии вверх, не меньше Q "
    "(бумага без истории не считается длинной, знаменатель 17); режим `e` — флаг только на входе, `e50` — вход при флаге «вниз» с весом × 0,5 без доращивания.",
    "- GD: ранг по данным до первой сессии периода (месяца; `lm63wk` — недели): `lm21`, `lm126`, `lm252s21` (за 252 сессии без последних 21), `rm63` (доходность за 63 сессии / std дневных log-доходностей тех же сессий, "
    "ddof = 1), `hi252` (закрытие / максимум закрытий за 252 сессии), `dm63a63` (как у S3f; непрошедшая бумага не заменяется); три места, вес 1/3.",
    "- GE: `mfLe50u` — вход при индексе ниже средней с весом × 0,5, на первом баре сессии при индексе выше средней и длинном состоянии вес доводится до полного; `pyG` — любой вход с весом × 0,5, полный вес на баре после "
    "закрытия не ниже входа × (1 + G).",
    "- Показатели: `wr_t`, `mera_k`, `K_k` — как в круге 12; «Σвес» — средняя сумма весов в дни с позицией, «макс» — наибольший вес одной бумаги за день, оба — доли капитала; «вол» — годовая волатильность портфельного "
    "ряда (std дневной доходности после комиссии, среднее по 17 бумагам, ddof = 1, × √252, окно 2015–2021). Отношения: Ш/48, Д/48, Э/48 — Шарп, доходность (кал.), экспозиция точки к точке открытия 48 "
    f"(`{R48}`); …/55 — к точке открытия 55 (`{R55}`). Для GA — разности с S3f (`{G13.S3_FIXED}`). Просадка по правилу — на масштабе 17/3, рядом просадка портфеля.",
    "- Ворота этим кругом НЕ открывались; бары, индекс и дивиденды позже 30.12.2021 не читались. Ряды названных точек и их основ без дивидендов — `docs/plany/trend/cel/<имя>/daily.parquet`; ряды открытых точек, "
    "которых не было среди сохранённых, — `cel/otkr_razrabotka/<имя>/daily.parquet`.",
]


def make_ids():
    ids = {}
    for fam in G13.FAMILY_RU13:
        for i, n in enumerate(G13.family_nodes(fam), 1):
            ids[n] = f"{fam}{i:02d}"
    ids.update({G13.S3_FIXED: "S3", R48: "R48", R55: "R55"})
    return ids


def point_rows(by, ids, stats, names, kind, ref=None):
    """Строки блока `kind`: точка и рядом та же точка без дивидендов (`<id>б`). ref — имя точки сравнения для волатильности и разностей."""
    out, rs, st0 = [], by.loc[ref] if ref in by.index else None, stats.get(ref, {})
    for n in names:
        for nm, i in ((n, ids[n]), (by.loc[n, "base"], ids[n] + "б")):
            if nm not in by.index:
                continue
            r, st = by.loc[nm], stats.get(nm)
            v = None if st is None else st["vol"]
            if kind == "tail":
                row = B11.tail(r, {nm: v} if v is not None else {}, st0.get("vol") if nm != ref else None)
            elif kind == "wts":
                row = ["—"] * 4 if st is None else [f"{r['expo']:.1f}", f"{100 * st['wsum']:.1f}", f"{100 * st['wmax']:.1f}", f"{st['vol']:.1f}"]
            elif kind == "ratio":
                row = ["—"] * 6 if st is None else [x for q in (R48, R55) for x in (f"{r['sharpe'] / by.loc[q, 'sharpe']:.2f}", f"{r['ret_k'] / by.loc[q, 'ret_k']:.2f}", f"{r['expo'] / by.loc[q, 'expo']:.2f}")]
            elif kind == "diff":
                row = ["—"] * 5 if st is None or rs is None else [f"{r['sharpe'] - rs['sharpe']:+.3f}", f"{r['ret_k'] - rs['ret_k']:+.1f}", f"{r['wr_t'] - rs['wr_t']:+.1f}", f"{r['expo'] / rs['expo']:.2f}",
                                                                   f"{st['vol'] / st0['vol']:.2f}"]
            else:
                row = {"perf": B11.perf, "lags": B11.lags}[kind](r)
            out.append([i] + row)
    return out


def family_kinds(fam):
    return ("perf", "lags", "tail", "wts", "diff") if fam == "GA" else ("perf", "lags", "tail", "wts", "ratio")


def blocks_of(by, ids, stats, names, fam):
    ref = G13.S3_FIXED if fam == "GA" else R48
    return [block(HEADS[k], point_rows(by, ids, stats, names, k, ref)) for k in family_kinds(fam)]


def family_blocks(by, ids, stats, fam):
    nodes = G13.family_nodes(fam)
    out = ["```\n" + "\n".join(f"{ids[n]}  {n}" for n in nodes) + "\n```", ""]
    names = ([G13.S3_FIXED] if fam == "GA" else []) + nodes
    for b in blocks_of(by, ids, stats, names, fam):
        out += [b, ""]
    return out[:-1]


def summary(by, stats):
    """Медианы по семействам против S3f (GA) и против точки открытия 48 (GB–GE, и все S4): точек, экс/ref, вол/ref, ΔШарп, Δдох. (кал.), Δприб, число точек с Шарпом не ниже ref."""
    rows = []
    for fam, ref in [("GA", G13.S3_FIXED)] + [(f, R48) for f in ("GB", "GC", "GD", "GE")] + [("S4", R48)]:
        x = []
        for f in ([fam] if fam != "S4" else ["GB", "GC", "GD", "GE"]):
            for n in G13.family_nodes(f):
                if n in by.index and n in stats and ref in stats and n != ref:
                    a, r0 = by.loc[n], by.loc[ref]
                    x.append((a["expo"] / r0["expo"], stats[n]["vol"] / stats[ref]["vol"], a["sharpe"] - r0["sharpe"], a["ret_k"] - r0["ret_k"], a["wr_t"] - r0["wr_t"]))
        if x:
            c = list(zip(*x))
            rows.append([fam, len(x), f"{med(c[0]):.2f}", f"{med(c[1]):.2f}", f"{med(c[2]):+.3f}", f"{med(c[3]):+.1f}", f"{med(c[4]):+.1f}", sum(v >= 0 for v in c[2])])
    return block(["сем.", "точек", "экс/R", "вол/R", "ΔШарп", "Δдох.", "Δприб", "Ш≥R"], rows)


if __name__ == "__main__":
    ids = make_ids()
    assert np.isclose(med([1.0, 2.0, 4.0]), 2.0) and block(["a"], [["b"]]).startswith("```") and len(set(ids.values())) == len(ids), "id не уникальны"
    print("OK")
