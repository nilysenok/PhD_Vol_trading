"""Т-009, Л42: вспомогательные разделы CEL_KRUG14.md — блоки ``` шириной ≤ 60 знаков (`cel_doc11b.block`), перечень id → имя, таблицы точек (точка и рядом та же точка без дивидендов), экспозиция, веса и
волатильность, отношения к точке открытия 64 (HA–HF), разность с S3f (HG), медианы по семействам, пауза (число отменённых входов по годам), Шарп и экспозиция по годам. Всё считается из реестра,
`cel/vol_krug14.json`, `cel/pauzy_krug14.json` и сохранённых рядов; руками ничего не печатается."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc12b as B12  # noqa: E402
import cel_doc11b as B11  # noqa: E402
import cel_doc13b as B13  # noqa: E402
import cel_grid14 as G14  # noqa: E402

block, med, year_blocks = B11.block, B11.med, B12.year_blocks
R64, R64C, S3F = G14.S4B, G14.S4C, G14.S3_FIXED
HEADS = {**B11.HEADS, "wts": ["id", "экс.%", "Σвес%", "макс%", "вол.%"], "ratio": ["id", "Ш/64", "Д/64", "Э/64", "вол/64"], "diff": B13.HEADS["diff"]}
RULES14 = [
    "- Движок: рынок круга 9 (`cel_run9.Bundle`, дневные бары из часовых 10…18), правила — `cel_sel14` (S4, P14), `cel_sel13` (S3, HG); `dv`: сигнал и отбор — на сырых ценах, дивиденд × 0,87 зачисляется держателю "
    "на закрытии последнего дня с дивидендом. Плеча нет: сумма весов на любом баре не больше 1 от капитала стратегии (проверка-утверждение в счёте позиций).",
    "- HA: `dmRaA` — ранг по доходности за R сессий (по данным до первой сессии месяца), бумага берётся, только если её доходность за A сессий выше накопленной ставки; непрошедшая не заменяется.",
    "- HB: `cdC` — после выхода с убытком (закрытие бара выхода ниже закрытия бара входа) новый вход в эту бумагу не раньше чем через C сессий от сессии выхода; по истечении паузы вход разрешён, если "
    "полоса всё ещё вверх; пауза — на состояние полосы до фильтра рынка. Число отменённых входов — бары, на которых полоса перевернулась вверх в паузе, по 17 бумагам и годам.",
    "- HC: `wiv63`, `wiv126` — веса трёх мест ∝ 1/σ (std, ddof = 1, дневных log-доходностей за 63 / 126 сессий по прошлую сессию), нормированы по трём бумагам ранга (сумма 1); место без прохождения условия или "
    "без сигнала — в деньгах; пересчёт в день пересмотра отбора.",
    "- HD: `uDN` — бумага длинная, если длинное состояние полосы B4x ЛИБО канала Дончиана H1 (N = M часовых баров; значение на последнем часовом баре блока H4); оба — под тем же фильтром рынка (`e`: каждый "
    "сигнал отдельно на своём входе; `e50`: вход по любому сигналу, при индексе ниже средней вес × 0,5).",
    "- HE: число мест n (вес 1/n), пересмотр отбора `wk` — в первую сессию недели, `bw` — раз в две недели (ключ — номер ISO-недели от 1970 // 2). HF: `mf{L}e{F}` — вход при индексе ниже средней SMA L с весом × F "
    "(множитель закрепляется на входе, доращивания нет).",
    "- HG: S3f (`S3-H1-N50-MN-L-f0+dm63a63top3wNu+dv`) с выходом по времени `nt{T}g{g}`: на последнем баре сессии, отстоящей от сессии входа на T сессий, закрытие не выше цены входа × (1 + g) → выход; новый вход — "
    "только по новому пробою.",
    "- Показатели: `wr_t`, `mera_k`, `K_k` — как в круге 13; «Σвес» — средняя сумма весов в дни с позицией, «макс» — наибольший вес одной бумаги за день; «вол» — годовая волатильность портфельного ряда "
    f"(std дневной доходности после комиссии, среднее по 17 бумагам, ddof = 1, × √252, окно 2015–2021). Ш/64, Д/64, Э/64, вол/64 — Шарп, доходность (кал.), экспозиция, волатильность точки к точке открытия 64 "
    f"(`{R64}`, id R64; R64c — та же с `mf100e`). Для HG — разности с S3f (`{S3F}`). Просадка по правилу — на масштабе 17/n, рядом просадка портфеля.",
    "- Ворота этим кругом НЕ открывались; бары, индекс и дивиденды позже 30.12.2021 не читались. Ряды названных точек и их основ без дивидендов — `docs/plany/trend/cel/<имя>/daily.parquet`; ряды открытых точек, "
    "которых не было среди сохранённых, — `cel/otkr_razrabotka/<имя>/daily.parquet`.",
]


def make_ids():
    ids = {}
    for fam in G14.FAMILY_RU14:
        for i, n in enumerate(G14.family_nodes(fam), 1):
            ids[n] = f"{fam}{i:02d}"
    ids.update({S3F: "S3", R64: "R64", R64C: "R64c"})
    return ids


def point_rows(by, ids, stats, names, kind, ref):
    """Строки блока `kind`: точка и рядом та же точка без дивидендов (`<id>б`). ref — точка сравнения (R64 для S4, S3f для HG)."""
    out, rs, st0 = [], by.loc[ref], stats.get(ref, {})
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
                row = ["—"] * 4 if st is None else [f"{r['sharpe'] / rs['sharpe']:.2f}", f"{r['ret_k'] / rs['ret_k']:.2f}", f"{r['expo'] / rs['expo']:.2f}", f"{st['vol'] / st0['vol']:.2f}"]
            elif kind == "diff":
                row = ["—"] * 5 if st is None else [f"{r['sharpe'] - rs['sharpe']:+.3f}", f"{r['ret_k'] - rs['ret_k']:+.1f}", f"{r['wr_t'] - rs['wr_t']:+.1f}", f"{r['expo'] / rs['expo']:.2f}",
                                                    f"{st['vol'] / st0['vol']:.2f}"]
            else:
                row = {"perf": B11.perf, "lags": B11.lags}[kind](r)
            out.append([i] + row)
    return out


def blocks_of(by, ids, stats, names, fam):
    ref, last = (S3F, "diff") if fam == "HG" else (R64, "ratio")
    return [block(HEADS[k], point_rows(by, ids, stats, names, k, ref)) for k in ("perf", "lags", "tail", "wts", last)]


def family_blocks(by, ids, stats, fam):
    nodes = G14.family_nodes(fam)
    out = ["```\n" + "\n".join(f"{ids[n]}  {n}" for n in nodes) + "\n```", ""]
    for b in blocks_of(by, ids, stats, ([S3F] if fam == "HG" else []) + nodes, fam):
        out += [b, ""]
    return out[:-1]


def summary(by, stats):
    """Медианы по семействам против R64 (HA–HF, и все S4) и S3f (HG): точек, экс/ref, вол/ref, ΔШарп, Δдох. (кал.), Δприб, число точек с Шарпом не ниже ref."""
    rows = []
    for fam, ref in [(f, R64) for f in ("HA", "HB", "HC", "HD", "HE", "HF")] + [("HG", S3F), ("S4", R64)]:
        x = []
        for f in ([fam] if fam != "S4" else ["HA", "HB", "HC", "HD", "HE", "HF"]):
            for n in G14.family_nodes(f):
                if n in by.index and n in stats and ref in stats and n != ref:
                    a, r0 = by.loc[n], by.loc[ref]
                    x.append((a["expo"] / r0["expo"], stats[n]["vol"] / stats[ref]["vol"], a["sharpe"] - r0["sharpe"], a["ret_k"] - r0["ret_k"], a["wr_t"] - r0["wr_t"]))
        if x:
            c = list(zip(*x))
            rows.append([fam, len(x), f"{med(c[0]):.2f}", f"{med(c[1]):.2f}", f"{med(c[2]):+.3f}", f"{med(c[3]):+.1f}", f"{med(c[4]):+.1f}", sum(v >= 0 for v in c[2])])
    return block(["сем.", "точек", "экс/R", "вол/R", "ΔШарп", "Δдох.", "Δприб", "Ш≥R"], rows)


def pause_block(ids, pauses):
    """Число входов, отменённых паузой, по годам 2015–2021 (сумма по 17 бумагам) для точек HB."""
    rows = [[ids[n]] + [pauses.get(n, {}).get(str(y), 0) for y in B12.YEARS] + [sum(pauses.get(n, {}).values())] for n in G14.family_nodes("HB")]
    return block(["id"] + [str(y)[2:] for y in B12.YEARS] + ["всего"], rows)


if __name__ == "__main__":
    ids = make_ids()
    assert np.isclose(med([1.0, 2.0, 4.0]), 2.0) and block(["a"], [["b"]]).startswith("```") and ids[R64] == "R64" and len(set(ids.values())) == len(ids)
    print("OK")
