"""Т-008, Л38: вспомогательные разделы CEL_KRUG12.md — блоки ``` шириной ≤ 60 знаков (`cel_doc11b.block`), перечень id → имя, таблицы кандидатов и семейств (точка и рядом та же точка без дивидендов),
экспозиция, веса и волатильность против `REF12`, медианы по семействам, Шарп и экспозиция по годам. Всё считается из реестра, `cel/vol_krug12.json` и сохранённых рядов; руками ничего не печатается."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_doc as DOC  # noqa: E402
import cel_doc11b as B11  # noqa: E402
import cel_grid12 as G12  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402

block, med = B11.block, B11.med
YEARS = DOC.YEARS
HEADS = {**B11.HEADS, "wts": ["id", "экс.%", "Σвес%", "макс%", "вол.%", "экс/R", "вол/R", "ΔШ"]}
RULES12 = [
    "- Движок: рынок круга 9 (`cel_run9.Bundle`, дневные бары из часовых 10…18), правила — `cel_sel12` (P12) и `cel_sel11` (FD); `dv`: сигнал и отбор — на сырых ценах, дивиденд × 0,87 зачисляется держателю "
    "на закрытии последнего дня с дивидендом. Плеча нет: сумма весов на любом баре не больше 1 от капитала стратегии (проверка-утверждение в счёте позиций).",
    "- Места и ранг: три места; ранг — моментум 63 сессии, пересмотр в первую сессию месяца по данным до прошлой сессии (как `lm63`). Пул замещения — первые M по рангу, у которых есть сигнал "
    "(длинное состояние с учётом фильтра `e`). `zr`: на каждом баре места получают первые три бумаги пула по рангу. `zs`: бумага держит место до собственного выхода; при пересмотре месяца бумага, "
    "выпавшая из первых M, место теряет. Без замещения (FB, FC, FE без `zr`) места — первые три по рангу, как у `lm63`.",
    "- Веса: `wNu` — 1/3 на место (свободное — в деньгах); `wS` — 1/k по k занятым местам (сумма 100 %, пока есть хоть одна); `wS50` — то же, не больше 50 % на бумагу. Пересчёт — на баре, где меняется состав; "
    "комиссия 0,05 % берётся с изменения позиции бумаги на уровне баров, в том числе при пересчёте весов и смене множителя фильтра.",
    "- `mfLe`: вход принимается, только если закрытие IMOEX последней завершённой сессии выше простой средней за L сессий; открытая позиция держится до выхода Supertrend. `mfLsF`: индекс ниже средней — вес "
    "каждой позиции × F (позиция не закрывается, входы разрешены с тем же множителем), выше — полный вес. `mfLe50`: вход при индексе ниже средней — с весом × 0,5; множитель закрепляется на входе и не "
    "доращивается до следующего входа.",
    "- Показатели: `wr_t`, `mera_k`, `K_k` — как в круге 11; «Σвес» — средняя сумма весов в дни с позицией, «макс» — наибольший вес одной бумаги за день (позиция дня — среднее по барам), оба — доли капитала; "
    "`вол` — годовая волатильность портфельного ряда (std дневной доходности после комиссии, среднее по 17 бумагам, ddof = 1, × √252, окно 2015–2021). «R» — точка сравнения "
    f"`{G12.REF12}` (открытие 48). Просадка по правилу у точек с весами `wS` считана на масштабе 17/3 (вес одной бумаги доходит до 100 % капитала), рядом — просадка портфеля.",
    "- Ворота этим кругом НЕ открывались; бары, индекс и дивиденды позже 30.12.2021 не читались. Ряды названных точек и их основ без дивидендов — `docs/plany/trend/cel/<имя>/daily.parquet`; ряды открытых точек, "
    "которых не было среди сохранённых, — `cel/otkr_razrabotka/<имя>/daily.parquet`.",
]


def make_ids(by):
    ids = {G12.S3_FIXED: "S3", G12.REF12: "R"}
    for fam in G12.FAMILY_RU12:
        for i, n in enumerate(G12.family_nodes(fam), 1):
            ids[n] = f"{fam}{i:02d}"
    return ids


def point_rows(by, ids, stats, names, kind):
    """Строки блока `kind`: точка и рядом та же точка без дивидендов (`<id>б`)."""
    out, ref, rs = [], stats.get(G12.REF12, {}), by.loc[G12.REF12] if G12.REF12 in by.index else None
    for n in names:
        for nm, i in ((n, ids[n]), (by.loc[n, "base"], ids[n] + "б")):
            if nm not in by.index:
                continue
            r, st = by.loc[nm], stats.get(nm)
            v = None if st is None else st["vol"]
            if kind == "tail":
                row = B11.tail(r, {nm: v} if v is not None else {}, ref.get("vol") if nm != G12.REF12 else None)
            elif kind == "wts":
                row = ["—"] * 7 if st is None else [f"{r['expo']:.1f}", f"{100 * st['wsum']:.1f}", f"{100 * st['wmax']:.1f}", f"{st['vol']:.1f}", f"{r['expo'] / rs['expo']:.2f}",
                                                    f"{st['vol'] / ref['vol']:.2f}", f"{r['sharpe'] - rs['sharpe']:+.3f}"]
            else:
                row = {"perf": B11.perf, "lags": B11.lags}[kind](r)
            out.append([i] + row)
    return out


def blocks4(by, ids, stats, names):
    return [block(HEADS[k], point_rows(by, ids, stats, names, k)) for k in ("perf", "lags", "tail", "wts")]


def family_blocks(by, ids, stats, fam):
    out = ["```\n" + "\n".join(f"{ids[n]}  {n}" for n in G12.family_nodes(fam)) + "\n```", ""]
    for b in blocks4(by, ids, stats, G12.family_nodes(fam)):
        out += [b, ""]
    return out[:-1]


def summary(by, stats):
    """Медианы по семействам против REF (точки с `dv`): отношение экспозиции и волатильности, Δ Шарпа, Δ доходности (кал.), Δ просадки (п.п., плюс — меньше), Δ доли прибыльных, число точек с Шарпом не ниже REF."""
    r0, s0, rows = by.loc[G12.REF12], stats[G12.REF12], []
    for fam in list(G12.FAMILY_RU12) + ["все"]:
        x = []
        for f in (G12.FAMILY_RU12 if fam == "все" else [fam]):
            for n in G12.family_nodes(f):
                if n in by.index and n in stats and n != G12.REF12:
                    a = by.loc[n]
                    x.append((a["expo"] / r0["expo"], stats[n]["vol"] / s0["vol"], a["sharpe"] - r0["sharpe"], a["ret_k"] - r0["ret_k"], abs(r0["dd"]) - abs(a["dd"]), a["wr_t"] - r0["wr_t"]))
        if x:
            c = list(zip(*x))
            rows.append([fam, len(x), f"{med(c[0]):.2f}", f"{med(c[1]):.2f}", f"{med(c[2]):+.3f}", f"{med(c[3]):+.1f}", f"{med(c[4]):+.1f}", f"{med(c[5]):+.1f}", sum(v >= 0 for v in c[2])])
    return block(["сем.", "точек", "экс/R", "вол/R", "ΔШарп", "Δдох.", "Δпрос", "Δприб", "Ш≥R"], rows)


def year_blocks(by, ids, names, root, path_of):
    """Шарп (`ш`) и экспозиция (`э`, %, как в таблице показателей) по годам 2015–2021 и за окно — по сохранённым рядам; точка, рядом основа без дивидендов."""
    kr, sh, ex = D.read_rate("razrabotka"), [], []
    for n in names:
        for nm, i in ((n, ids[n]), (by.loc[n, "base"], ids[n] + "б")):
            p = path_of(nm)
            if p is None or not p.exists():
                sh.append([i] + ["—"] * (len(YEARS) + 1))
                ex.append([i] + ["—"] * (len(YEARS) + 1))
                continue
            wc, _ = R.load_series(p)
            wins = [(f"{y}-01-01", f"{y}-12-31") for y in YEARS] + [R.WIN["full"]]
            sh.append([i] + [f"{M.sharpe(wc, M.rows_of(wc, *w), kr):.2f}" for w in wins])
            ex.append([i] + [f"{M.indicators(wc, M.rows_of(wc, *w), kr, D.TICKERS)['expo']:.0f}" for w in wins])
    head = ["id"] + [str(y)[2:] for y in YEARS] + ["15-21"]
    return ["Шарп по годам:", "", block(head, sh), "", "Экспозиция по годам, %:", "", block(head, ex)]


if __name__ == "__main__":
    assert np.isclose(med([1.0, 2.0, 4.0]), 2.0) and block(["a"], [["b"]]).startswith("```")
    print("OK")
