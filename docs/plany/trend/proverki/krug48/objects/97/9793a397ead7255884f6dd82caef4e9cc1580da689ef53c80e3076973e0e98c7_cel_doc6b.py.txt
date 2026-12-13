"""Т-004, Л24: вспомогательные разделы CEL_KRUG6.md — сводка семейств, карта «параметры × мера_t» (S4 и S3 под отбором: есть ли плато), доли отбора бумаг названных точек, таблица исправления доли
прибыльных дней для точек кругов 1–5 (`wr_t` против `wr`). Всё считается из реестра и `cel/vybor_krug6.json`; ничего не печатается руками."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_doc as DOC  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_grid6 as G6  # noqa: E402

REF = {"S4": ("S4", "H4", 40, 3, "f0"), "S3": ("S3", "H1", 50, 1, "f0")}       # опорные точки круга 4 под тем же отбором (63 сессии, то же N)
EPS = 1e-7        # реестр хранит числа с 10 значащими цифрами: разности меньше 1e-7 (доли) — шум округления, не изменение


def pct(x):
    return f"{100 * x:.1f}"


def ref_name(strat, n):
    return G4.m_name(REF[strat], 63, n)


def family_summary(df, fam):
    """Одна строка: число точек, допущено, мера_t ≤ 10 / 20 / 50 %, лучшая по мере_t, сколько лучше опорной точки круга 4 (та же стратегия и то же N, mera_t строго ниже)."""
    d = df[(df["krug"] == 6) & (df["fam"] == fam)]
    mt = dict(zip(df["name"], df["mera_t"]))
    allp = G6.all_by_name6()
    better = sum(r.mera_t < mt[ref_name(r.strat, allp[r.name].o("top"))] - EPS for r in d.itertuples())
    b = d.sort_values(["mera_t", "num"]).iloc[0]
    return (f"Вывод по разработке: точек {len(d)}, допущено {int(d['admitted'].sum())}; мера_t ≤ 10 % у {int((d['mera_t'] <= 0.10).sum())}, ≤ 20 % у {int((d['mera_t'] <= 0.20).sum())}, "
            f"≤ 50 % у {int((d['mera_t'] <= 0.50).sum())}; лучше опорной точки круга 4 (S3 H1 N50 M=N, S4 H4 p40 m3, то же N бумаг) по мере_t — {better} из {len(d)}; "
            f"наименьшая мера_t — {b['name']} ({pct(b['mera_t'])} %, Шарп {b['sharpe']:.3f}).")


def cell(df_by, name):
    r = df_by.get(name)
    if r is None:
        return "—"
    return f"{pct(r['mera_t'])} ({r['sharpe']:.2f})" + ("*" if G6.is_inner(name) else "") + ("" if name not in G6.EXISTING4 else "°")


def plateau_line(label, cells):
    """cells — [(индекс по числовой оси, ключ линии, mera_t)]; для каждой линии: лучшая клетка, клеток в пределах +5 п.п. от лучшей, на краю оси или внутри."""
    best = min(cells, key=lambda c: c[2])
    near = sum(1 for c in cells if c[2] <= best[2] + 0.05)
    edge = best[0] in (0, max(c[0] for c in cells))
    return f"| {label} | {pct(best[2])} | {near} из {len(cells)} | {'на краю оси' if edge else 'внутри оси'} |"


def maps_text(df):
    """Карта «параметры × мера_t (Шарп)»: S4 — p × m при каждом N бумаг; S3 — N канала × тип M при каждом N бумаг; AC — по своим осям. `*` — внутренняя точка круга 6, `°` — узел круга 4."""
    by = {r["name"]: r for _, r in df.iterrows()}
    out = ["## Карта «параметры × мера_t %» (в скобках Шарп разработки): есть ли плато", "",
           "`*` — внутренняя точка круга 6, `°` — узел круга 4 (в круг 6 не входит). Мера_t — с исправленной долей прибыльных дней.", ""]
    lines = []
    for tf, (ps, ms) in G6.S4_AXES.items():
        for n in G6.NS6:
            rows = [[f"p={p}"] + [cell(by, G4.m_name(("S4", tf, p, m, "f0"), 63, n)) for m in ms] for p in ps]
            out += [f"S4 {tf}, N бумаг = {n}:", "", DOC.table(["p \\ m"] + [f"m={m}" for m in ms], rows), ""]
            for i, p in enumerate(ps):
                lines.append(plateau_line(f"S4 {tf}, N={n}, p={p} (по m)", [(j, m, by[G4.m_name(("S4", tf, p, m, 'f0'), 63, n)]["mera_t"]) for j, m in enumerate(ms)]))
            for j, m in enumerate(ms):
                lines.append(plateau_line(f"S4 {tf}, N={n}, m={m} (по p)", [(i, p, by[G4.m_name(("S4", tf, p, m, 'f0'), 63, n)]["mera_t"]) for i, p in enumerate(ps)]))
    for tf, ns in G6.S3_AXES.items():
        for n in G6.NS6:
            rows = [[f"N={a}"] + [cell(by, G4.m_name(("S3", tf, a, b, "f0"), 63, n)) for b in (1, 2)] for a in ns]
            out += [f"S3 {tf}, N бумаг = {n}:", "", DOC.table(["N канала \\ выход M", "M = N", "M = N/2"], rows), ""]
            for b in (1, 2):
                lines.append(plateau_line(f"S3 {tf}, N={n}, M={'N' if b == 1 else 'N/2'} (по N канала)", [(i, a, by[G4.m_name(("S3", tf, a, b, 'f0'), 63, n)]["mera_t"]) for i, a in enumerate(ns)]))
    out += ["AC, S4 (F p10; строки m, столбцы N бумаг):", "", DOC.table(["m \\ N бумаг"] + [str(n) for n in G6.NS6], [[f"m={m}"] + [cell(by, f"S4-F-p10-m{m}-L-f0+lm63top{n}wNu") for n in G6.NS6] for m in G6.F_S4_M]), ""]
    rows = [[f"N={a}, M={'N' if b == 1 else 'N/2'}"] + [cell(by, f"S3-F-N{a}-M{'N' if b == 1 else 'N2'}-L-f0+lm63top{n}wNu") for n in G6.NS6] for a in G6.F_S3_N for b in (1, 2)]
    out += ["AC, S3 (F; строки N канала и выход M, столбцы N бумаг):", "", DOC.table(["канал \\ N бумаг"] + [str(n) for n in G6.NS6], rows), ""]
    out += ["Линии решётки (одна ось меняется, остальные фиксированы): лучшая клетка, сколько клеток линии в пределах +5 п.п. мера_t от лучшей, где лучшая — на краю оси или внутри:", "",
            "| линия | лучшая мера_t % | клеток в пределах +5 п.п. | положение лучшей |", "|---|---|---|---|", *lines, ""]
    return out


def shares_text(names, vybor):
    """Доли периодов отбора (месяцев окна 2015–2021), в которых бумага торгуется, %: названные точки с отбором круга 4–6."""
    rows = [[n, v["periods"]] + [f"{100 * v['share'].get(t, 0.0):.0f}" for t in D.TICKERS] for n in names if (v := vybor.get(n))]
    if not rows:
        return []
    return ["## Частота отбора бумаг названными точками, % месяцев окна оценки (отбор пересматривается в первую сессию месяца)", "", DOC.table(["точка", "месяцев"] + D.TICKERS, rows), ""]


def selection_rows(df):
    """Булев вектор по строкам df: у точки есть отбор бумаг (топ-N или «прибыльные»)."""
    allp = G6.all_by_name6()
    return [isinstance(allp[n], G2.P2) and bool(allp[n].o("top") or allp[n].o("prof")) for n in df["name"]]


def wrt_text(df):
    """Исправление доли прибыльных дней у точек кругов 1–5 (строки реестра до круга 6): сколько точек изменили меру и K, наибольшее изменение; проверка wr_t = wr у точек без отбора."""
    d = df[df["krug"].fillna(1).astype(int) <= 5].copy()
    d["sel"] = selection_rows(d)
    d["ch_wr"], d["ch_m"], d["ch_k"] = (d["wr_t"] - d["wr"]).abs() > EPS, (d["mera_t"] - d["mera"]).abs() > EPS, (d["K_t"] - d["K"]).abs() > EPS
    rows = []
    for k, g in list(d.groupby(d["krug"].fillna(1).astype(int))) + [("все", d)]:
        rows.append([k, len(g), int(g["ch_wr"].sum()), int(g["ch_m"].sum()), int(g["ch_k"].sum()), f"{100 * (g['mera_t'] - g['mera']).abs().max():.1f}", f"{100 * (g['K_t'] - g['K']).abs().max():.1f}"])
    out = ["## Исправление доли прибыльных дней (wr_t) для точек кругов 1–5", "",
           "Определение (карточка, «Уточнения 4»): доля прибыльных дней — среднее по бумагам, у которых в окне оценки были дни в позиции. Прежние столбцы реестра не менялись; новые — `wr_t`, `lag_wr_t`, "
           "`mera_t`, `K_t` (те же соседи). Изменения (мера и K — в процентных пунктах, наибольшее по модулю):", "",
           DOC.table(["круг", "точек", "wr_t ≠ wr", "мера изменилась", "K изменился", "наибольшее изм. меры, п.п.", "наибольшее изм. K, п.п."], rows), ""]
    top = d.assign(dm=(d["mera_t"] - d["mera"]).abs()).sort_values(["dm", "num"], ascending=[False, True]).head(5)
    out += ["Наибольшие изменения меры:", "", DOC.table(["точка", "круг", "приб. дней % прежн. → wr_t", "мера % прежн. → мера_t", "K % прежн. → K_t"],
                                                       [[r["name"], int(r["krug"]), f"{r['wr']:.1f} → {r['wr_t']:.1f}", f"{pct(r['mera'])} → {pct(r['mera_t'])}", f"{pct(r['K'])} → {pct(r['K_t'])}"] for _, r in top.iterrows()]), ""]
    ns = d[~d["sel"]]
    diff = ns[ns["ch_wr"]]
    out += [f"Проверка: у точек без отбора бумаг ({len(ns)} из {len(d)}) wr_t = wr у {len(ns) - len(diff)}; различаются {len(diff)}" +
            (" (у них хотя бы одна бумага ни разу не бывала в позиции в окне оценки: " + ", ".join(f"{r['name']} {r['wr']:.1f} → {r['wr_t']:.1f}" for _, r in diff.head(12).iterrows()) +
             (" …" if len(diff) > 12 else "") + ")." if len(diff) else "."), ""]
    return out
