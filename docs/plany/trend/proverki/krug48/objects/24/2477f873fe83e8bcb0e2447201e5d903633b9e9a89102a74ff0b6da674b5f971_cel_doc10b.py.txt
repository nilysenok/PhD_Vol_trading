"""Т-005, Л32: вспомогательные разделы CEL_KRUG10.md — строка точки (метка круга 9), таблицы семейств с основой без дивидендов рядом, вклад дивидендов (Δ к основе), сравнение `dv` и `exd`
по одной основе (медианы по стратегиям), сводка по семействам, таблица пар DE. Всё считается из реестра; ничего не печатается руками."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_doc9b as DB  # noqa: E402
import cel_grid10 as G10  # noqa: E402

DAGGER = " †"                                      # точка круга 9: посчитана до исправления единиц VTBR, значения — из реестра как есть
HEAD10 = DB.HEAD9


def row10(r):
    """Строка точки: как в круге 9; у точки круга 9 к имени добавлен †."""
    x = DB.row9(r)
    x[0] += DAGGER if int(r["krug"]) == 9 else ""
    return x


def split_name(node):
    """(основа, правило) по имени узла `<основа>+dv|+exd`."""
    rule = node.rsplit("+", 1)[1]
    return node[:-len(rule) - 1], rule


def groups(nodes):
    """{основа: [правила]} в порядке первого вхождения основы."""
    out = {}
    for n in nodes:
        src, rule = split_name(n)
        out.setdefault(src, []).append(rule)
    return out


def family_rows(df, fam):
    """Строки таблицы семейства: основа без дивидендов (одна на основу), затем её узлы `dv`, `exd`."""
    by, rows = df.set_index("name", drop=False), []
    for src, rules in groups(G10.family_nodes(fam)).items():
        b = row10(by.loc[src])
        rows.append(["без дивидендов: " + b[0]] + b[1:])
        rows += [row10(by.loc[f"{src}+{r}"]) for r in sorted(rules, key=("dv", "exd").index)]
    return rows


def vs_base(df, nodes):
    """[(узел, правило, стратегия, Δ Шарпа, Δ доходности (кал.), Δ mera_k)] к основе без дивидендов (Δ = с дивидендами − без)."""
    by, out = df.set_index("name", drop=False), []
    for n in nodes:
        src, rule = split_name(n)
        a, b = by.loc[n], by.loc[src]
        out.append((n, rule, a["strat"], a["sharpe"] - b["sharpe"], a["ret_k"] - b["ret_k"], a["mera_k"] - b["mera_k"]))
    return out


def contribution_table(df, fam):
    head = ["точка", "Шарп", "без див.", "Δ Шарпа", "дох. (кал.)", "без див.", "Δ дох. п.п.", "мера_k %", "без див. %"]
    by, rows = df.set_index("name", drop=False), []
    for n, _, _, ds, dr, _ in vs_base(df, G10.family_nodes(fam)):
        a, b = by.loc[n], by.loc[split_name(n)[0]]
        rows.append([n + (DAGGER if int(a["krug"]) == 9 else ""), f"{a['sharpe']:.3f}", f"{b['sharpe']:.3f}", f"{ds:+.3f}", f"{a['ret_k']:.2f}", f"{b['ret_k']:.2f}", f"{dr:+.2f}",
                     DOC.pct(a["mera_k"]), DOC.pct(b["mera_k"])])
    return DOC.table(head, rows)


def med(xs):
    return float(np.median(xs)) if len(xs) else float("nan")


def rule_summary(df, nodes):
    """Строки сводки «стратегия × правило»: точек, допущено, медианы Δ Шарпа, Δ дох. (кал.), Δ mera_k к основе и число точек с прибавкой Шарпа."""
    by, rows = df.set_index("name", drop=False), []
    for strat in ("S3", "S4"):
        for rule in ("dv", "exd"):
            v = [x for x in vs_base(df, nodes) if x[1] == rule and x[2] == strat]
            if not v:
                continue
            adm = sum(bool(by.loc[x[0], "admitted"]) for x in v)
            rows.append([strat, rule, len(v), adm, f"{med([x[3] for x in v]):+.3f}", f"{med([x[4] for x in v]):+.2f}", f"{100 * med([x[5] for x in v]):+.1f}", sum(x[3] > 0 for x in v)])
    return DOC.table(["стратегия", "правило", "точек", "допущено", "медиана Δ Шарпа", "медиана Δ дох. п.п. (кал.)", "медиана Δ мера_k п.п.", "Δ Шарпа > 0"], rows)


def head_to_head(df, nodes):
    """{стратегия: [(основа, Шарп exd − Шарп dv, дох. exd − дох. dv, mera_k exd − mera_k dv)]} по основам, у которых в перечне есть оба правила."""
    by, g, out = df.set_index("name", drop=False), groups(nodes), {"S3": [], "S4": []}
    for src, rules in g.items():
        if {"dv", "exd"} <= set(rules):
            a, b = by.loc[f"{src}+exd"], by.loc[f"{src}+dv"]
            out[a["strat"]].append((src, a["sharpe"] - b["sharpe"], a["ret_k"] - b["ret_k"], a["mera_k"] - b["mera_k"]))
    return out


def head_to_head_text(df, nodes):
    """Строки: по каждой стратегии — число основ с обоими правилами, медианы разностей (exd − dv), у скольких основ exd лучше по Шарпу и по mera_k."""
    out = []
    for strat, v in head_to_head(df, nodes).items():
        if not v:
            continue
        out.append(f"{strat}: основ с обоими правилами {len(v)}; медиана (exd − dv): Шарп {med([x[1] for x in v]):+.3f}, дох. {med([x[2] for x in v]):+.2f} п.п. (кал.), мера_k {100 * med([x[3] for x in v]):+.1f} п.п.; "
                   f"exd выше по Шарпу у {sum(x[1] > 0 for x in v)} из {len(v)}, ниже по mera_k (лучше) у {sum(x[3] < 0 for x in v)} из {len(v)}.")
    return out


def summary_table(df):
    """Сводка по семействам: узлов, из них новых (круг 10), допущено среди новых, mera_k ≤ 20 % / 50 % среди новых, наименьшая mera_k среди новых, медианный Шарп новых."""
    rows = []
    for fam, ru in G10.FAMILY_RU10.items():
        d = df[(df["krug"] == 10) & (df["fam"] == fam)]
        b = d.sort_values(["mera_k", "num"]).iloc[0]
        rows.append([fam, ru, len(G10.family_nodes(fam)), len(d), int(d["admitted"].sum()), int((d["mera_k"] <= 0.20).sum()), int((d["mera_k"] <= 0.50).sum()),
                     f"{b['name']} ({DOC.pct(b['mera_k'])} %)", f"{d['sharpe'].median():.3f}"])
    return DOC.table(["сем.", "содержание", "узлов по перечню", "новых точек", "допущено", "мера_k ≤ 20 %", "мера_k ≤ 50 %", "наименьшая мера_k", "медианный Шарп"], rows)


def reason(r):
    """Почему точка не допущена (правило допуска `cel_metr.admitted`)."""
    out = []
    if not r["sharpe"] > 0:
        out.append(f"Шарп close {r['sharpe']:.3f} ≤ 0")
    if not r["sharpe_h1"] > 0:
        out.append(f"Шарп 2015–18 {r['sharpe_h1']:.3f} ≤ 0")
    if not r["sharpe_h2"] > 0:
        out.append(f"Шарп 2019–21 {r['sharpe_h2']:.3f} ≤ 0")
    if r["sharpe"] > 0 and r["sharpe_next"] < 0.5 * r["sharpe"]:
        out.append(f"Шарп next {r['sharpe_next']:.3f} < ½ от {r['sharpe']:.3f}")
    return "; ".join(out)


DE_HEAD = ["S4 точка", "Шарп", "дох. %/год (кал.)", "экспоз. %", "сделок/год (кал.)", "просадка %", "приб. дней % (wr_t)", "мера_k %", "K_k %", "Шарп next", "допуск", "пара"]


def de_row(r, status):
    return [r["name"] + (DAGGER if int(r["krug"]) == 9 else ""), f"{r['sharpe']:.3f}", f"{r['ret_k']:.2f}", f"{r['expo']:.1f}", f"{r['tpy_k']:.1f}", f"{r['dd']:.1f}", f"{r['wr_t']:.1f}",
            DOC.pct(r["mera_k"]), DOC.pct(r["K_k"]), f"{r['sharpe_next']:.3f}", "да" if r["admitted"] else "нет: " + reason(r), status]


def de_table(df, de):
    """Таблица семейства DE: каждая точка S4 перечня с каждым правилом; статус пары (кандидат / открыта / совпала / не допущена)."""
    by = df.set_index("name", drop=False)
    return DOC.table(DE_HEAD, [de_row(by.loc[x["s4"]], x["status"]) for x in de])
