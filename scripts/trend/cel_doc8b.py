"""Т-005, Л28: вспомогательные разделы CEL_KRUG8.md — таблицы семейств (узлы решётки: новые и посчитанные ранее, основа рядом), K_t по решётке семейства, сводка «лучше или хуже основы».
Всё считается из реестра; ничего не печатается руками."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_doc6 as DOC6  # noqa: E402
import cel_grid8 as G8  # noqa: E402


def lattice_kt(df, fam):
    """{имя узла решётки семейства: K_t решётки} — среднее mera_t по узлу и его соседям в решётке семейства (у новых точек равно K_t реестра); узлы без строки в реестре пропускаются."""
    mera = dict(zip(df["name"], df["mera_t"]))
    return {n: float(np.mean([mera[n]] + [mera[x] for x in G8.fam_neighbours(fam, n)])) for n in G8.family_nodes(fam) if n in mera}


def family_rows(df, fam):
    """Строки таблицы семейства: узлы решётки в порядке перечня; перед узлом, основа которого не узел семейства и ещё не показана, — строка «основа: …»; последний столбец — K_t решётки."""
    allp, by, kt = G8.all_by_name8(), df.set_index("name", drop=False), lattice_kt(df, fam)
    nodes, seen, rows = G8.family_nodes(fam), set(), []
    for n in nodes:
        b = getattr(allp[n], "base", "")
        if b and b not in nodes and b not in seen and b in by.index:
            seen.add(b)
            r = DOC6.row6(by.loc[b])
            rows.append(["основа: " + r[0]] + r[1:] + ["—"])
        rows.append(DOC6.row6(by.loc[n]) + [DOC.pct(kt[n])])
    return rows


def vs_base(df, fam):
    """Для НОВЫХ точек семейства с основой в реестре: [(имя, Δ Шарпа, Δ доходности, Δ mera_t к основе)]; основа — `base` точки (BA — без отбора; BD, BF — та же основа с тем же отбором либо без;
    BB, BE — отбор 63 при том же N; BC — S·hl2 при том же N)."""
    allp, by = G8.all_by_name8(), df.set_index("name", drop=False)
    out = []
    for n in G8.family_nodes(fam):
        b = getattr(allp[n], "base", "")
        if b and b != n and b in by.index and n in by.index and by.loc[n, "krug"] == 8:
            out.append((n, by.loc[n, "sharpe"] - by.loc[b, "sharpe"], by.loc[n, "ret"] - by.loc[b, "ret"], by.loc[n, "mera_t"] - by.loc[b, "mera_t"]))
    return out


def family_summary(df, fam):
    """Одна строка: узлов в реестре, допущено, мера_t ≤ 10 / 20 / 50 %, лучшая по мере_t; и сколько узлов лучше основы по Шарпу и по мере_t."""
    d = df[df["name"].isin(G8.family_nodes(fam))]
    b = d.sort_values(["mera_t", "num"]).iloc[0]
    vb = vs_base(df, fam)
    return (f"Вывод по разработке: узлов {len(d)}, допущено {int(d['admitted'].sum())}; мера_t ≤ 10 % у {int((d['mera_t'] <= 0.10).sum())}, ≤ 20 % у {int((d['mera_t'] <= 0.20).sum())}, "
            f"≤ 50 % у {int((d['mera_t'] <= 0.50).sum())}; наименьшая мера_t — {b['name']} ({DOC.pct(b['mera_t'])} %, Шарп {b['sharpe']:.3f}); лучше основы по Шарпу {sum(x[1] > 0 for x in vb)} "
            f"из {len(vb)}, по мере_t {sum(x[3] < 0 for x in vb)} из {len(vb)}.")


def summary_text(df):
    """Сводная таблица семейств: узлов, новых, допущено, мера_t ≤ 20 %, лучше основы (число из сравнимых), медианные Δ к основе."""
    rows = []
    for fam, ru in G8.FAMILY_RU8.items():
        d = df[df["name"].isin(G8.family_nodes(fam))]
        vb = vs_base(df, fam)
        med = lambda i: f"{np.median([x[i] for x in vb]):+.3f}" if vb else "—"  # noqa: E731
        rows.append([fam, ru, len(d), int((d["krug"] == 8).sum()), int(d["admitted"].sum()), int((d["mera_t"] <= 0.20).sum()), f"{sum(x[1] > 0 for x in vb)} из {len(vb)}",
                     f"{sum(x[3] < 0 for x in vb)} из {len(vb)}", med(1), med(2), med(3)])
    head = ["сем.", "содержание", "узлов", "новых", "допущено", "мера_t ≤ 20 %", "Шарп выше основы", "мера_t ниже основы", "мед. Δ Шарпа", "мед. Δ доходности п.п.", "мед. Δ мера_t (доля)"]
    return ["## Сводка по семействам: лучше или хуже основы", "", DOC.table(head, rows), "",
            "Основа — точка из столбца `base` реестра (BA, BD (без отбора), BF — основа без отбора либо та же основа с отбором; BB, BE — отбор 63 при том же N; BC — S·hl2 при том же N). "
            "Узлы, посчитанные ранее, входят в сводку (они стоят в решётках).", ""]
