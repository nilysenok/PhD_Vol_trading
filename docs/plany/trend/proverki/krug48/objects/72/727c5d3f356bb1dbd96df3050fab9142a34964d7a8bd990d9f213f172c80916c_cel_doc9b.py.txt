"""Т-005, Л30: вспомогательные разделы CEL_KRUG9.md — строка точки (календарная шкала, `mera_k`, `K_k`), таблицы семейств с точкой без дивидендов рядом (вклад дивидендов), сводка по семействам, текст о выплатах.
Всё считается из реестра и файлов `cel/dividendy_krug9.json`, `cel/dolya_dnej_krug9.json`; ничего не печатается руками."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_grid9 as G9  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402

DIVJSON = R.CEL / "dividendy_krug9.json"
DAYSJSON = R.CEL / "dolya_dnej_krug9.json"
HEAD9 = ["точка", "круг", "Шарп", "дох. %/год (кал.)", "экспоз. %", "сделок/год (кал.)", "просадка %", "просадка портфеля %", "приб. дней % (wr_t)", "отст. Шарп %", "отст. дох. %",
         "отст. просадка %", "отст. приб. %", "мера_k %", "K_k %", "Шарп 2015–18 / 2019–21", "Шарп next", "дох. next %", "допуск"]


def lag_ret_k(r):
    t = M.TARGETS[r["strat"]]["ret"]
    return max(0.0, (t - r["ret_k"]) / t)


def row9(r):
    dp = r.get("dd_port")
    return [r["name"], int(r["krug"]), f"{r['sharpe']:.3f}", f"{r['ret_k']:.2f}", f"{r['expo']:.1f}", f"{r['tpy_k']:.1f}", f"{r['dd']:.1f}", "—" if pd.isna(dp) else f"{dp:.1f}", f"{r['wr_t']:.1f}",
            DOC.pct(r["lag_sharpe"]), DOC.pct(lag_ret_k(r)), DOC.pct(r["lag_dd"]), DOC.pct(r["lag_wr_t"]), DOC.pct(r["mera_k"]), DOC.pct(r["K_k"]), f"{r['sharpe_h1']:.3f} / {r['sharpe_h2']:.3f}",
            f"{r['sharpe_next']:.3f}", f"{r['ret_next']:.2f}", "да" if r["admitted"] else "нет"]


def vs_src(df, fam):
    """Для точек семейства (CA, CB, CC) с основой в реестре: [(имя, Δ Шарпа, Δ доходности (кал.), Δ mera_k к точке без дивидендов — той же точке кругов 4–8)]."""
    by, out = df.set_index("name", drop=False), []
    for n in G9.family_nodes(fam):
        b = by.loc[n, "base"]
        if n in by.index and b in by.index:
            out.append((n, by.loc[n, "sharpe"] - by.loc[b, "sharpe"], by.loc[n, "ret_k"] - by.loc[b, "ret_k"], by.loc[n, "mera_k"] - by.loc[b, "mera_k"]))
    return out


def family_rows(df, fam):
    """Строки таблицы CA, CB, CC: точка и рядом — та же точка без дивидендов (`основа: …`, из реестра)."""
    by, rows = df.set_index("name", drop=False), []
    for n in G9.family_nodes(fam):
        rows.append(row9(by.loc[n]))
        rows.append(["без дивидендов: " + row9(by.loc[by.loc[n, "base"]])[0]] + row9(by.loc[by.loc[n, "base"]])[1:])
    return rows


def contribution_table(df, fam):
    head = ["точка", "Шарп", "без див.", "Δ Шарпа", "дох. (кал.)", "без див.", "Δ дох. п.п.", "мера_k %", "без див. %"]
    by = df.set_index("name", drop=False)
    rows = []
    for n, ds, dr, dm in vs_src(df, fam):
        b = by.loc[by.loc[n, "base"]]
        rows.append([n, f"{by.loc[n, 'sharpe']:.3f}", f"{b['sharpe']:.3f}", f"{ds:+.3f}", f"{by.loc[n, 'ret_k']:.2f}", f"{b['ret_k']:.2f}", f"{dr:+.2f}", DOC.pct(by.loc[n, "mera_k"]), DOC.pct(b["mera_k"])])
    return DOC.table(head, rows)


def contribution_summary(df, fam):
    """Одна строка: медиана и границы прибавки Шарпа и доходности (кал.) против точки без дивидендов, число точек с прибавкой."""
    v = vs_src(df, fam)
    ds, dr = [x[1] for x in v], [x[2] for x in v]
    return (f"{fam}: точек {len(v)}; прибавка Шарпа — медиана {np.median(ds):+.3f} (от {min(ds):+.3f} до {max(ds):+.3f}), положительна у {sum(x > 0 for x in ds)}; прибавка доходности — медиана "
            f"{np.median(dr):+.2f} п.п. (от {min(dr):+.2f} до {max(dr):+.2f}), положительна у {sum(x > 0 for x in dr)}.")


def summary_table(df):
    """Сводка по семействам: узлов, допущено, мера_k ≤ 20 % / 50 %, лучшая мера_k, медиана Шарпа."""
    rows = []
    for fam, ru in G9.FAMILY_RU9.items():
        d = df[df["name"].isin(G9.family_nodes(fam))]
        b = d.sort_values(["mera_k", "num"]).iloc[0]
        rows.append([fam, ru, len(d), int(d["admitted"].sum()), int((d["mera_k"] <= 0.20).sum()), int((d["mera_k"] <= 0.50).sum()), f"{b['name']} ({DOC.pct(b['mera_k'])} %)", f"{d['sharpe'].median():.3f}"])
    return DOC.table(["сем.", "содержание", "точек", "допущено", "мера_k ≤ 20 %", "мера_k ≤ 50 %", "наименьшая мера_k", "медианный Шарп"], rows)


def cd_table(df):
    """CD: сделок в год (кал.), доля дней с позицией, Шарп, доходность."""
    sh = json.loads(DAYSJSON.read_text(encoding="utf-8")) if DAYSJSON.exists() else {}
    rows = [[n, f"{r['tpy_k']:.1f}", f"{100 * sh[n]:.1f}" if n in sh else "—", f"{r['sharpe']:.3f}", f"{r['ret_k']:.2f}", f"{r['expo']:.1f}", f"{r['sharpe_next']:.3f}"]
            for n in G9.family_nodes("CD") for r in [df.set_index("name").loc[n]]]
    return DOC.table(["точка", "сделок/год (кал.)", "доля дней с позицией %", "Шарп", "дох. %/год (кал.)", "экспоз. %", "Шарп next"], rows)


def dividend_text():
    """Выплаты 2015–2021 по 17 бумагам: сколько в своде (реестр ≤ 30.12.2021), сколько вошло и сколько отброшено, по годам (из `cel/dividendy_krug9.json`)."""
    if not DIVJSON.exists():
        return ["(выплаты: `cel/dividendy_krug9.json` ещё нет)"]
    j = json.loads(DIVJSON.read_text(encoding="utf-8"))
    s = j["stats"]
    out = [f"Свод `docs/issledovaniya/div_sverka_svod.csv`, строки с датой реестра ≤ 30.12.2021 (позже — не читались): {s['всего']} выплат; отброшено: `godna_korr` = 0 — {s['не годна (godna_korr = 0)']}, "
           f"вне календаря баров — {s['вне календаря баров']}, день отсечки вне ряда бумаги — {s['гэп вне ряда бумаги']}; **вошло {s['вошло']}** выплат (по 16 бумагам: у MTLR выплат в своде нет). "
           f"Для runA и runB (дата объявления подтверждена, `godna` = 1) годны {s['годна с датой объявления (godna = 1)']} из них.", "",
           DOC.table(["год реестра"] + [str(y) for y in j["by_year"]], [["выплат в своде"] + [v[0] for v in j["by_year"].values()], ["вошло"] + [v[1] for v in j["by_year"].values()]])]
    return out
