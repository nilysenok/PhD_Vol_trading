"""Т-007, Л34: вспомогательные разделы CEL_KRUG11.md — блоки ``` шириной ≤ 60 знаков, перечень id → имя, таблицы кандидатов и семейств (точка и рядом та же точка без дивидендов), волатильность, Шарп по годам.
Всё считается из реестра, `cel/vol_krug11.json` и сохранённых рядов; ничего не печатается руками."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_doc10b as D10B  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run11 as R11  # noqa: E402

WIDTH = 60
RULES11 = [
    "- Движок: рынок круга 9 (`cel_run9.Bundle`, дневные бары из часовых 10…18), правила — `cel_sel11`; `dv`: сигнал и отбор — на сырых ценах, дивиденд × 0,87 зачисляется держателю на закрытии последнего дня с "
    "дивидендом (общий способ круга 10); точки EB с равными весами и N = 5, 7, 8 — точки круга 8 с `dv` (`cel_grid10.div_point`). Плеча нет: сумма весов не больше 1 от капитала стратегии.",
    "- `mfL`: прежний фильтр `mkt` круга 1 (`cel_run2.filter_flag`): закрытие IMOEX последней завершённой сессии против простой средней за L сессий по ту же сессию. Режим `h` совпадает с прежним кодом "
    "(`состояние × (флаг > 0)`); режим `e` — флаг смотрится только на баре входа стратегии, открытая позиция держится до выхода стратегии.",
    "- `wiv63`, `wiv126`: вес ∝ 1/σ, σ — стандартное отклонение (ddof = 1) дневных логарифмических доходностей закрытия за 63 (126) сессии по прошлую сессию; сумма весов по отбору (без отбора — по бумагам с σ) "
    "равна 1; пересчёт в первую сессию месяца вместе с отбором; позиция = состояние × 17 × вес («среднее по 17»), для просадки единичной позиции масштаб = 17/N (без отбора 1).",
    "- `st2`: старшая полоса — Supertrend старшего таймфрейма (D или H4), на баре младшего берётся последний старший бар, закрывшийся не позже его закрытия; выход `a` — любая полоса повернула вниз, `b` — только младшая.",
    "- `ntT_g`: одна проверка — на последнем баре сессии, отстоящей от сессии входа на T сессий, закрытие не выше цены входа × (1 + g) → выход на этом закрытии; новый вход — только по новому перевороту вверх.",
    "- Названо до счёта: основа сравнения волатильности — та же нижняя полоса, то же число бумаг, равные веса, `dv`; K_k у точек без соседей = мера точки; годовая волатильность — std дневной доходности портфеля "
    "после комиссии (среднее по 17 бумагам, ddof = 1) × √252, окно 2015–2021, `cel/vol_krug11.json`.",
    "- Ворота этим кругом НЕ открывались; бары, индекс и дивиденды позже 30.12.2021 не читались. Ряды названных точек и их основ без дивидендов — `docs/plany/trend/cel/<имя>/daily.parquet`.",
]


def block(head, rows):
    """Блок ```: колонки выровнены, ширина строки ≤ 60 (иначе ошибка)."""
    rows = [[str(x) for x in r] for r in rows]
    w = [max(len(str(h)), *(len(r[i]) for r in rows)) if rows else len(str(h)) for i, h in enumerate(head)]
    line = lambda r: "  ".join(str(x).ljust(w[i]) if i == 0 else str(x).rjust(w[i]) for i, x in enumerate(r))  # noqa: E731
    text = [line(head)] + [line(r) for r in rows]
    if max(len(t) for t in text) > WIDTH:
        raise ValueError(f"таблица шире {WIDTH} знаков: {max(len(t) for t in text)}")
    return "```\n" + "\n".join(text) + "\n```"


def make_ids(by):
    """{имя: id} узлов семейств по порядку перечня (`EA01`…), закреплённая S3 — `S3`."""
    ids = {G11.S3_FIXED: "S3"}
    for fam in G11.FAMILY_RU11:
        for i, n in enumerate(G11.family_nodes(fam), 1):
            ids[n] = f"{fam}{i:02d}"
    return ids


def legend(ids, names):
    lines = [f"{ids[n]}  {n}" for n in names]
    over = [x for x in lines if len(x) > WIDTH]
    if over:
        raise ValueError(f"имя длиннее блока: {over[0]}")
    return "```\n" + "\n".join(lines) + "\n```"


def perf(r):
    return [f"{r['sharpe']:.3f}", f"{r['ret_k']:.1f}", f"{r['expo']:.1f}", f"{r['tpy_k']:.1f}", f"{r['dd']:.1f}", f"{r['wr_t']:.1f}"]


def lags(r):
    dp, t = r.get("dd_port"), M.TARGETS[r["strat"]]["ret"]
    return ["—" if pd.isna(dp) else f"{dp:.1f}", DOC.pct(r["lag_sharpe"]), DOC.pct(max(0.0, (t - r["ret_k"]) / t)), DOC.pct(r["lag_dd"]), DOC.pct(r["lag_wr_t"]),
            DOC.pct(r["mera_k"]), DOC.pct(r["K_k"])]


def tail(r, vol, ref):
    v = vol.get(r["name"])
    return [f"{r['sharpe_h1']:.2f}", f"{r['sharpe_h2']:.2f}", f"{r['sharpe_next']:.3f}", "да" if r["admitted"] else "нет", "—" if v is None else f"{v:.1f}",
            "—" if v is None or not ref else f"{v / ref:.2f}"]


HEADS = {"perf": ["id", "Шарп", "дох.%", "экс.%", "сд/г", "прос.%", "приб.%"], "lags": ["id", "ддпорт", "отШ%", "отД%", "отП%", "отПр%", "мера%", "K%"],
         "tail": ["id", "Ш15-18", "Ш19-21", "Шnext", "доп", "вол.%", "вол/осн"]}


def point_rows(by, ids, vol, names, kind):
    """Строки блока `kind`: точка и рядом та же точка без дивидендов (`<id>б`)."""
    out, allp = [], G11.all_by_name11()
    for n in names:
        for nm, i in ((n, ids[n]), (by.loc[n, "base"], ids[n] + "б")):
            if nm not in by.index:
                continue
            r = by.loc[nm]
            rn = R11.ref_name(allp[n])
            ref = vol.get(rn) if nm == n and rn != n else None            # точка, совпавшая со своей основой сравнения (EB, N с равными весами), отношения не имеет
            out.append([i] + (tail(r, vol, ref) if kind == "tail" else {"perf": perf, "lags": lags}[kind](r)))
    return out


def blocks3(by, ids, vol, names):
    return [block(HEADS[k], point_rows(by, ids, vol, names, k)) for k in ("perf", "lags", "tail")]


def cand_blocks(by, ids, vol, s3, nm):
    out = ["Шесть показателей, отставания от цели, половины, next, допуск и волатильность (`вол/осн` — к основе сравнения):", ""]
    for b in blocks3(by, ids, vol, [s3] + list(nm.values())):
        out += [b, ""]
    out += ["Роли: " + "; ".join(f"{role} — {ids[n]}" for role, n in nm.items()) + ".", ""]
    return out


def not_admitted(by, ids, df):
    """Строки о лучших по K_k недопущенных точках семейств (если они лучше допущенных): id, K_k, причина."""
    out, d = [], df[(df["krug"] == 11) & df["fam"].isin(G11.FAMILY_RU11)]
    for fam in G11.FAMILY_RU11:
        x = d[d["fam"] == fam].sort_values(["K_k", "num"])
        if len(x) and not x.iloc[0]["admitted"]:
            r = x.iloc[0]
            out.append(f"- {fam}: лучшая по K_k точка {ids.get(r['name'], r['name'])} ({DOC.pct(r['K_k'])} %) не допущена: {D10B.reason(r)}.")
    return out


def family_blocks(by, ids, vol, fam):
    out = ["```\n" + "\n".join(f"{ids[n]}  {n}" for n in G11.family_nodes(fam)) + "\n```", ""]
    for b in blocks3(by, ids, vol, G11.family_nodes(fam)):
        out += [b, ""]
    return out[:-1]


def med(x):
    return float(np.median(x)) if len(x) else float("nan")


def vol_summary(by, vol):
    """Медианы по семействам: волатильность точки / основы, Δ Шарпа, Δ доходности (кал.), Δ просадки (п.п., плюс — меньше просадка), Δ доли прибыльных дней к основе сравнения."""
    allp, rows, allr = G11.all_by_name11(), [], []
    for fam in list(G11.FAMILY_RU11) + ["все"]:
        x = []
        for f in (G11.FAMILY_RU11 if fam == "все" else [fam]):
            for n in G11.family_nodes(f):
                ref = R11.ref_name(allp[n])
                if ref != n and n in vol and ref in vol and n in by.index and ref in by.index:
                    a, b = by.loc[n], by.loc[ref]
                    x.append((vol[n] / vol[ref], a["sharpe"] - b["sharpe"], a["ret_k"] - b["ret_k"], abs(b["dd"]) - abs(a["dd"]), a["wr_t"] - b["wr_t"]))
        if x:
            c = list(zip(*x))
            rows.append([fam, len(x), f"{med(c[0]):.2f}", sum(v < 1 for v in c[0]), f"{med(c[1]):+.3f}", f"{med(c[2]):+.1f}", f"{med(c[3]):+.1f}", f"{med(c[4]):+.1f}"])
    return ["Основа — та же нижняя полоса, то же число бумаг, равные веса, `dv`. «вол<1» — число точек с волатильностью ниже основы; Δ просадки: плюс — просадка меньше.", "",
            block(["сем.", "точек", "вол/осн", "вол<1", "ΔШарп", "Δдох.", "Δпрос", "Δприб"], rows)]


def year_blocks(by, ids, names, root):
    rows = []
    for n in names:
        for nm, i in ((n, ids[n]), (by.loc[n, "base"], ids[n] + "б")):
            ok = (root / nm / "daily.parquet").exists()
            rows.append([i] + ([f"{v:.2f}" for v in DOC.by_year(nm, root)] if ok else ["—"] * (len(DOC.YEARS) + 1)))
    return [block(["id"] + [str(y)[2:] for y in DOC.YEARS] + ["15-21"], rows)]
