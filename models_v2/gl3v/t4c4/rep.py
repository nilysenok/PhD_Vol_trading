"""Р4-T4C4b: отчёт `C4_DEV.md` (счёт dev цикла 4, шкала О), таблицы `C4_R1.csv`, `C4_DEV*.csv` и отчёт full `C4_FULL.md` (см. `frep.py`) из сохранённых единиц
`T4C4H<h>.unit_h<h>_O.pkl` и рядов full (только чтение).

  python3 -W ignore -m models_v2.gl3v.t4c4.rep --write   пишет (только новые файлы; иное содержимое — отказ)
  python3 -W ignore -m models_v2.gl3v.t4c4.rep --check   пересобирает и сверяет с файлами, ничего не пишет

N программы — на день регистрации (последняя из пар `T4C4*` реестра), не из живого реестра (класс № 178/215). Числа — исследовательские (шкала О; SBER — потолок).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c2 import chan
from models_v2.gl3v.t4c4 import frep, fullser, ladder, reg, tabs

DOC = chan.ROOT / "docs/otchety/gl3v/T4/C4"
ROW_COLS = ["h", "slot", "name", "role", "m17_base", "m17_alt", "adv", "adv_d1", "years_better", "year_worst", "tickers_better", "p_dm", "a", "b", "c", "d", "e42", "f_ctl",
            "base_pass", "pass", "accepted", "reason"]
DEV_SERIES = ("H", "X", "L", "B0", "BD", "F", "C1k")


def ladder_table(u: dict) -> pd.DataFrame:
    return pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list, np.ndarray))} for r in u["rows"]])[ROW_COLS]


def dev_tables(h: int, u: dict) -> dict:
    ser = {k: np.asarray(u["series"][k]) for k in DEV_SERIES if k in u["series"]}
    t = tabs.tables(u["key"], ser, "dev")
    bad = {k: abs(t["m17"][k] - u["scores"][k]["m17"]) for k in ser if abs(t["m17"][k] - u["scores"][k]["m17"]) > 1e-9}
    if bad:
        raise RuntimeError(f"h{h}: М17 отчёта не совпал с единицей счёта: {bad}")
    t.update(h=h, u=u, names=list(ser), cmp=tabs.compare(t, h), main=tabs.main_table(t, h, list(ser)), lad=ladder_table(u))
    return t


def md_h(t: dict, n_prog: int) -> list:  # xtask: длинная — линейная сборка текста отчёта из таблиц
    h, u, m = t["h"], t["u"], t["m17"]
    lad = t["lad"]
    nm = lambda k: tabs.model_name(h, k)  # noqa: E731
    cand = lad[lad["role"] == "cand"]
    best = cand.sort_values("adv", ascending=False).iloc[0]
    only_g = ", ".join(cand[cand["a"] & cand["b"] & cand["c"] & cand["e42"] & ~cand["d"]]["name"]) or "таких нет"
    new = [n for n in u["chain"] if n not in ladder.BASE_CHAIN[h]]
    only_ctl = ", ".join(cand[cand["a"] & cand["b"] & cand["c"] & cand["d"] & cand["e42"] & ~cand["f_ctl"]]["name"]) or "таких нет"
    who = "гибрид h1 = D1 (принята в C2) над B0 = L" if h == 1 else f"гибрид h{h} = резерв B0 = {nm(u['b0'])} (толкование (47))"
    head = (f"**Итог.** Новых ступеней цикла 4 не принято: {who}; "
            f"М17 dev шкалы О {m['F']:.4f}. Ни одна ступень и ни один допустимый контроль не прошли R1 как принятые; ступени, у которых не выполнено только условие (г) (DM p < 0,10): {only_g}; ступени, прошедшие (а)–(д), но не контроль (е) (перемешанный вход даёт не меньший выигрыш): {only_ctl}. "
            "Порог p = 0,10 и R1 не менялись." if not new else f"**Итог.** Принята цепочка {'+'.join(u['chain'])} над B0 = {u['b0']}: М17 dev {m['F']:.4f} против {m['B0']:.4f}.")
    ctl = "к2 не считается: в цепочке нет E4, E5 и D1" if u["c2"] is None else f"к2 p = {u['c2']['p']:.3f} ({u['c2']['n_le']} из 19 не хуже F)"
    abl = "нет принятых ступеней" if not u["abl"] else "; ".join(f"без {a['dropped']} {a['delta_pct']:+.2f} %" for a in u["abl"])
    return [f"## h = {h}", "", head,
            f"Лучшее преимущество к базе слота: {best['name']} {100 * best['adv']:+.2f} % (p DM {best['p_dm']:.3f}). Цель {tabs.GOAL[h]:.3f} — ориентир на шкале О, решение по цели — только full (`C4_FULL.md`); "
            f"F dev {100 * (m['F'] / tabs.GOAL[h] - 1):+.2f} % к цели. N программы на день регистрации: {n_prog}.", "",
            f"### {h}.1 Каналы (шкала О, М17 dev; наиболее точные версии по (57), (59))",
            f"B0 = {u['b0']} (минимум М17 dev): " + ", ".join(f"{nm(k)} {v:.4f}" for k, v in u["m17_channels"].items())
            + f"; выбор по D1 {'расходится' if u['b0_d1_differs'] else 'совпадает'}. Кадр: {u['n_rows']} строк, даты и t⁺ ≤ 2021-12-31; строк без `lr`: {u['n_nan_lr']}, без `ls`: {u['n_nan_ls']}.", "",
            f"### {h}.2 Правило R1 по М17 dev (adv — преимущество к базе слота, доля; (а) ≥ 0,5 %, (б) годы, (в) ≥ 10 бумаг, (г) p < 0,10, (д) зерно 42, контроль)", tabs.md(lad, 4), "",
            f"### {h}.3 Ряды на dev: против цели, B0 и сильнейшей из трёх моделей", tabs.md(t["main"], 5), "",
            f"### {h}.4 F против трёх моделей (DM Ньюи–Уэст, HLN, одностор.; бутстрап B = 9999; без Холма — справочно, Холм — на full)", tabs.md(t["cmp"], 5), "",
            f"### {h}.5 Контроли и абляции", f"к1 (C1k): М17 dev {m['C1k']:.4f}; {ctl}; абляции: {abl}.", "",
            f"### {h}.6 По годам и бумагам; без 2022", "В окне dev 2017–2021 года 2022 нет: «без 2022» совпадает с М17 dev (диагностика 2022 — на full).", tabs.md(t["years"]), "", tabs.md(t["tick"]), ""]


def outputs() -> dict:
    us = {h: fullser.dev_unit(h) for h in reg.HS}
    n = tabs.n_registered()
    ts = [dev_tables(h, us[h]) for h in reg.HS]
    body = ["# Гибрид (команда 4), цикл 4, h = 1, 5, 22: счёт dev на шкале О (лестница от простого)", "",
            "Статус: **исследовательский результат**; dev 2017–2021 (выбор ступеней по М17 dev), правило R1 и порог p = 0,10 прежние (Ж-314 п. 9.4; решение владельца: «Не менять прежний порог ради принятия ступени.»). "
            f"Карточка `C4_CARD.md` (до счёта, не менялась), каналы — наиболее точные версии FIX (толкования (57), (59)), пары зарегистрированы до счёта (52 + 4). N программы на день регистрации: {n}. "
            "Выбор и счёт на одном dev, честной половины на dev нет; все числа SBER — потолок.", ""]
    for t in ts:
        body += md_h(t, n)
    out = {"C4_DEV.md": "\n".join(body) + "\n", "C4_R1.csv": pd.concat([t["lad"] for t in ts]).to_csv(index=False),
           "C4_DEV_TABLE.csv": pd.concat([t["main"].assign(h=t["h"]) for t in ts]).to_csv(index=False),
           "C4_DEV_STATS.csv": pd.concat([t["cmp"].assign(h=t["h"]) for t in ts]).to_csv(index=False),
           "C4_DEV_YEARS.csv": pd.concat([t["years"].assign(h=t["h"]) for t in ts]).to_csv(index=False),
           "C4_DEV_TICK.csv": pd.concat([t["tick"].assign(h=t["h"]) for t in ts]).to_csv(index=False)}
    return {**out, **frep.outputs(us, n)}


def main(argv: list) -> None:
    if not ({"--write", "--check"} & set(argv)):
        raise SystemExit(__doc__)
    out, bad = outputs(), []
    for name, s in out.items():
        p = DOC / name
        old = p.read_text(encoding="utf-8") if p.exists() else None
        if "--check" in argv:
            if old != s:
                bad.append(name)
        elif old is None:
            p.write_text(s, encoding="utf-8")
        elif old != s:
            bad.append(name)
    if bad:
        raise SystemExit(f"расхождение с файлами: {bad}")
    print("ok", "(только проверка)" if "--check" in argv else "(записано)")


if __name__ == "__main__":
    main(sys.argv[1:])
