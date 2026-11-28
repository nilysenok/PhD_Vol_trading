"""Р4-T4C4b: отчёт full `C4_FULL.md` и таблицы `C4_FULL*.csv` цикла 4 (шкала О); вызывается из `rep.py`.

Окно full 2017–2025: дата ≤ 2025-12-31, t⁺ ≤ 2026-02-27 (ключи FIX, толкование (60)); бары M10 ≤ 2025-12-31. F — цепочка принятых на dev ступеней (`fullser`); без принятых новых ступеней гибрид h5, h22 — резерв
(F ≡ B0, толкование (47): в таблицы достижения целей не входит), h1 — D1 над B0 = L (принята в C2, решение по шкале С не пересматривается, (48)).
Статистика по (45): DM Ньюи–Уэста на D_t (HLN, одностороннее «F лучше»), блочный бутстрап (B = 9999), Холм по основному семейству из 9 сравнений (m = 9, вырожденные пары p = 1), статус по двум p.
"""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.stat import family
from models_v2.gl3v.t4c4 import fullser, tabs

GOAL = tabs.GOAL


def unit_tables(h: int, u: dict) -> dict:
    key, ser, r1 = fullser.full_series(h, u)
    t = tabs.tables(key, ser, "full")
    t.update(h=h, u=u, r1=r1, names=list(ser), cmp=tabs.compare(t, h), main=tabs.main_table(t, h, list(ser)))
    return t


def add_holm(ts: list) -> pd.DataFrame:
    """Основное семейство (45): 9 сравнений F с H, X, L × 3 h; Холм α = 5 % (m = 9); статус по p Холма и p бутстрапа."""
    st = pd.concat([t["cmp"].assign(h=t["h"]) for t in ts], ignore_index=True)
    st["p_holm"] = family.holm_family(st["p_nw"].to_list(), "main")
    st["status"] = [family.status(a, b) for a, b in zip(st["p_holm"], st["p_boot"])]
    return st


def md_h(t: dict, st: pd.DataFrame, n_prog: int) -> list:
    h, u = t["h"], t["u"]
    f, m = t["main"].set_index("series"), t["m17"]
    top = f.loc["F", "strongest"]
    goal_ok = bool(m["F"] <= GOAL[h])
    s = st[st["h"] == h].set_index("base")
    nm = lambda k: tabs.model_name(h, k)  # noqa: E731
    kind = (f"**резерв = {nm(u['b0'])} (B0 = {u['b0']}, толкование (47))**: ступени не приняты, в таблицы достижения целей строка не входит; "
            if not u["chain"] else f"принята цепочка **{'+'.join(u['chain'])}** (D1 принята в C2; новых ступеней цикл 4 не принял); ")
    c2 = t["r1"]["c2"] if t["r1"] else None
    ctl = (f" Контроли: к1 (C1k) {m['C1k']:.4f}; к2 p = {c2['p']:.3f} (не хуже F: {c2['n_le']} из 19), D1r {m['D1r']:.4f}." if c2 else "")
    abl = (f" Абляция: без D1 (F → B0 = L) М17 {m['B0']:.4f} ({100 * (m['B0'] / m['F'] - 1):+.2f} %)." if u["chain"] else " Абляций нет (принятых ступеней нет).")
    return [f"## h = {h}", "",
            f"**Итог.** {kind}М17 full шкалы О {m['F']:.4f}; цель {GOAL[h]:.3f} **{'достигнута' if goal_ok else 'не достигнута'}** ({f.loc['F', 'vs_goal_pct']:+.2f} %); "
            f"сильнейшая из трёх моделей — {nm(top)} ({m[top]:.4f}), F против неё {f.loc['F', 'vs_strongest_pct']:+.2f} %."
            f"{ctl}{abl} p DM против сильнейшей: {s.loc[top, 'p_nw']:.3f} (Холм {s.loc[top, 'p_holm']:.3f}), бутстрап {s.loc[top, 'p_boot']:.3f}, статус «{s.loc[top, 'status']}». "
            f"Ключей: {t['n']}; N программы на день регистрации: {n_prog}.", "",
            f"### {h}.1 М17 full 2017–2025 (шкала О), без 2022 (диагностика), D1; против цели, B0, сильнейшей модели", tabs.md(t["main"]), "",
            f"### {h}.2 F против трёх моделей: DM (HLN, одностор.), Холм по 9, бутстрап, статус", tabs.md(s.reset_index().drop(columns=["h"]), 5), "",
            f"### {h}.3 По годам (М17 года)", tabs.md(t["years"]), "", f"### {h}.4 По бумагам (QLIKE 2017–2025)", tabs.md(t["tick"]), ""]


def outputs(us: dict, n_prog: int) -> dict:
    ts = [unit_tables(h, us[h]) for h in us]
    st = add_holm(ts)
    body = ["# Гибрид (команда 4), цикл 4, h = 1, 5, 22: итог на full, шкала О", "",
            "Статус: **исследовательский результат**; full 2017–2025 — одно открытие, только F и принятые ступени (толкование (47)); ключи FIX (толкование (60)), 02.03.2026 и позже не читаются. "
            "Цель гибрида засчитывается только при принятой ступени и достижении на full с проверками; числа SBER и панели — не подтверждение. "
            "Карточка `C4_CARD.md` не менялась после счёта; решения владельца: «Не менять прежний порог ради принятия ступени.», «Не считать резервные прогнозы самостоятельных моделей итоговым достижением гибрида».", ""]
    for t in ts:
        body += md_h(t, st, n_prog)
    cat = lambda k: pd.concat([t[k].assign(h=t["h"]) for t in ts])  # noqa: E731
    return {"C4_FULL.md": "\n".join(body) + "\n", "C4_FULL.csv": cat("main").to_csv(index=False), "C4_FULL_YEARS.csv": cat("years").to_csv(index=False),
            "C4_FULL_TICK.csv": cat("tick").to_csv(index=False), "C4_FULL_STATS.csv": st.to_csv(index=False)}
