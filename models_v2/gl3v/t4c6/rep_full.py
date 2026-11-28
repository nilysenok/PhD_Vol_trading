"""Р5-T4C6R: отчёт full `C6_FULL.md` и таблицы `C6_FULL*.csv` цикла 6 (шкала О, 2017–2025, ключи FIX, толкование (60)); вызывается из `rep.py`.

Full — только принятое на dev (Ж-315, (70)). Принято — ряды читаются из `T4C6H<h>.full_h<h>_O.pkl` (`run full`, пары `reg full` до расчёта); не принято ничего — F ≡ B0 (резерв, (47)), новых расчётов нет.
Входы — снимок цикла 5 `T4C5H<h>.full_in_h<h>.pkl` (ключи, H, X, L, B0, F4): закрытый отчёт не зависит от переиздания FIX (классы № 178/215). Рядом всегда: H, X, L, резерв B0, F цикла 4, 2×2.
Статистика по (45) — `t4c4.tabs`, `stat.family` без правок (DM Ньюи–Уэста, бутстрап, Холм по 9). Сравнение с точными и рекомендованными версиями (98) — отдельный последний шаг, `rep_cmp.py`.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c4 import frep, tabs
from models_v2.gl3v.t4c6 import ladder as LD, rep_tab as T, run, run_in as RI

GOAL = tabs.GOAL


def inputs(h: int, u: dict) -> tuple:
    """(key, ряды full): H, X, L, B0, F (принятое из файла full, иначе B0), F4 — из снимка цикла 5."""
    with open(RI.c5_snap(h), "rb") as f:
        key, s = pickle.load(f)
    ser = {k: np.asarray(s[k], float) for k in ("H", "X", "L", "B0")}
    if u["chain"]:
        if not run.full_path(h).exists():
            raise C2.NotFrozen(f"h{h}: на dev принято, но full не посчитан (`run full {h}`)")
        with open(run.full_path(h), "rb") as f:
            fu = pickle.load(f)
        if not np.array_equal(fu["series"]["B0"], ser["B0"]):
            raise C2.SpecMismatch(f"h{h}: B0 full в файле не равен снимку")
        ser["F"] = fu["series"]["F"]
    else:
        ser["F"] = ser["B0"]
    ser["F4"] = np.asarray(s["F4"], float)
    return key[["date", "ticker", "y", "tp"]], ser


def unit_tables(h: int, u: dict) -> dict:
    key, ser = inputs(h, u)
    t = tabs.tables(key, ser, "full")
    t.update(h=h, u=u, names=list(ser), cmp=tabs.compare(t, h), main=tabs.main_table(t, h, list(ser)))
    sc = {k: {"m17": float(t["m17"][k]), "d1": float(t["d1"][k])} for k in ser}
    t["grid"] = T.grid_2x2(sc, u["lam"])
    return t


def md_h(t: dict, st: pd.DataFrame, n: int) -> list:  # xtask: длинная — линейная сборка текста отчёта из таблиц
    h, u, m = t["h"], t["u"], t["m17"]
    f, s = t["main"].set_index("series"), st[st["h"] == h].set_index("base")
    top = f.loc["F", "strongest"]
    nm = lambda k: tabs.model_name(h, k)  # noqa: E731
    what = "F ≡ B0 = D1 над L (принята в C2 цикла 2, как в цикле 4)" if h == 1 else "F ≡ B0 (резерв, толкование (47)): строка в таблицы достижения целей не входит"
    kind = f"**ничего нового не принято на dev → {what}**; full для непринятых ступеней не считался" if not u["chain"] else f"принято на dev: цепочка {'+'.join(u['chain'])}"
    same = bool(np.array_equal(t["L"]["F"].to_numpy(), t["L"]["F4"].to_numpy()))
    ct = t["grid"].attrs["contrib"]
    return [f"## h = {h}", "",
            f"**Итог.** {kind}; М17 full шкалы О {m['F']:.4f}; цель {GOAL[h]:.3f} **{'достигнута' if m['F'] <= GOAL[h] else 'не достигнута'}** ({f.loc['F', 'vs_goal_pct']:+.2f} %); "
            f"сильнейшая из трёх моделей — {nm(top)} ({m[top]:.4f}), F против неё {f.loc['F', 'vs_strongest_pct']:+.2f} %, p DM {s.loc[top, 'p_nw']:.3f} (Холм {s.loc[top, 'p_holm']:.3f}), "
            f"бутстрап {s.loc[top, 'p_boot']:.3f}, статус «{s.loc[top, 'status']}». F цикла 6 {'побитно равен' if same else 'отличается от'} F цикла 4 (М17 {m['F4']:.4f}). Ключей: {t['n']}; N программы на день регистрации: {n}.", "",
            f"### {h}.1 М17 full 2017–2025 (шкала О): H, X, L, резерв B0, F (цикл 6), F4 (цикл 4); без 2022 (диагностика), D1; против цели, B0, сильнейшей модели", T.md(t["main"]), "",
            f"### {h}.2 F против трёх моделей: DM (HLN, одностор.), Холм по 9, бутстрап, статус", T.md(s.reset_index().drop(columns=["h"]), 5), "",
            f"### {h}.3 Таблица 2×2 «B0 / Λ(B0) / F / Λ(F)», М17 full (Λ = КЛ0)", T.md(t["grid"]), "", "Вклады: " + "; ".join(f"{k} {v:+.2f} %" for k, v in ct.items()) + ".", "",
            f"### {h}.4 По годам (М17 года)", T.md(t["years"]), "", f"### {h}.5 По бумагам (QLIKE 2017–2025)", T.md(t["tick"]), ""]


def outputs() -> dict:
    us = {h: T.dev_unit(h) for h in LD.HS}
    ts = [unit_tables(h, us[h]) for h in LD.HS]
    st, n = frep.add_holm(ts), T.n_registered()
    acc = [h for h in LD.HS if us[h]["chain"]]
    body = ["# Гибрид (команда 4), цикл 6, h = 1, 5, 22: итог на full, шкала О", "",
            "Статус: **исследовательский результат**; full 2017–2025 — оценка только принятого на dev (Ж-315, (70)); ключи FIX (толкование (60)), 02.03.2026 и позже не читаются. "
            "Цель гибрида засчитывается только при принятой ступени и достижении на full с проверками (толкование (47)); резерв B0 — не достижение гибрида. Числа SBER и панели — не подтверждение. "
            "Решения владельца: «Не менять прежний порог ради принятия ступени.», «Не считать резервные прогнозы самостоятельных моделей итоговым достижением гибрида». "
            + ("Принято на dev: " + ", ".join(f"h{h}: {'+'.join(us[h]['chain'])}" for h in acc) + "." if acc else "**Принято на dev: ничего ни на одном h — `FIX_PREDLOZHENIE.md` не создаётся (принято нечего).**")
            + " Сравнение с точными и рекомендованными версиями (98) — `C6_CMP.md` (последний шаг, по FIX на момент записи).", ""]
    for t in ts:
        body += md_h(t, st, n)
    cat = lambda k: pd.concat([t[k].assign(h=t["h"]) for t in ts])  # noqa: E731
    return {"C6_FULL.md": "\n".join(body) + "\n", "C6_FULL.csv": cat("main").to_csv(index=False), "C6_FULL_YEARS.csv": cat("years").to_csv(index=False),
            "C6_FULL_TICK.csv": cat("tick").to_csv(index=False), "C6_FULL_STATS.csv": st.to_csv(index=False), "C6_2X2_FULL.csv": cat("grid").to_csv(index=False)}
