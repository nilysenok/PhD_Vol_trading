"""Р5-T4C5R: отчёт full `C5_FULL.md` и таблицы `C5_FULL*.csv` цикла 5 (шкала О, 2017–2025, ключи FIX, толкование (60)); вызывается из `rep.py`.

Full — только принятое на dev (Ж-315, (70)). Принято на dev — ряды читаются из `T4C5H<h>.full_h<h>_O.pkl` (счёт `run full`, пары `reg full` до расчёта); не принято ничего (цепочка пуста, Λ0) — F ≡ B0 (резерв, (47)),
новых расчётов нет. Рядом всегда: H, X, L, резерв B0, F цикла 4 (`t4c4.fullser`), таблица 2×2 «B0 / Λ(B0) / F / Λ(F)». Статистика по (45) — `t4c4.tabs`, `stat.family` без правок (DM Ньюи–Уэста, бутстрап, Холм по 9).
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c4 import frep, fullser, tabs
from models_v2.gl3v.t4c5 import ladder as LD, rep_tab as T, run, run_in as RI

GOAL = tabs.GOAL


def accepted(u: dict) -> bool:
    return bool(u["chain"]) or any(u["lam"].values())


def snap_path(h: int):
    return run.OUT / f"T4C5H{h}.full_in_h{h}.pkl"


def snapshot(h: int, u: dict) -> bool:
    """`--write`: снимок входов full (ключи, H, X, L, B0, F, F4) — новым файлом; `--check` читает снимок, а не живые каналы (переиздание FIX не краснит закрытый отчёт, класс № 178/215)."""
    if snap_path(h).exists():
        return False
    with open(snap_path(h), "xb") as f:
        pickle.dump(live_inputs(h, u), f)
    return True


def inputs(h: int, u: dict) -> tuple:
    if snap_path(h).exists():
        with open(snap_path(h), "rb") as f:
            return pickle.load(f)
    return live_inputs(h, u)


def live_inputs(h: int, u: dict) -> tuple:
    """(key, ряды full); принятое — из файла full, иначе F ≡ B0; F цикла 4 — из `fullser` (ключи и B0 сверяются побитно)."""
    ctx = RI.load(h, "full")
    ser = {"H": ctx["comp"]["H"], "X": ctx["comp"]["X"], "L": ctx["comp"]["L"], "B0": ctx["b0"]}
    if accepted(u):
        if not run.full_path(h).exists():
            raise C2.NotFrozen(f"h{h}: на dev принято, но full не посчитан (`run full {h}`)")
        with open(run.full_path(h), "rb") as f:
            fu = pickle.load(f)
        if not np.array_equal(fu["series"]["B0"], ctx["b0"]):
            raise C2.SpecMismatch(f"h{h}: B0 full в файле не равен пересчёту")
        ser.update({k: v for k, v in fu["series"].items() if k in ("F",) or k.endswith(".B0") or k.endswith(".F")})
    else:
        ser["F"] = ctx["b0"]
    key4, s4, _ = fullser.full_series(h, fullser.dev_unit(h))
    if not key4.reset_index(drop=True).equals(ctx["key"][["date", "ticker", "y", "tp"]].reset_index(drop=True)) or not np.array_equal(s4["F"], ctx["b0"]):
        raise C2.SpecMismatch(f"h{h}: ключи full цикла 5 и цикла 4 расходятся или B0 цикла 5 не равен F цикла 4 (база цикла 5 — итог цикла 4)")
    return ctx["key"][["date", "ticker", "y", "tp"]], {**ser, "F4": s4["F"]}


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
    kind = (f"**ничего нового не принято на dev → {what}**; full для непринятых ступеней и слоёв не считался"
            if not accepted(u) else f"принято на dev: цепочка {'+'.join(u['chain']) or 'нет'}, слои {u['lam']}")
    same = bool(np.array_equal(t["L"]["F"].to_numpy(), t["L"]["F4"].to_numpy()))
    ct = t["grid"].attrs["contrib"]
    return [f"## h = {h}", "",
            f"**Итог.** {kind}; М17 full шкалы О {m['F']:.4f}; цель {GOAL[h]:.3f} **{'достигнута' if m['F'] <= GOAL[h] else 'не достигнута'}** ({f.loc['F', 'vs_goal_pct']:+.2f} %); "
            f"сильнейшая из трёх моделей — {nm(top)} ({m[top]:.4f}), F против неё {f.loc['F', 'vs_strongest_pct']:+.2f} %, p DM {s.loc[top, 'p_nw']:.3f} (Холм {s.loc[top, 'p_holm']:.3f}), "
            f"бутстрап {s.loc[top, 'p_boot']:.3f}, статус «{s.loc[top, 'status']}». F цикла 5 {'побитно равен' if same else 'отличается от'} F цикла 4 (М17 {m['F4']:.4f}). Ключей: {t['n']}; N программы на день регистрации: {n}.", "",
            f"### {h}.1 М17 full 2017–2025 (шкала О): H, X, L, резерв B0, F (цикл 5), F4 (цикл 4); без 2022 (диагностика), D1; против цели, B0, сильнейшей модели", T.md(t["main"]), "",
            f"### {h}.2 F против трёх моделей: DM (HLN, одностор.), Холм по 9, бутстрап, статус", T.md(s.reset_index().drop(columns=["h"]), 5), "",
            f"### {h}.3 Таблица 2×2 «B0 / Λ(B0) / F / Λ(F)», М17 full", T.md(t["grid"]), "", "Вклады: " + "; ".join(f"{k} {v:+.2f} %" for k, v in ct.items()) + ".", "",
            f"### {h}.4 По годам (М17 года)", T.md(t["years"]), "", f"### {h}.5 По бумагам (QLIKE 2017–2025)", T.md(t["tick"]), ""]


def outputs() -> dict:
    us = {h: T.dev_unit(h) for h in LD.HS}
    ts = [unit_tables(h, us[h]) for h in LD.HS]
    st, n = frep.add_holm(ts), T.n_registered()
    body = ["# Гибрид (команда 4), цикл 5, h = 1, 5, 22: итог на full, шкала О", "",
            "Статус: **исследовательский результат**; full 2017–2025 — оценка только принятого на dev (Ж-315, (70)); ключи FIX (толкование (60)), 02.03.2026 и позже не читаются. "
            "Цель гибрида засчитывается только при принятой ступени и достижении на full с проверками (толкование (47)); резерв B0 — не достижение гибрида. Числа SBER и панели — не подтверждение. "
            "Решения владельца: «Не менять прежний порог ради принятия ступени.», «Не считать резервные прогнозы самостоятельных моделей итоговым достижением гибрида».", ""]
    for t in ts:
        body += md_h(t, st, n)
    cat = lambda k: pd.concat([t[k].assign(h=t["h"]) for t in ts])  # noqa: E731
    return {"C5_FULL.md": "\n".join(body) + "\n", "C5_FULL.csv": cat("main").to_csv(index=False), "C5_FULL_YEARS.csv": cat("years").to_csv(index=False),
            "C5_FULL_TICK.csv": cat("tick").to_csv(index=False), "C5_FULL_STATS.csv": st.to_csv(index=False), "C5_2X2_FULL.csv": cat("grid").to_csv(index=False)}
