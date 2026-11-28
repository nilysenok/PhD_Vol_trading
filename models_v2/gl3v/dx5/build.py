"""Сборка таблиц Р5-DX из снимка входов: оракулы, компоненты, срезы, плохие дни, уровень, корреляции. Возвращает словарь {имя CSV: DataFrame}."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import diag, inputs as I, oracle as O, regime as R
from .features import candidates

TARGET = {1: 0.300, 5: 0.600, 22: 0.700}
WINDOWS = ("dev", "full")
ORACLE_ROWS = (("a", "(а) лучший компонент на строку (выбор по известному будущему, не смешивание)"), ("b", "(б) лучший постоянный выпуклый вес"),
               ("b_half", "(б-П) постоянный вес с другой половины окна (честная половина, не оракул)"), ("c", "(в) вес по бумаге"),
               ("g", "(г) вес по режиму σ×скачок (PIT-пороги)"), ("d_year", "(д1) (г) + идеальная калибровка уровня по году"),
               ("d_tick_year", "(д2) (г) + идеальная калибровка уровня по бумаге×году"), ("b_level_year", "(б) + идеальная калибровка уровня по году"))


def _mask(T: pd.DataFrame, win: str) -> np.ndarray:
    return T["dev"].to_numpy() if win == "dev" else np.ones(len(T), bool)


def _oracle_rows(h: int, win: str, T: pd.DataFrame, nm: list, label: str) -> tuple:
    S = T[_mask(T, win)]
    X = S[[f"lnF_{n}" for n in nm]].to_numpy(float)
    early = (S["year"] <= (2019 if win == "dev" else 2021)).to_numpy()
    o = O.oracles(np.log(S["rv"].to_numpy(float)), X, S["ticker"].to_numpy(), S["year"].to_numpy(), S["reg"].to_numpy(), early)
    best = min(o["comp"])
    rows = [{"h": h, "окно": win, "набор": label, "оракул": "лучший одиночный компонент", "М17": best, "выигрыш_к_лучшему_%": 0.0,
             "цель": TARGET[h], "М17_к_цели_%": 100 * (best / TARGET[h] - 1), "строк": len(S)}]
    for k, name in ORACLE_ROWS:
        rows.append({"h": h, "окно": win, "набор": label, "оракул": name, "М17": o[k], "выигрыш_к_лучшему_%": 100 * (1 - o[k] / best),
                     "цель": TARGET[h], "М17_к_цели_%": 100 * (o[k] / TARGET[h] - 1), "строк": len(S)})
    W = [{"h": h, "окно": win, "набор": label, "оракул": "(б)", "группа": "все", **dict(zip(nm, o["w_b"]))}]
    W += [{"h": h, "окно": win, "набор": label, "оракул": "(в)", "группа": t, **dict(zip(nm, a))} for t, a in o["w_c"].items()]
    W += [{"h": h, "окно": win, "набор": label, "оракул": "(г)", "группа": f"σ{r // 2} скачок{r % 2}", **dict(zip(nm, a))} for r, a in o["w_g"].items()]
    return rows, W


def verdict(h: int, orc: pd.DataFrame) -> tuple:
    """Код и текст вывода по full: (б)–(г) — смешивание весами; (д) — со знанием уровня; (а) — выбор по будущему, в вывод не входит."""
    t = TARGET[h]
    f = orc[(orc["окно"] == "full") & (orc["набор"] == "компоненты")].set_index("оракул")["М17"]
    wt = min(f[k] for k in f.index if k[:3] in ("(б)", "(в)", "(г)") and "калибровка" not in k)
    lv = min(f[k] for k in f.index if "калибровка" in k)
    if wt <= t:
        return "может", f"простое смешивание МОЖЕТ дать цель {t:.3f} в идеале по весам: лучший из (б)–(г) {wt:.4f} ≤ {t:.3f} (потолок, подогнан на тех же данных)"
    if lv <= t:
        return "только_уровень", (f"простое смешивание весами НЕ МОЖЕТ дать цель {t:.3f} даже в идеале: лучший из (б)–(г) {wt:.4f} > {t:.3f}; цель достижима только "
                                  f"со знанием уровня задним числом ((д)/(б)+уровень {lv:.4f}) — запас в уровне, а не в весах")
    return "не_может", (f"простое смешивание НЕ МОЖЕТ дать цель {t:.3f} даже в идеале: (б)–(г) {wt:.4f}, с идеальным уровнем {lv:.4f} — оба > {t:.3f}; "
                        "нужно улучшать внутренние прогнозные механизмы")


def compute(snap: dict) -> dict:
    V = R.panel_vars()
    fr = {k: [] for k in ("COMP", "ORACLE", "WEIGHTS", "GROUPS", "BAD", "LEVEL", "BIAS_YEAR", "CORR")}
    for h in (1, 5, 22):
        T = R.add_regimes(I.table(snap, h), V)
        nm = I.names(T)
        sets = [("компоненты", nm)] + ([("компоненты+гибрид", I.names(T, True))] if h == 1 else [])
        for win in WINDOWS:
            m = _mask(T, win)
            S = T[m]
            c = diag.comp_m17(S, I.names(T, True))
            fix = {v["name"]: v for v in snap["components"][str(h)]}
            c["FIX_М17"] = [fix[n]["fix_m17_dev" if win == "dev" else "fix_m17_full"] for n in c["comp"]]
            fr["COMP"].append(c.assign(h=h, окно=win, строк=len(S), версия=[f"{fix[n]['series_id']} {fix[n]['kl']}" for n in c["comp"]]))
            for label, ns in sets:
                r, w = _oracle_rows(h, win, T, ns, label)
                fr["ORACLE"] += r
                fr["WEIGHTS"] += w
            fr["GROUPS"].append(diag.groups(S, nm).assign(h=h, окно=win))
            fr["BAD"] += [diag.bad_days(S, nm, q).assign(h=h, окно=win) for q in (0.9, 0.95)]
            lv, by = diag.level_vs_dyn(T, nm, m)
            fr["LEVEL"].append(lv.assign(h=h, окно=win))
            fr["BIAS_YEAR"].append(by.assign(h=h, окно=win))
            fr["CORR"].append(diag.corr(S, nm).assign(h=h, окно=win))
    out = {k: (pd.DataFrame(v) if k in ("ORACLE", "WEIGHTS") else pd.concat(v, ignore_index=True)) for k, v in fr.items()}
    out["FEATURES"] = candidates()
    return out
