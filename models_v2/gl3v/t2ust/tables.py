"""Таблицы листа Р5-XGB из сохранённых рядов: сверка с FIX, бумаги, вклад HYDR, LOTO, цель-диагностика, годы, зёрна."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.m17_table import WINDOWS, _own_L, _pair_L
from ..kal import evalu
from ..stat import series as S
from . import calc, inputs as I

HYDR = "HYDR"
WIN = ("full", "dev")


def load(h: int) -> dict:
    """Кадры (по зёрнам) версий xgb / har / lgb на горизонте h: окно full, КЛ из манифеста."""
    return {k: S.read_frames(I.OVERRIDE[(h, k)]) if (h, k) in I.OVERRIDE else S.version_frames(I.pick(h, m), "full") for k, m in I.MODELS}


def own(frames: dict) -> dict:
    """Таблицы потерь моделей на собственных ключах (потери зёрен усредняются, как в М17)."""
    return {k: _own_L(f) for k, f in frames.items()}


def win(L: pd.DataFrame, h: int, w: str):
    """Окно: dev — строго t⁺ ≤ 2021 (`kal.evalu.window`), full — годы 2017–2025; возвращает (таблица, годы)."""
    return evalu.window(L, h, w), WINDOWS[w]


def tick_rows(h: int, Ls: dict) -> pd.DataFrame:
    """QLIKE каждой бумаги по моделям и окнам."""
    rows = []
    for w in WIN:
        for k, L in Ls.items():
            Lw, ys = win(L, h, w)
            Q = calc.q_by_ticker(Lw, "a", ys)
            rows += [{"h": h, "window": w, "model": k, "ticker": t, "q": float(q)} for t, q in Q.items()]
    return pd.DataFrame(rows)


def hydr_rows(T: pd.DataFrame) -> pd.DataFrame:
    """Вклад HYDR: М17, М17 без HYDR, вклад (М17 − М17 без) и его доля, ранг HYDR по убыванию QLIKE (1 — худшая бумага, 17 — лучшая). Отрицательный вклад — бумага снижает М17."""
    rows = []
    for (h, w, k), g in T.groupby(["h", "window", "model"]):
        Q = g.set_index("ticker")["q"]
        wo = calc.mean_without(Q, HYDR)
        rows.append({"h": h, "window": w, "model": k, "m17": calc.mean_without(Q), "m17_without_hydr": wo, "contribution": calc.mean_without(Q) - wo,
                     "contribution_pct": 100.0 * (calc.mean_without(Q) - wo) / calc.mean_without(Q), "q_hydr": float(Q[HYDR]),
                     "q_others_median": float(Q.drop(index=HYDR).median()), "hydr_rank": int(Q.rank(ascending=False)[HYDR])})
    return pd.DataFrame(rows)


def loto_rows(T: pd.DataFrame) -> pd.DataFrame:
    """LOTO XGBoost: по каждой бумаге М17 без неё и вклад."""
    out = []
    for (h, w), g in T[T["model"] == "xgb"].groupby(["h", "window"]):
        out.append(calc.loto_rows(g.set_index("ticker")["q"]).assign(h=h, window=w))
    return pd.concat(out)[["h", "window", "ticker", "q", "m17_without", "contribution"]].reset_index(drop=True)


def cel_rows(h: int, Ls: dict) -> pd.DataFrame:
    """Цель М17 full при исключении HYDR, 2022 и обоих (справочно) для трёх моделей."""
    rows = []
    for k, L in Ls.items():
        Lw, ys = win(L, h, "full")
        for lab, dt, dy in (("все 17 бумаг, все годы", None, None), ("без HYDR", HYDR, None), ("без 2022", None, 2022), ("без HYDR и без 2022", HYDR, 2022)):
            v = calc.variants(Lw, "a", ys, dt, dy)
            rows.append({"h": h, "model": k, "variant": lab, "m17": v["m17"], "n_tickers": v["n_tickers"], "years": f"{v['years'][0]}–{v['years'][-1]}, {len(v['years'])}",
                         "target": I.TARGET[h], "gap_pct": 100.0 * (v["m17"] / I.TARGET[h] - 1.0)})
    return pd.DataFrame(rows)


def years_rows(h: int, frames: dict) -> pd.DataFrame:
    """М17 по годам XGBoost и баз на общих ключах пар; разность база − XGBoost > 0 — XGBoost лучше."""
    yh = calc.years_table(_pair_L(frames["xgb"], frames["har"]), "a", "b", WINDOWS["full"])
    yl = calc.years_table(_pair_L(frames["xgb"], frames["lgb"]), "a", "b", WINDOWS["full"])
    out = pd.DataFrame({"h": h, "year": yh["year"], "m17_xgb": yh["m17_a"], "m17_har": yh["m17_b"], "diff_har": yh["diff"],
                        "m17_lgb": yl["m17_b"], "diff_lgb": yl["diff"], "n_tickers": yh["n_tickers"]})
    return out


def seed_rows(h: int, frames: dict) -> pd.DataFrame:
    """М17 XGBoost по каждому зерну (потери зерна отдельно) и по среднему потерь зёрен: full, dev, full без HYDR."""
    rows = []
    sets = [(f"зерно {i}", [f]) for i, f in enumerate(frames["xgb"])] + [("среднее потерь зёрен", frames["xgb"])]
    for lab, fs in sets:
        L = _own_L(fs)
        Qs = {w: calc.q_by_ticker(*win(L, h, w)[:1], "a", WINDOWS[w]) for w in WIN}
        rows.append({"h": h, "seed": lab, "m17_full": calc.mean_without(Qs["full"]), "m17_dev": calc.mean_without(Qs["dev"]),
                     "m17_full_without_hydr": calc.mean_without(Qs["full"], HYDR)})
    return pd.DataFrame(rows)


def fixcheck_rows(h: int, T: pd.DataFrame, snap: dict) -> pd.DataFrame:
    """Пересчёт М17 против чисел манифеста FIX (full и dev) для трёх моделей."""
    rows = []
    for k, m in I.MODELS:
        num = snap["fix_numbers"][f"{h}|{m}"]
        r = {"h": h, "model": k, "series_id": num["series_id"], "kl": num["kl"]}
        for w in WIN:
            g = T[(T["h"] == h) & (T["model"] == k) & (T["window"] == w)]
            r |= {f"m17_{w}": float(g["q"].mean()), f"fix_{w}": num[f"m17_{w}"], f"diff_{w}": float(g["q"].mean()) - num[f"m17_{w}"]}
        rows.append(r)
    return pd.DataFrame(rows)


def frame_of(L: pd.DataFrame, frames: list) -> pd.DataFrame:
    """Строки с f = геометрическое среднее прогнозов зёрен и потерей `a` (среднее потерь зёрен): вход `calc.level_stats`."""
    lnf = pd.concat([f.set_index(["date", "ticker"])["f"].pipe(np.log) for f in frames], axis=1).mean(axis=1)
    d = L.set_index(["date", "ticker"])
    return pd.DataFrame({"rv": d["rv"], "f": np.exp(lnf.reindex(d.index)), "loss": d["a"], "year": d["year"]}).reset_index()


def why_rows(h: int, frames: dict, Ls: dict) -> pd.DataFrame:
    """Диагностика по бумагам full: уровень RV, смещение ln F − ln RV, доля потерь QLIKE > 1 и доля 1 % худших строк."""
    rows = []
    for k, L in Ls.items():
        Lw, _ = win(L, h, "full")
        d = frame_of(Lw, frames[k])
        d = d[d["year"].isin(WINDOWS["full"])]
        for t, g in d.groupby("ticker"):
            rows.append({"h": h, "model": k, "ticker": t} | calc.level_stats(g))
    return pd.DataFrame(rows)


def hydryear_rows(h: int, Ls: dict) -> pd.DataFrame:
    """QLIKE по годам: HYDR против среднего остальных 16 бумаг, три модели."""
    rows = []
    for k, L in Ls.items():
        Lw, ys = win(L, h, "full")
        g = Lw[Lw["year"].isin(ys)].groupby(["year", "ticker"])["a"].mean().unstack()
        for y, r in g.iterrows():
            rows.append({"h": h, "model": k, "year": int(y), "q_hydr": float(r[HYDR]), "q_others_mean": float(r.drop(HYDR).mean())})
    return pd.DataFrame(rows).assign(ratio=lambda d: d["q_hydr"] / d["q_others_mean"])
