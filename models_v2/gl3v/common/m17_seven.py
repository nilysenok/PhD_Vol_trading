"""Таблица семи моделей на общем наборе ключей (Р2-B, п. 5): тест 2019 и full, М17.

Общий набор — пересечение ключей (дата, бумага) всех имеющихся рядов блока; у каждой модели показано, сколько своих ключей выпало и какие
(бумага, год). М17 общего набора и М17 на своих ключах — разные числа, обе в таблице. Ряды берутся готовыми из `build()` (`res["L"]`), файлы не читаются.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import evalq, m17

SEVEN = (("HAR-J", "t1_final"), ("XGBoost", "t2"), ("LightGBM", "t3"), ("Гибрид", "t4_f"), ("GJR-GARCH", "gjrz"), ("LSTM", "lstm"), ("GRU", "gru"))
# текущий результат при h: LightGBM 22 — F3 цикла 3; HAR-J 5 — HAR-C; XGBoost 1 — ансамбль зёрен (как `svod.data.CURRENT_H`)
OVERRIDE = {("LightGBM", 22): "T3c3.F3", ("HAR-J", 5): "T1-C3-HARC-F", ("XGBoost", 1): "T2-C3-ENS.full"}
PRINTED = (("HAR-J", "har_t19"), ("XGBoost", "xgb_t19"), ("LightGBM", "lgb_t19"), ("Гибрид", "hyb_t19"), ("GJR-GARCH", "gjr_t19"),
           ("LSTM", "lstm_t19"), ("GRU", "gru_t19"))
BLOCKS = (("тест 2019: печатные ряды диссертации (`test_2019`)", PRINTED, (2019,)),
          ("2019: текущие ряды (скользящий контроль, год 2019)", SEVEN, (2019,)),
          ("full 2017–2025: текущие ряды", SEVEN, tuple(range(2017, 2026))))


def key_of(model: str, key: str, h: int, pairs: tuple = SEVEN) -> str:
    """Ряд клетки: подмена текущего результата — только в блоках текущих рядов; печатные ряды (Ж-312, разд. 1) не подменяются."""
    return key if pairs is PRINTED else OVERRIDE.get((model, h), key)


def _common(Ls: dict, years) -> tuple:
    """Широкая таблица на общих ключах (строгая сверка факта RV), окна рядов и их индексы ключей."""
    sub = {n: L[L["year"].isin(list(years))] for n, L in Ls.items()}
    idx = {n: pd.MultiIndex.from_frame(d[["date", "ticker"]]) for n, d in sub.items()}
    com = None
    for ix in idx.values():
        com = ix if com is None else com.intersection(ix)
    W = None
    for n, d in sub.items():
        d = d[idx[n].isin(com)].set_index(["date", "ticker"]).sort_index()
        if W is None:
            W = d[["rv", "year"]].copy()
        elif not np.allclose(W["rv"].to_numpy(), d["rv"].to_numpy(), rtol=1e-12, atol=0):
            raise evalq.KeyMismatch(f"{n}: факт RV на общих ключах расходится")
        W[n] = d["a"]
    return W.reset_index(), sub, idx, com


def _dropped(ix: pd.MultiIndex, com: pd.MultiIndex) -> str:
    d = pd.DataFrame(ix.difference(com).to_list(), columns=["date", "ticker"])
    if d.empty:
        return "—"
    g = d.groupby(["ticker", d["date"].dt.year]).size()
    if len(g) <= 3:
        return "; ".join(f"{t} {y}: {n}" for (t, y), n in g.items())
    return "; ".join(f"{y}: {s.index.nunique()} бумаг, по {s.min()}–{s.max()} ключей на бумагу" for y, s in g.groupby(level=1))


def _avail(res: dict, pairs: tuple, h: int, years) -> tuple:
    Ls, why = {}, []
    for model, key in pairs:
        k = key_of(model, key, h, pairs)
        L = res["L"].get((k, h))
        miss = [] if L is None else [y for y in years if y not in set(L["year"].unique())]
        if L is None or miss:
            why.append(f"{model} ({k}) — нет ряда на окне" + (f" (нет строк за годы {miss})" if miss else ""))
        else:
            Ls[model] = L
    return Ls, why


def _block(res: dict, title: str, pairs: tuple, years) -> list:
    out = [f"### {title}", ""]
    for h in (1, 5, 22):
        Ls, why = _avail(res, pairs, h, years)
        out += [f"**h = {h}**", ""]
        if len(Ls) < 2:
            out += [f"Общего набора нет: рядов {len(Ls)}. " + "; ".join(why), ""]
            continue
        W, sub, idx, com = _common(Ls, years)
        nt = W["ticker"].nunique()
        out += [f"Общий набор: {len(W)} ключей, {nt} бумаг; моделей {len(Ls)} из {len(pairs)}" + (f" (без: {'; '.join(why)})" if why else "") + ".", "",
                "| модель | ряд | своих ключей | выпало из общего набора | М17, общий набор | М17, свои ключи |", "|---|---|---|---|---|---|"]
        for model, key in pairs:
            if model not in Ls:
                continue
            k = key_of(model, key, h, pairs)
            own = float(m17.m17(m17.per_ticker(sub[model], ["a"], years))["a"])
            try:
                com_m = f"{float(m17.m17(m17.per_ticker(W, [model], years))[model]):.4f}"
            except m17.M17Refusal as e:
                com_m = f"нет: {e}"
            out.append(f"| {model} | {k} | {len(idx[model])} | {len(idx[model]) - len(com)}: {_dropped(idx[model], com)} | {com_m} | {own:.4f} |")
        out.append("")
    return out


def seven_lines(res: dict) -> list:
    out = ["Общий набор ключей — пересечение (дата, бумага) рядов блока через строгую сверку факта RV; ключ, которого нет у одной модели, выпадает у всех, "
           "М17 всех считается по 17 бумагам на оставшихся ключах. В столбце «выпало» — число ключей и их бумага и год.", ""]
    for title, pairs, years in BLOCKS:
        out += _block(res, title, pairs, years)
    return out
