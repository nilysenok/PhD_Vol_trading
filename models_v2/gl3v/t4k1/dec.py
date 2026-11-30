"""Р8-K1: решение по R1 ступени S-K1 на dev (карточка `K1_CARD.md`, разд. 5) и таблицы отчёта. Чистые функции: на входе ключ (date, ticker, y, tp) и ряды ln F; реестра и диска нет.

R1 — `t4c9.stat9.r1` без изменений: (а) выигрыш М17 dev >= 0,5 %; (б) лучше в >= 3 из 5 лет, ни один год не хуже более чем на 5 %; (в) лучше на >= 10 из 17 бумаг; (г) DM p < 0,10 (STAT_CARD: HLN, Бартлетт,
лаг h − 1 + ⌈4(T/100)^{2/9}⌉); (д) рядов зёрен у гибрида нет (прогнозы детерминированы) — (д) ≡ М17 K1 <= М17 базы. **(е) по карточке**: против каждого контроля K1m1, K1p1, K1p — не хуже по М17 и DM p < 0,10
(у `stat9.r1` (е) — только по точке, DM против контроля печатается; здесь решает карточка: ↺ уточнение, `ctl.ok_card = ok_point and p < 0,10`). Принятие — по каждому h отдельно, (42) не применяется.
Ступень на h «не исполняется», если строгий набор даёт на dev меньше 100 строк t⁺ = гэп (`ladder.MIN_ROWS`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17 as M17
from models_v2.gl3v.stat import core
from models_v2.gl3v.t4 import c1_data as D1
from models_v2.gl3v.t4c10 import stat10 as S10
from models_v2.gl3v.t4c9 import stat9 as S9
from models_v2.gl3v.t4k1 import ladder as LD

P_MAX = S9.P_MAX
Z50, Z80 = 1.2816, 1.2816 + 0.8416          # односторонний α = 0,10; мощность 0,5 и 0,8


def r1(h: int, key: pd.DataFrame, ser: dict, n_rows: int, strict: bool = True) -> dict:
    """R1 K1 против базы (ser['B0']) с контролями K1m1, K1p1, K1p; `ser` — ln прогнозов на строках `key`."""
    x = S9.r1(key, h, ser["B0"], ser["K1"], {k: ser[k] for k in LD.CTLS}, strict)
    for k, c in x["ctl"].items():
        c["ok_card"] = bool(c["ok"] and c["p"] < P_MAX)
    x["f_ctl_card"] = bool(all(c["ok_card"] for c in x["ctl"].values()))
    x["n_rows_gap"], x["executed"] = int(n_rows), bool(n_rows >= LD.MIN_ROWS)
    x["pass_card"] = bool(x["executed"] and x["base_pass"] and x["f_ctl_card"])
    x["reason_card"] = reasons(x)
    return x


def reasons(x: dict) -> str:
    """Причины непринятия (пусто — принято)."""
    out = []
    if not x["executed"]:
        out.append(f"не исполняется: строк t⁺ = гэп {x['n_rows_gap']} < {LD.MIN_ROWS}")
    for k, nm in (("a", f"(а) выигрыш {100 * x['adv']:.2f} % < 0,5 %"), ("b", "(б) годы"), ("c", f"(в) бумаг лучше {x['tickers_better']} < 10"), ("d", f"(г) p DM {x['p_dm']:.4f} >= 0,10"), ("e42", "(д) М17 K1 > базы")):
        if not x[k]:
            out.append(nm)
    for k, c in x["ctl"].items():
        if not c["ok_card"]:
            out.append(f"(е) контроль {k}: М17 {c['m17']:.5f}, p {c['p']:.4f}")
    return "; ".join(out)


def mde_row(key: pd.DataFrame, h: int, base, alt) -> dict:
    """Эффект, SE и MDE (0,5 / 0,8) пары на своём окне: SE = √(T·lrv)/М17 базы, MDE = z·SE/f (f — множитель HLN), как `T4/MOSHCHNOST.md`."""
    c = S10.compare(key, h, base, alt)
    f = core.hln_factor(c["T"], h)
    return dict(adv_pct=100 * c["adv"], p_dm=c["p_dm"], se_pct=c["se_pct"], mde50_pct=Z50 * c["se_pct"] / f, mde80_pct=Z80 * c["se_pct"] / f, T=c["T"])


def years_table(key: pd.DataFrame, ser: dict, names: list) -> pd.DataFrame:
    """М17 по годам dev (внутри года — бумага, затем среднее) для рядов `names` и выигрыш K1 к базе, %."""
    L = evalq.align({k: D1.series(key, ser[k]) for k in names})
    yr, _ = M17.m17_by_year(L, names, D1.DEV_YEARS)
    t = yr.reset_index().rename(columns={"index": "year"})
    for k in names:
        if k != "B0":
            t[f"adv_{k}_pct"] = 100 * (1 - t[k] / t["B0"])
    return t


def tick_table(key: pd.DataFrame, ser: dict, names: list) -> pd.DataFrame:
    L = evalq.align({k: D1.series(key, ser[k]) for k in names})
    T = M17.per_ticker(L, names, D1.DEV_YEARS)
    t = T.reset_index().rename(columns={"index": "ticker"})
    t["adv_K1_pct"] = 100 * (1 - t["K1"] / t["B0"])
    t["n_gap"] = [int(((key["ticker"] == tk).to_numpy() & (ser["K1"] != ser["B0"])).sum()) for tk in t["ticker"]]
    return t
