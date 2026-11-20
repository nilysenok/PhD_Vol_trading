"""DRe (Ж-301 п. 1; раздел H): сверка строк с уже записанными файлами W15 — только чтение.
Строки T1 против `W15/DR/EVAL_TABLE.csv` (ряд W15-DRe: QLIKE, Δ %, 90 % интервал к W9-U1n, DRr [колонка abl], K1, K2, K3); годы T2 против `W15/DR/EVAL_YEARS.csv` (DRe по периодам, n и QLIKE);
QLIKE DRe против `W15_MAIN.csv` (6б, «ctl|W15-DR1|W15-DRe»); sha входов против шапки `W15_MAIN.csv`. Совпадение — 12 значащих цифр; расхождение — SystemExit (запись не начинается).
Публичное API: `tie(ps, t1, t2, inputs) -> list[str]` — строки отчёта о выполненных сверках."""
from __future__ import annotations

import pandas as pd

from models_v2.s18 import dre_hist_t as H

COL = {H.W9: "W9-U1n", H.DRR: "abl", "K1": "K1", "K2": "K2", "K3": "K3"}


def _eq(a, b) -> bool:
    return "%.12g" % float(a) == "%.12g" % float(b)


def _need(ok: bool, what: str) -> None:
    if not ok:
        raise SystemExit("сверка с W15: %s — расхождение, запись отказана" % what)


def _table(ps, t1: pd.DataFrame) -> str:
    ev = pd.read_csv(ps.team_rep("DR") / "EVAL_TABLE.csv", comment="#")
    r = ev[ev["series"] == H.DRE]
    _need(len(r) == 1, "EVAL_TABLE: нет единственной строки %s" % H.DRE)
    r, k = r.iloc[0], 0
    for _, o in t1.iterrows():
        c = COL[o["base"]]
        pairs = (("qlike", o["qlike_dre"]), ("d_%s_pct" % c, o["delta_pct"]), ("lo90_%s" % c, o["lo90_pct"]), ("hi90_%s" % c, o["hi90_pct"]))
        for name, mine in pairs:
            _need(_eq(r[name], mine), "EVAL_TABLE %s: %.12g ≠ %.12g (база %s)" % (name, float(r[name]), float(mine), o["base"]))
            k += 1
    return "EVAL_TABLE (ряд %s): %d значений QLIKE, Δ %%, 90 %% границ (W9, DRr, K1, K2, K3) совпали до 12 значащих цифр" % (H.DRE, k)


def _years(ps, t2: pd.DataFrame) -> str:
    ev = pd.read_csv(ps.team_rep("DR") / "EVAL_YEARS.csv", comment="#")
    ev = ev[(ev["series"] == H.DRE) & (ev["base"] == "-")].set_index("period")
    mine = t2[(t2["base"] == H.W9) & t2["item"].isin(("period", "half"))].set_index("key")
    _need(set(ev.index) == set(mine.index) and len(mine) > 0, "EVAL_YEARS: набор периодов DRe")
    for p, o in mine.iterrows():
        _need(int(ev.loc[p, "n"]) == int(o["n"]) and _eq(ev.loc[p, "q_series"], o["qlike_dre"]), "EVAL_YEARS %s: n/QLIKE" % p)
    return "EVAL_YEARS (ряд %s): %d периодов (годы и половины) — n и QLIKE совпали" % (H.DRE, len(mine))


def _main(ps, t1: pd.DataFrame, inputs: dict) -> str:
    mn = pd.read_csv(ps.rep / "W15_MAIN.csv", comment="#")
    r = mn[mn["hypothesis"] == "ctl|W15-DR1|W15-DRe"]
    _need(len(r) == 1 and _eq(r.iloc[0]["qlike_b"], t1[t1["base"] == H.W9].iloc[0]["qlike_dre"]), "W15_MAIN ctl|W15-DR1|W15-DRe: QLIKE DRe")
    head = [x for x in (ps.rep / "W15_MAIN.csv").read_text(encoding="utf-8").splitlines() if x.startswith("# входы sha256:")][0]
    sha = dict(kv.split("=", 1) for kv in head.split(":", 1)[1].strip().split("; "))
    for key in inputs:
        if key.endswith(".parquet") or key.endswith("REG.json"):
            _need(key in sha and sha[key] == inputs[key], "sha входа %s ≠ шапке W15_MAIN" % key)
    return "W15_MAIN: QLIKE DRe (строка 6б «DR1 против DRe») совпал; sha %d входов (parquet рядов и rck/rcd, REG.json) = шапке" % sum(1 for k in inputs if k.endswith((".parquet", "REG.json")))


def tie(ps, t1: pd.DataFrame, t2: pd.DataFrame, inputs: dict) -> list:
    return [_table(ps, t1), _years(ps, t2), _main(ps, t1, inputs)]
