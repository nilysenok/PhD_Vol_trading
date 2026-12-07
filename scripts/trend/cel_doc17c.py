"""Т-009, Л45: «из чего складывается доля прибыльных дней» для CEL_KRUG17.md — как в круге 16 (`cel_doc16c`: дни входа, выхода, прочие; общая доля и среднее по бумагам; бумаги с менее чем 50 днями в позиции;
заходы в отбор) плюс выходы по цели прибыли (`tpG`): число пар (бумага, день), в которые сработала цель при позиции бумаги в этот день, и доля прибыльных среди этих дней; дни цели — из `cel/vol_krug17.json`
(`tp_days`, считает `cel_run17.tp_days` по барам выхода), доходность дня — после комиссии (`G − C` сохранённого ряда). Рядом — доля прибыльных среди ВСЕХ дней выхода точки (последний день позиции)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_doc16c as C16  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402

decompose, few_days, share_rows, pct, YEARS, MIN_DAYS = C16.decompose, C16.few_days, C16.share_rows, C16.pct, C16.YEARS, C16.MIN_DAYS


def tp_hits(path, days, win=None):
    """(пар (бумага, день) с позицией в день выхода по цели, из них прибыльных) по сохранённому ряду path за окно; days — {бумага: [дни ISO]}."""
    wc, _ = R.load_series(path)
    rows = M.rows_of(wc, *(win or R.WIN["full"]))
    n = w = 0
    for j, t in enumerate(D.TICKERS):
        want = days.get(t)
        m = rows & wc.M[:, j]
        if not want or not m.any():
            continue
        hit = np.isin(wc.dates[m].astype("datetime64[D]").astype(str), want) & (np.abs(wc.P[m, j]) > 0)
        n, w = n + int(hit.sum()), w + int((hit & ((wc.G[m, j] - wc.C[m, j]) > 0)).sum())
    return n, w


def tp_rows(ids, items):
    """Строки таблицы: id, выходов всего (последних дней позиции), дней цели, прибыльных среди дней цели %, прибыльных среди всех дней выхода %. items — [(имя, {decompose}, (дней цели, прибыльных))]."""
    return [[ids[n], d["cnt"][1], k, pct(w, k), pct(d["win"][1], d["cnt"][1])] for n, d, (k, w) in items]


if __name__ == "__main__":
    assert tp_rows({"a": "LC01"}, [("a", {"cnt": [3, 10, 50], "win": [1, 2, 30]}, (4, 1))]) == [["LC01", 10, 4, "25.0", "20.0"]]
    print("OK")
