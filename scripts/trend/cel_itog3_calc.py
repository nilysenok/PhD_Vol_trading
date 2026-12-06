"""Т-007, Л35: чистые функции итога 3 (`CEL_ITOG3.md`) — показатели пары без сессий одного года (2023) и выбор пары. Бары не читают: сохранённые ряды открытия (`cel/vorota/<№>/`) и таблицы.

Определение «без 2023 года»: сессии 2023 года выбрасываются из сохранённых рядов (дни окна периода с датой в 2023 году не входят ни в один показатель); число календарных лет периода уменьшается на 1
(основной период 4 + 34/365 → 3 + 34/365; 2022–2025: 4 → 3); показатели «в год» — сумма / такое число лет. Шарп — прежняя формула (`cel_itog_lib.sharpe_of`) по портфельному ряду окна, из которого
удалены наблюдения 2023 года (ставка и число календарных дней между сессиями — как в полном ряду, `cel_itog_lib.without_window`); просадка и доля прибыльных дней по бумаге — по ряду бумаги без 2023
года, сцепленному (`cel_kal.stats_kal` на оставшихся днях). Мера, отставания и планка — прежние формулы `cel_metr`."""
from __future__ import annotations

import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_itog_lib as L  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_metr as M  # noqa: E402

YEAR = 2023
MIN_N = 30


def values_without(w, kr, strat, key, year=YEAR):
    """Показатели стратегии в периоде `key` без сессий года `year` (None — ничего не выбрасывать): словарь ключей `cel_kal.KEYS` (+ ses, years, removed); нет данных — ключи None."""
    _, start, end, years = next(p for p in K.PERIODS if p[0] == key)
    rows = M.rows_of(w, start, end)
    yrs = pd.DatetimeIndex(w.dates).year
    drop = rows & (yrs == year) if year is not None else np.zeros(len(rows), bool)
    removed = int(drop.sum())
    yrs_eff = years - 1 if removed else years                                         # число календарных лет уменьшается на 1
    keep = rows & ~drop
    out = dict.fromkeys(K.KEYS) | {"ses": int(keep.sum()), "years": yrs_eff, "removed": removed}
    st = K.stats_kal(w, keep, yrs_eff, MIN_N)
    if st is None:
        return out
    out.update({k: st[k] for k in ("ret_k", "expo", "tpy_k", "dd", "wr_t")})
    ps = L.port_series(w, rows, kr)
    k = ~np.asarray(ps["dates"].year == year) if year is not None else np.ones(len(ps["dates"]), bool)
    sh = L.sharpe_of(ps["ex"][k], ps["tot"][k], MIN_N)
    if sh != sh:
        return out
    sh = round(sh, 3)
    lg = M.lags(strat, {"sharpe": sh, "ret": st["ret_k"], "dd": st["dd"], "wr": st["wr_t"]})
    out.update({"sharpe": sh, "sharpe_kal": round(sh * sqrt(out["ses"] / yrs_eff / 252), 3), "lag_sharpe": lg["sharpe"], "lag_ret_k": lg["ret"], "lag_dd": lg["dd"], "lag_wr_t": lg["wr"],
                "mera_k": max(lg.values())})
    return out


def pair_of(v3, v4):
    """(мера пары, планка) по значениям двух стратегий; нет меры или Шарпа — (None, None)."""
    if v3["mera_k"] is None or v4["mera_k"] is None:
        return None, None
    mp = max(v3["mera_k"], v4["mera_k"])
    return mp, M.planka(mp, v3["sharpe"], v4["sharpe"])


def without_pair(ws, kr, key, year=YEAR):
    """{S3: значения, S4: значения, mera_pair, planka} без сессий года `year`; ws — {S3: wc, S4: wc} (сохранённые ряды close)."""
    v = {s: values_without(ws[s], kr, s, key, year) for s in K.STRATS}
    mp, pl = pair_of(v["S3"], v["S4"])
    return {**v, "mera_pair": mp, "planka": pl}


def from_k(r):
    """Значения из строки `vorota_k.csv` / `vorota_bd.csv` в том же виде: {S3: {ключ: число или None}, S4: …, mera_pair, planka}."""
    num = lambda x: None if x in ("", None) else float(x)  # noqa: E731
    out = {s: {k: num(r[f"{s}_{k}"]) for k in K.KEYS} for s in K.STRATS}
    return {**out, "mera_pair": num(r["mera_pair_k"]), "planka": None if r["planka_k"] == "" else int(float(r["planka_k"]))}


if __name__ == "__main__":
    assert pair_of({"mera_k": 0.4, "sharpe": 0.5}, {"mera_k": None, "sharpe": 0.5}) == (None, None)
    assert pair_of({"mera_k": 0.4, "sharpe": 0.5}, {"mera_k": 0.3, "sharpe": 0.1}) == (0.4, 1)
    print("OK")
