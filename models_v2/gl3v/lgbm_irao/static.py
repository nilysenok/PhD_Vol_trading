"""Проверки без обучения: применение исключения (Г6), где лежат пары (Г3), границы бинов (Г7), строки IRAO с дефектом вне правила (Г8), выход 2020 за диапазон обучения.

Запуск: `python3 -W ignore -m models_v2.gl3v.lgbm_irao.static --data-root R`; таблицы — `docs/plany/lgbm/irao/*.csv`. Только dev.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.lgbm_h22t import rjady, reglam as rg
from models_v2.gl3v.lgbm_irao import probe as P
from models_v2.gl3v.lgbm_irao import variants as V

REPO = Path(__file__).resolve().parents[3]
DOC = REPO / "docs/plany/lgbm/irao"
KEYF = ("rv_d", "rv_w", "rv_2w", "rv_m", "rv_q")


def application(root, w: tuple) -> pd.DataFrame:
    """Г6 и Г3: по шагам число строк fit до / после, где лежат 23 пары, побитное равенство остальных строк, сверка с n_fit фактических обучений (NOES и F3x)."""
    pr, X, y, cols, excl = w
    rows = []
    for Y in rg.YEARS:
        fit, es, test = P.split(pr, Y)
        fx = rg.drop_defect(fit, excl)
        rest = fit[~excl[fit]]
        noes = json.loads((Path(root) / load.T3 / "T3c3.NOES.h22.s42.json").read_text())["steps"]
        noes_n = next(s["n_fit"] for s in noes if s["year"] == Y)
        fxj = next(Path(rjady.OUT).glob(f"F3x.h22.s42.y{Y}.*.json"))
        fxm = json.loads(fxj.read_text())
        rows.append({"год_шага": Y, "n_fit_всего": len(fit), "n_fit_без_пар": len(fx), "разность": len(fit) - len(fx), "пар_в_fit": int(excl[fit].sum()), "пар_в_блоке_Y-1": int(excl[es].sum()),
                     "пар_в_тесте": int(excl[test].sum()), "порядок_и_индексы_прочих_равны": bool(np.array_equal(fx, rest)),
                     "X_прочих_побитно": bool(np.array_equal(X[fx], X[rest])), "y_прочих_побитно": bool(np.array_equal(y[fx], y[rest])),
                     "n_fit_NOES_json": noes_n, "n_fit_F3x_json": fxm["n_fit"], "n_def_в_json_F3x": fxm["n_defect_in_fit_split"], "доля_пар_в_fit_%": round(100 * 23 / len(fit), 3),
                     "max_tp_fit": str(pr.loc[fit, "tp"].max().date()), "граница_PIT": f"{Y - 2}-12-31"})
    return pd.DataFrame(rows)


def keys_vs_pary(w: tuple) -> dict:
    """Ключи исключённых строк = (бумага, дата t) из PARY (h22), цель каждой строки — «дата_цели» из PARY."""
    pr, _, _, _, excl = w
    d = pd.read_csv(rg.PARY)
    d = d[d["горизонт"] == 22]
    a = pr[excl][["ticker", "date", "tp"]].assign(date=lambda t: t["date"].dt.strftime("%Y-%m-%d"), tp=lambda t: t["tp"].dt.strftime("%Y-%m-%d"))
    b = d[["бумага", "дата_t", "дата_цели"]].rename(columns={"бумага": "ticker", "дата_t": "date", "дата_цели": "tp"})
    m = a.merge(b, on=["ticker", "date", "tp"], how="outer", indicator=True)
    return {"в_панели": len(a), "в_PARY": len(b), "совпало_полностью": int((m["_merge"] == "both").sum()), "только_одна_сторона": int((m["_merge"] != "both").sum())}


def nbins(X, y, idx) -> list:
    ds = lgb.Dataset(X[idx], label=y[idx], params={"verbose": -1})
    ds.construct()
    return [ds.feature_num_bin(j) for j in range(X.shape[1])]


def bins(w: tuple, Y: int = 2020) -> pd.DataFrame:
    """Г7: число признаков, у которых число бинов отличается от полной выборки, для B (23 пары), E (вес 0: бины те же), случайных R0…R3 и одной строки S0."""
    pr, X, y, cols, excl = w
    fit, _, _ = P.split(pr, Y)
    base, rows = nbins(X, y, fit), []
    for nm in ("B", "E", "C", "D", "R0", "R1", "R2", "R3", "S0", "Q", "I"):
        drop, _ = V.rows_of(nm, pr, X, y, cols, excl, fit)
        use = fit if drop is None else fit[~np.isin(fit, drop)]
        nb = nbins(X, y, use)
        diff = [c for c, a, b in zip(cols, base, nb) if a != b]
        rows.append({"вариант": nm, "признаков_с_иным_числом_бинов": len(diff), "из_них_rv_*": ", ".join(c for c in diff if c.startswith("rv"))[:80]})
    return pd.DataFrame(rows)


def defect_rows(w: tuple, Y: int = 2020) -> pd.DataFrame:
    """Г8: строки IRAO вне 23 пар, у которых признаки несут дефект (цена без поправки в окне длиннее 22 сессий): rv_q выше 0,05 при медиане по панели ~0,0005."""
    pr, X, y, cols, excl = w
    fit, _, _ = P.split(pr, Y)
    ir = (pr["ticker"] == "IRAO").to_numpy()
    q = X[:, cols.index("rv_q")]
    sel = ir & (q > 0.05) & ~excl & np.isin(np.arange(len(pr)), fit)
    d = pr[sel]
    return pd.DataFrame([{"строк_вне_правила_с_rv_q>0,05": int(sel.sum()), "первая_дата": str(d["date"].min().date()), "последняя_дата": str(d["date"].max().date()),
                          "медиана_rv_q_панели": float(np.median(q[fit])), "max_rv_q_прочих_бумаг": float(q[fit][~ir[fit]].max()), "ln_y_среднее_этих_строк": float(np.log(d["y"]).mean())}])


def range_share(w: tuple, Y: int = 2020) -> pd.DataFrame:
    """Какая доля строк теста 2020-02…04 (по дате цели) выходит за диапазон признаков обучения шага (без дефектных строк IRAO ≤ 30.06.2015) — по каждому из признаков уровня RV."""
    pr, X, y, cols, excl = w
    fit, _, test = P.split(pr, Y)
    ir15, _ = V.rows_of("I", pr, X, y, cols, excl, fit)
    clean = fit[~np.isin(fit, ir15)]
    m04 = P.mask_0204(pr, test)
    rows = []
    for c in ("rv", "rv_d", "rv_w", "rv_2w", "rv_m", "rv_q", "rv_annualized"):
        j, hi = cols.index(c), X[clean, cols.index(c)].max()
        t = X[test, j]
        rows.append({"признак": c, "max_обучения_без_дефекта": float(hi), "доля_2020-02…04_выше_max_%": round(100 * float((t[m04] > hi).mean()), 1), "доля_остального_2020_выше_max_%": round(100 * float((t[~m04] > hi).mean()), 1),
                     "max_теста_2020-02…04": float(t[m04].max()), "строк_обучения_выше_99,9_перцентиля": int((X[clean, j] > np.quantile(X[clean, j], 0.999)).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    a = ap.parse_args()
    w = rjady.world(a.data_root)
    DOC.mkdir(parents=True, exist_ok=True)
    for nm, df in (("G6_primenenie", application(a.data_root, w)), ("G7_biny", bins(w)), ("G8_stroki_IRAO", defect_rows(w)), ("G_diapazon_2020", range_share(w))):
        df.to_csv(DOC / f"{nm}.csv", index=False)
        print(f"== {nm}\n{df.to_string(index=False)}")
    print("== ключи vs PARY", keys_vs_pary(w))


if __name__ == "__main__":
    main()
