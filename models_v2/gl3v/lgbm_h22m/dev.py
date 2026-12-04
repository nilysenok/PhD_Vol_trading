"""`--dev`: счёт dev (t⁺ ≤ 2021-12-31) обеих версий `.K` с исправленным календарём и прежних версий (тот же код, прежний календарь — вложение), разложение разности М17.

Это не отбор: версия одна (правило календаря записано до счёта). Пишет: dev-ряды `data/regen/gl3v_lgbm/h22m/<K>.h22.dev.parquet` и таблицу `DEV_RAZLOZHENIE.csv` в каталоге версии.
Разложение по годам даты d: строк получили дату цели / потеряли / сменили дату / сменили категорию, строк с изменённым прогнозом, строки K1 (получили / потеряли), М17 по годам.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22f import frame as F
from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22m import pipeline
from models_v2.gl3v.lgbm_h22m import window as W


def write_dev_series(paths: W.Paths, o: dict) -> None:
    D = o["e"].D
    df = D[["date", "ticker", "rv"]].assign(f=o["f"], tcal=o["tcal"], tpan=o["tp"])
    if o["g2"] is not None:
        df["g2"] = o["g2"]
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(paths.dev_series, index=False)


def flags(old: dict, new: dict) -> dict:
    """Булевы маски строк: что изменилось между прежним календарём и исправленным."""
    to, tn, co, cn = old["tcal"], new["tcal"], old["tcat"], new["tcat"]
    no, nn = np.isnat(to), np.isnat(tn)
    r = {"получили_дату_цели": no & ~nn, "потеряли_дату_цели": ~no & nn, "сменили_дату_цели": ~no & ~nn & (to != tn), "сменили_категорию": (co >= 0) & (cn >= 0) & (co != cn),
         "прогноз_изменён": old["f"] != new["f"]}
    if old["g2"] is not None:
        r["получили_K1"], r["потеряли_K1"] = (old["g2"] == 0) & (new["g2"] > 0), (old["g2"] > 0) & (new["g2"] == 0)
    return r


def decompose(old: dict, new: dict) -> pd.DataFrame:
    """Таблица по годам даты d (2017–2021) и «всего»: счётчики `flags` и М17 прежний / исправленный / разность (плюс — исправленный лучше)."""
    D = new["e"].D
    if not D[["date", "ticker"]].equals(old["e"].D[["date", "ticker"]]):
        raise SystemExit("отказ: ключи кадров прежнего и исправленного календаря не совпали")
    fl, yr, rows = flags(old, new), D["date"].dt.year.to_numpy(), []
    for y in list(run.YEARS_DEV) + ["всего"]:
        m = np.ones(len(D), bool) if y == "всего" else yr == y
        ys = run.YEARS_DEV if y == "всего" else (y,)
        qo, qn = run.m17_of(D, old["f"], ys), run.m17_of(D, new["f"], ys)
        r = {"год_даты_d": y, "строк": int(m.sum())} | {k: int((v & m).sum()) for k, v in fl.items()} | {"M17_прежний": qo, "M17_исправленный": qn, "M17_разность_прежний_минус_исправленный": qo - qn}
        if y == "всего":
            r |= {"M17_база_прежняя": run.m17_of(D, old["S"]["ENS"], run.YEARS_DEV), "M17_база_исправленная": run.m17_of(D, new["S"]["ENS"], run.YEARS_DEV)}
        rows.append(r)
    return pd.DataFrame(rows)


def main(root, pathsd: dict) -> int:
    P = F.read_panel(root, W.DEV)
    F3 = F.read_f3(root, W.DEV)
    for name, paths in pathsd.items():
        cand = paths.cand
        old = pipeline.build(root, W.DEV, cand, "old", P=P, F3=F3)
        new = pipeline.build(root, W.DEV, cand, "pit", P=P, F3=F3, cal_file=paths.cal_file)
        if new["tp"].max() > W.CUT_DEV.to_datetime64() or new["e"].D["date"].max() > W.CUT_DEV:
            raise SystemExit("отказ: строка с t⁺ или датой позже 31.12.2021")
        write_dev_series(paths, new)
        t = decompose(old, new)
        paths.doc_dir.mkdir(parents=True, exist_ok=True)
        t.to_csv(paths.table, index=False)
        a = t[t["год_даты_d"] == "всего"].iloc[0]
        print(f"{name}: М17 dev прежний {a['M17_прежний']:.6f} → исправленный {a['M17_исправленный']:.6f} (разность {a['M17_разность_прежний_минус_исправленный']:+.6f}); "
              f"получили дату цели {a['получили_дату_цели']}, сменили дату {a['сменили_дату_цели']}, сменили категорию {a['сменили_категорию']}, прогноз изменён {a['прогноз_изменён']} из {a['строк']}")
        if "получили_K1" in a:
            print(f"  K1: получили {a['получили_K1']}, потеряли {a['потеряли_K1']}")
    return 0
