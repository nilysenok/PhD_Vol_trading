"""Сборка всех чисел листа в один словарь: Ц0, М1–М6, бутстрап, два усреднения по годам, 2019 двумя способами, параметры и оценки."""
from __future__ import annotations

import csv
import hashlib

import numpy as np
import pandas as pd

from . import bootm, meas, params, spec, src
from . import obuch as rule


def code_sha() -> str:
    """sha256 кода листа (файлы пакета, кроме кэша): шапка отчёта, вместо регистрации (карточка §5)."""
    h = hashlib.sha256()
    for p in sorted(spec.ROOT.joinpath("models_v2/gl3v/harj22").glob("*.py")):
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def t2019() -> dict:
    """Число протокола «тест 2019» для N1 (только чтение `TAB/T2019/T2019.csv`; не регистрируется и не считается заново)."""
    with open(spec.T2019_CSV, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["series_id"] == spec.SERIES_ID and int(r["h"]) == spec.H]
    if len(rows) != 1:
        raise src.Stop(f"строк T2019 для {spec.SERIES_ID}: {len(rows)}, нужна одна")
    r = rows[0]
    return {"id": r["id"], "n": int(r["n"]), "qlike_m17": float(r["qlike_m17"]), "qlike_pool": float(r["qlike_pool"]), "diss_t35": float(r["diss_t35"]),
            "printed_pool": float(r["printed_pool"]) if r["printed_pool"] else None, "n_inputs": r["n_inputs"]}


def tab32() -> dict:
    """Итог таблицы 3.2 проекта (`TAB_ITOG_3.2.csv`, строка итога, столбец h = 22): число «итоговый», число строк n, «исправленный» (= М17 full). Только чтение."""
    with open(spec.TAB32, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["строка"] == spec.TAB32_ROW and r["столбец"] == spec.TAB32_COL]
    if len(rows) != 1:
        raise src.Stop(f"строк итога таблицы 3.2 ({spec.TAB32_ROW}, {spec.TAB32_COL}): {len(rows)}, нужна одна")
    r = rows[0]
    return {"itog": float(r["итоговый"]), "n": int(r["n"]), "m17": float(r["исправленный"]), "agg": r["агрегация"], "expl": r["объяснение"]}


def bitwise_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Побитно: ключи (date, ticker) и столбцы rv, f (int64-вид float64) двух кадров одной длины после сортировки по ключам."""
    a, b = (x.sort_values(["date", "ticker"]).reset_index(drop=True) for x in (a, b))
    if len(a) != len(b) or not (pd.to_datetime(a["date"]).to_numpy() == pd.to_datetime(b["date"]).to_numpy()).all() or not (a["ticker"].to_numpy() == b["ticker"].to_numpy()).all():
        return False
    return all(np.array_equal(a[c].to_numpy(dtype="float64").view("i8"), b[c].to_numpy(dtype="float64").view("i8")) for c in ("rv", "f"))


def same_2019(D: dict, t: dict) -> dict:
    """Год 2019 ряда full (сырой ряд, без `evalq.align`) против файла протокола «тест 2019» `T2019_DIR/<id>_h22.parquet` (столбцы date, ticker, rv, f_s0): побитно."""
    full = src._frame(D["files"]["full"])
    full = full[full["date"].dt.year == 2019]
    p = pd.read_parquet(spec.T2019_DIR / f"{t['id']}_h{spec.H}.parquet", columns=["date", "ticker", "rv", "f_s0"]).rename(columns={"f_s0": "f"})
    return {"n_series": len(full), "n_file": len(p), "bitwise": bitwise_equal(full, p), "file": f"{t['id']}_h{spec.H}.parquet"}


def compute(D: dict | None = None) -> dict:
    """Все числа листа. `D` — результат `src.load()` (Ц0 уже выполнен); Ц0 не выполнен — `src.Stop`."""
    D = src.load() if D is None else D
    L = D["full"]
    q = meas.tickers_q(L)
    lo = meas.loto(q)
    wy = meas.without_year(L)
    boots = bootm.run_all(L, D["m17_full"])
    y, t19 = meas.yearly(L), t2019()
    return {"D": D, "point": D["m17_full"], "q": q, "loto": lo, "without_year": wy, "crisis": meas.crisis_cuts(L), "yearly": y, "totals": meas.yearly_totals(L),
            "windows": meas.windows(L), "extra": meas.extra(L), "boots": boots, "case": bootm.case_of(boots[0]), "identity": bootm.unit_identity(L),
            "t2019": t19, "y2019_series": {"m17": float(y.loc[2019, "m17y"]), "pooled": float(y.loc[2019, "pooled"]), "n": int(y.loc[2019, "n_rows"])},
            "params": params.describe(int(L["ticker"].nunique())), "card_sha": src.sha256(spec.CARD), "code_sha": code_sha(),
            "weights": meas.weights(L), "tab32": tab32(), "same2019": same_2019(D, t19), "rule": rule.describe(int(params.n1_step()["cfg"]["k"]))}


def verdict(R: dict) -> dict:
    """Условия, при которых цель теряется (строго М17 > цели), и их счётчики — механически из чисел, без порогов вердикта (карточка §3)."""
    lost_t = [t for t, v in R["loto"].items() if meas.lose(v)]
    lost_y = [int(y) for y, v in R["without_year"].items() if meas.lose(v)]
    lost_w = [f"{w['from']}–{w['to']}" for w in R["windows"] if meas.lose(w["m17"])]
    return {"point_lost": meas.lose(R["point"]), "case": R["case"], "tickers": lost_t, "years": lost_y, "windows": lost_w}
