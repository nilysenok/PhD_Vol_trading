"""Сборка всех чисел листа в один словарь: Ц0, М1–М6, бутстрап, два усреднения по годам, 2019 двумя способами, параметры и оценки."""
from __future__ import annotations

import csv
import hashlib

from . import bootm, meas, params, spec, src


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


def compute(D: dict | None = None) -> dict:
    """Все числа листа. `D` — результат `src.load()` (Ц0 уже выполнен); Ц0 не выполнен — `src.Stop`."""
    D = src.load() if D is None else D
    L = D["full"]
    q = meas.tickers_q(L)
    lo = meas.loto(q)
    wy = meas.without_year(L)
    boots = bootm.run_all(L, D["m17_full"])
    y = meas.yearly(L)
    return {"D": D, "point": D["m17_full"], "q": q, "loto": lo, "without_year": wy, "crisis": meas.crisis_cuts(L), "yearly": y, "totals": meas.yearly_totals(L),
            "windows": meas.windows(L), "extra": meas.extra(L), "boots": boots, "case": bootm.case_of(boots[0]), "identity": bootm.unit_identity(L),
            "t2019": t2019(), "y2019_series": {"m17": float(y.loc[2019, "m17y"]), "pooled": float(y.loc[2019, "pooled"]), "n": int(y.loc[2019, "n_rows"])},
            "params": params.describe(int(L["ticker"].nunique())), "card_sha": src.sha256(spec.CARD), "code_sha": code_sha()}


def verdict(R: dict) -> dict:
    """Условия, при которых цель теряется (строго М17 > цели), и их счётчики — механически из чисел, без порогов вердикта (карточка §3)."""
    lost_t = [t for t, v in R["loto"].items() if meas.lose(v)]
    lost_y = [int(y) for y, v in R["without_year"].items() if meas.lose(v)]
    lost_w = [f"{w['from']}–{w['to']}" for w in R["windows"] if meas.lose(w["m17"])]
    return {"point_lost": meas.lose(R["point"]), "case": R["case"], "tickers": lost_t, "years": lost_y, "windows": lost_w}
