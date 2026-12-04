"""HARJ-ITOG2: ряды строк сравнения таблицы устойчивости (решение владельца 04.12.2026: базовая — K11.Jl15; K5.k1-N-W6, клетки второй планки и точные версии — строки сравнения).
Клетки круга (K5.k1-N-W6, K5.k1-W6 — `POD/K6`; K9.B60-W55; K10.Jlag-625) пересчитываются движком `harj_pod` (full и отдельный прогон 2019, с `f_nof` — «без фильтра») и сверяются с сохранёнными рядами
и числами `STUPENI.csv` до 1e-12. Формула 2.6 (K3.S1) — сохранённые ряды `data/regen/gl3v/HARJ/K3`, `ITOG/` (логарифмы, фильтра нет). Точные версии — готовые ряды проекта (`harj_itog.it_data.exact`), только full:
отдельного прогона 2019 у них нет."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_itog import it_data as ID, it_spec as IS
from models_v2.gl3v.harj_pod import pd_dvizhok as E, pd_spec as P

from . import i2_dannye as Dn, i2_metr as M, i2_spec as S

# (ключ, id в таблице, подпись, роль, источник, круг клетки)
VERSIONS = (
    ("K5.k1-N-W6", "K5.k1-N-W6", "K5.k1-N-W6 (корень, один скачок, непересекающиеся окна, 6 лет; прежняя базовая)", "сравнение", "cell", 6),
    ("K9.B60-W55", "K9.B60-W55", "K9.B60-W55 (степень 0.6, один скачок, окно 5.5 года; первой взяла вторую планку)", "сравнение", "cell", 9),
    ("K10.Jlag-625", "K10.Jlag-625", "K10.Jlag-625 (степень 0.625, скачки J и лаги 1, 5, 22; лучшая на уровне второй планки)", "сравнение", "cell", 10),
    ("EXACT", "по горизонтам: " + " / ".join(IS.EXACT_ID[h] for h in S.HORIZONS), "точные версии (" + " / ".join(IS.EXACT_ID[h] for h in S.HORIZONS) + ")", "сравнение", "exact", 0),
    ("K5.k1-W6", "K5.k1-W6", "K5.k1-W6 (корень, один скачок, пересекающиеся окна, 6 лет)", "справочно", "cell", 6),
    ("K3.S1", "K3.S1", "формула 2.6 по тикерам (логарифмы, пять скачков)", "справочно", "stored", 0),
)
EXACT_TOL = 5.1e-5  # `EXACT_M17` в образце округлены до четырёх знаков


def cell_of(n: int, cid: str) -> P.Cell:
    return next(c for c in P.read_cells(n) if c.id == cid)


def run_cell(c: P.Cell, p_full: pd.DataFrame) -> dict:
    """{('full'|'test', h): кадр движка с `f_nof`} — full 2017–2025 и отдельный прогон 2019."""
    dates, Z = p_full["date"].to_numpy(), {}
    for h in S.HORIZONS:
        Z[("full", h)], _ = Dn.capture(lambda h=h: E.forecast(p_full, c, h, "full"), dates)
        Z[("test", h)], _ = Dn.capture(lambda h=h: E.run_test(p_full, c, h), dates)
    return Z


def same_series(fr: pd.DataFrame, ref: pd.DataFrame) -> bool:
    """Ключи, rv, замены равны; f — до 1e-12 (относительно)."""
    if len(fr) != len(ref) or not (fr["date"].to_numpy() == pd.to_datetime(ref["date"]).to_numpy()).all() or not (fr["ticker"].to_numpy() == ref["ticker"].to_numpy()).all():
        return False
    rel = float(np.max(np.abs(fr["f"].to_numpy() / ref["f"].to_numpy() - 1.0)))
    return bool(np.array_equal(fr["rv"].to_numpy(), ref["rv"].to_numpy()) and (fr["repl"].to_numpy() == ref["repl"].to_numpy()).all() and rel <= S.TOL)


def control_cell(c: P.Cell, n: int, Z: dict) -> dict:
    """Сверка с сохранёнными рядами (full, тест 2019) и числами `POD/K<n>/STUPENI.csv` до 1e-12."""
    r = pd.read_csv(P.docs(n) / "STUPENI.csv").set_index("id").loc[c.id]
    ser, num = {}, {}
    for h in S.HORIZONS:
        ser[f"full.h{h}"] = same_series(Z[("full", h)], pd.read_parquet(P.series_path(c, h, "full", n)))
        ser[f"test.h{h}"] = same_series(Z[("test", h)], pd.read_parquet(P.test_path(c, h, n)))
        for k, v in (("full", M.m17(Z[("full", h)])), ("test2019", M.m17(Z[("test", h)], years=[S.TEST_YEAR]))):
            ref = float(r[f"{k}_h{h}"])
            num[f"{k}.h{h}"] = bool(abs(v - ref) <= S.TOL * max(1.0, abs(ref)))
    return {"ряды_равны": ser, "числа_STUPENI_равны": num, "ok": all(ser.values()) and all(num.values())}


def svod_numbers() -> pd.DataFrame:
    return pd.read_csv(IS.DOCS / "SVOD.csv", comment="#")


def stored_k3() -> dict:
    """Формула 2.6: сохранённые ряды full и отдельный прогон 2019 (`ITOG/K3.S1.T2019_h*.parquet`); числа сверены с `ITOG/SVOD.csv` до 1e-9."""
    Z = {}
    for h in S.HORIZONS:
        Z[("full", h)] = ID.cell(IS.FORMULA26, h, "full")
        Z[("test", h)] = pd.read_parquet(IS.OUT / f"{IS.T2019_ID[IS.F26_ID]}_h{h}.parquet")
    sv, ok = svod_numbers(), True
    for h in S.HORIZONS:
        d = sv[(sv["id"] == IS.F26_ID) & (sv["h"] == h)].iloc[0]
        ok &= abs(M.m17(Z[("full", h)]) - float(d["М17_full"])) <= 1e-9 and abs(M.m17(Z[("test", h)], years=[S.TEST_YEAR]) - float(d["2019_отдельный_прогон"])) <= 1e-9
    return Z, {"ok": bool(ok)}


def exact_series() -> tuple:
    """Точные версии: ряды full по горизонтам (без теста 2019); М17 сверены с `EXACT_M17` и `ITOG/SVOD.csv`."""
    Z = {("full", h): ID.exact(h, "full") for h in S.HORIZONS}
    sv = svod_numbers()
    ok = all(abs(M.m17(Z[("full", h)]) - IS.EXACT_M17[h]) <= EXACT_TOL and abs(M.m17(Z[("full", h)]) - float(sv[(sv["версия"] == "точная версия") & (sv["h"] == h)].iloc[0]["М17_full"])) <= 1e-9 for h in S.HORIZONS)
    return Z, {"ok": bool(ok)}


def load_all(p_full: pd.DataFrame) -> dict:
    """{ключ: {'Z': ряды, 'ctl': контроль, 'meta': (id, подпись, роль)}} по `VERSIONS`."""
    out = {}
    for key, vid, label, role, src, n in VERSIONS:
        if src == "cell":
            c = cell_of(n, key)
            Z = run_cell(c, p_full)
            ctl = control_cell(c, n, Z)
        elif src == "stored":
            Z, ctl = stored_k3()
        else:
            Z, ctl = exact_series()
        out[key] = {"Z": Z, "ctl": ctl, "meta": (vid, label, role)}
    return out
