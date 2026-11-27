"""Счёт калибровки по всем ячейкам и сборка таблиц (CSV-текст детерминирован; `--check` сравнивает с файлами на диске)."""
from __future__ import annotations

import pandas as pd

from ..common import m17
from ..common.m17_table import WINDOWS
from . import calc, evalu, spec

TABLES = ("KAL_DEV.csv", "KAL_FULL.csv", "KAL_FULL_TICK.csv", "KAL_FULL_YEAR.csv", "KAL_C.csv", "KAL_SEL.csv", "KAL_OSN.csv")


def run_model(model: str) -> dict:
    """{(h, variant): калиброванные кадры по зёрнам} и {(h, 'KL0'): исходные} для модели."""
    raw = calc.load_raw(model)
    out = {(h, "KL0"): fr for (_, h), fr in raw.items()}
    for c in spec.cells_of(model):
        for v in c.variants:
            out[(c.h, v)] = calc.calibrate_cell(model, c.h, v, raw)
    return out


def _dev_rows(model: str, c: spec.Cell, R: dict) -> tuple:
    """Строки dev по вариантам ячейки, выбранный вариант и таблицы L (full) по вариантам."""
    rows, Ls = [], {}
    for v in c.variants:
        Ls[v] = evalu.pair_L(R[(c.h, "KL0")], R[(c.h, v)])
        rows.append({"model": model, "h": c.h, "variant": v} | evalu.check(Ls[v], c.h, "dev"))
    pick = evalu.choose({r["variant"]: r for r in rows})
    for r in rows:
        r["accepted"], r["selected"] = evalu.accepted(r), r["variant"] == pick
    return rows, pick, Ls


def pick_without_kl6b(rows: list) -> str:
    """Выбор по тому же правилу без КЛ6b (первая версия, до толкования (31))."""
    return evalu.choose({r["variant"]: r for r in rows if r["variant"] != "KL6b"})


def _osn_row(model: str, c: spec.Cell, R: dict, Ls: dict, pick: str) -> dict:
    """Основная спецификация ячейки (толкование (30)): исходный ряд, выбранный вариант, М17 и D1 dev и full до и после."""
    L = Ls[pick] if pick != "KL0" else evalu.pair_L(R[(c.h, "KL0")], R[(c.h, "KL0")])
    row = {"model": model, "label": c.label, "h": c.h, "series": c.key, "selected": pick}
    for w in ("dev", "full"):
        if w == "full" and model in spec.DEV_ONLY:  # ряд гибрида только на dev
            row |= {f"M17_full_KL0": float("nan"), "M17_full": float("nan"), "D1_full_KL0": float("nan"), "D1_full": float("nan"), "rel_full": float("nan")}
            continue
        d = evalu.check(L, c.h, w)
        row |= {f"M17_{w}_KL0": d["M17_KL0"], f"M17_{w}": d["M17"], f"D1_{w}_KL0": d["D1_KL0"], f"D1_{w}": d["D1"], f"rel_{w}": d["rel_pct"]}
    return row


def _full_rows(model: str, c: spec.Cell, Ls: dict, pick: str) -> tuple:
    full, tick, year = [], [], []
    for v, L in ({} if model in spec.DEV_ONLY else Ls).items():
        d = evalu.check(L, c.h, "full")
        full.append({"model": model, "label": c.label, "h": c.h, "variant": v, "selected": v == pick} | d)
        T = m17.per_ticker(L, ["a", "b"], WINDOWS["full"])
        tick += [{"model": model, "h": c.h, "variant": v, "ticker": t, "qlike": T.loc[t, "a"], "qlike_KL0": T.loc[t, "b"]} for t in T.index]
        yr, _ = m17.m17_by_year(L, ["a", "b"], WINDOWS["full"])
        year += [{"model": model, "h": c.h, "variant": v, "year": int(y), "M17": yr.loc[y, "a"], "M17_KL0": yr.loc[y, "b"]} for y in yr.index]
    return full, tick, year


def _c_rows(model: str, c: spec.Cell, R: dict) -> list:
    """Оценённые множители: среднее c по (год даты, бумага) для зерна 0, по вариантам."""
    out = []
    for v in c.variants:
        d = R[(c.h, v)][0]
        g = d.assign(year=d["date"].dt.year).groupby(["year", "ticker"])["c"].mean()
        out += [{"model": model, "h": c.h, "variant": v, "year": int(y), "ticker": t, "c": x} for (y, t), x in g.items()]
    return out


def build(models: list | None = None) -> tuple:
    """(таблицы-DataFrame по имени файла, ряды {(model, h, variant): кадры})."""
    acc = {k: [] for k in ("dev", "full", "tick", "year", "c", "sel", "osn")}
    series = {}
    for model in models or spec.models():
        R = run_model(model)
        series |= {(model,) + k: v for k, v in R.items()}
        for c in spec.cells_of(model):
            if not c.variants:
                acc["sel"].append({"model": model, "label": c.label, "h": c.h, "selected": "KL0", "selected_no_KL6b": "KL0", "changed": False, "note": "поправка уже включена в исходный прогноз"})
                acc["osn"].append(_osn_row(model, c, R, {}, "KL0"))
                continue
            dev, pick, Ls = _dev_rows(model, c, R)
            old = pick_without_kl6b(dev)
            f, t, y = _full_rows(model, c, Ls, pick)
            acc["dev"] += dev
            acc["full"] += f
            acc["tick"] += t
            acc["year"] += y
            acc["c"] += _c_rows(model, c, R)
            acc["sel"].append({"model": model, "label": c.label, "h": c.h, "selected": pick, "selected_no_KL6b": old, "changed": pick != old,
                               "note": "по правилу dev" if pick != "KL0" else "ни один вариант не принят"})
            acc["osn"].append(_osn_row(model, c, R, Ls, pick))
    names = dict(zip(TABLES, ("dev", "full", "tick", "year", "c", "sel", "osn")))
    return {n: pd.DataFrame(acc[k]) for n, k in names.items()}, series
