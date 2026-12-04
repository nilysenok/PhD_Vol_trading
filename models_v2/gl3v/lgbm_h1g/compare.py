"""Сравнение результата ворот OBA с открытой версией H1-5.VOL (на тех же ключах) и с базой F2f; NaN признаков диапазона по годам. Только существующие функции М17.

VOL — ряд `H1-5.VOL.full.s0.parquet` (опубликован воротами № 2); его М17 full обязан быть известным 0,364666 (сверка до расчёта кандидата, как у базы).
Эффект — в процентах, плюс = кандидат лучше (QLIKE ниже). Наборы ключей (date, ticker) кандидата, VOL и базы обязаны совпасть — иначе М17 несравнимы.
Все тексты строятся детерминированно из рядов: `--check` пересчитывает их и сверяет с записанными.
"""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.lgbm_h1f import score
from models_v2.gl3v.lgbm_h1g import spec

TOL = 5e-7
NAN_COLS = ["year", "n_rows", "nan_vol20", "nan_vol60", "nan_lx", "nan_lx5"]


def keys_of(frame: pd.DataFrame) -> set:
    return set(zip(frame["date"], frame["ticker"]))


def check_vol(vol: pd.DataFrame) -> float:
    """Известный ответ до расчёта кандидата: М17 full сохранённого ряда VOL своим чтением = 0,364666 (допуск 5e-7), строк в М17 — 39 488."""
    L = score.build_L(vol)
    m = score.m17_full(L)
    if abs(m - spec.VOL_M17_FULL) > TOL or len(L) != spec.VOL_ROWS:
        raise ValueError(f"ряд VOL full: М17 {m:.7f}, строк {len(L)} ≠ известные {spec.VOL_M17_FULL}, {spec.VOL_ROWS}")
    return m


def nan_table(feat: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    """По годам даты: строк ряда и число строк с NaN каждого признака (строки ряда = пары (date, ticker) ворот)."""
    m = series[["date", "ticker"]].merge(feat, on=["date", "ticker"], how="left", validate="one_to_one")
    g = pd.DataFrame({"year": m["date"].dt.year, "n_rows": 1, **{f"nan_{c}": m[c].isna().astype(int) for c in ("vol20", "vol60", "lx", "lx5")}})
    return g.groupby("year", as_index=False).sum()[NAN_COLS]


def build(series: pd.DataFrame, vol: pd.DataFrame, base: pd.DataFrame, feat: pd.DataFrame) -> dict:
    """{показатель: значение}: М17 full кандидата, VOL, базы; эффекты, %; числа строк; таблица NaN по годам (`nan`)."""
    if not (keys_of(series) == keys_of(vol) == keys_of(base)):
        raise ValueError("наборы строк кандидата, VOL и базы F2f различаются — М17 несравнимы")
    Lc, Lv, Lb = (score.build_L(x) for x in (series, vol, base))
    mc, mv, mb = (score.m17_full(x) for x in (Lc, Lv, Lb))
    return {"m17_full_cand": mc, "m17_full_vol": mv, "m17_full_base": mb, "effect_vs_vol_pct": 100 * (mv - mc) / mv,
            "effect_vs_base_pct": 100 * (mb - mc) / mb, "n_rows_cand": len(Lc), "n_rows_vol": len(Lv), "n_rows_base": len(Lb),
            "n_pairs": len(keys_of(series)), "nan": nan_table(feat, series)}


def to_csv(r: dict) -> str:
    return "key,value\n" + "".join(f"{k},{r[k]!r}\n" for k in r if k != "nan")


def nan_csv(r: dict) -> str:
    return r["nan"].to_csv(index=False, lineterminator="\n")


def to_md(r: dict, name: str) -> str:
    t = r["nan"]
    tot = t[NAN_COLS[1:]].sum()
    rows = "".join("| " + " | ".join(str(int(v)) for v in row) + " |\n" for row in t[NAN_COLS].itertuples(index=False))
    rows += "| все | " + " | ".join(str(int(v)) for v in tot) + " |\n"
    return (f"# {name}: сравнение с H1-5.VOL и базой F2f на одних и тех же ключах\n\n"
            f"Ключей (date, ticker): {r['n_pairs']}; строк в М17 (RV > 0): кандидат {r['n_rows_cand']}, VOL {r['n_rows_vol']}, база {r['n_rows_base']}.\n\n"
            f"| ряд | М17 full |\n|---|---|\n| {name} | {r['m17_full_cand']:.6f} |\n| H1-5.VOL | {r['m17_full_vol']:.6f} |\n| F2f (база) | {r['m17_full_base']:.6f} |\n\n"
            f"Эффект (плюс — кандидат лучше): к VOL {r['effect_vs_vol_pct']:+.3f} %, к базе F2f {r['effect_vs_base_pct']:+.3f} %. Одно открытие; версии между собой не отбираются.\n\n"
            f"## Строки ряда с NaN признака, по годам даты\n\n| год | строк | NaN vol20 | NaN vol60 | NaN lx | NaN lx5 |\n|---|---|---|---|---|---|\n{rows}\n"
            f"NaN обрабатывает LightGBM (дерево обращается с пропуском само); строки не отбрасываются.\n")
