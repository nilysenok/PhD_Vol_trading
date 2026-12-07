"""Выходные таблицы H5-T1 и сводная T19_NH (csv + md ≤ 60 знаков), по бумагам — отдельным файлом."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.lgbm_nht import h5run as R
from models_v2.gl3v.lgbm_t19 import score

GOALS = {"h1": 0.284, "h5": 0.372, "h22": 0.445}
OLD_H5 = 0.386889  # прежнее H5-7.SREZ (T19.md / ITOG.md; обучение t⁺ ≤ 2016, КЛ1 по другой модели) — строка сравнения


def write_h5(rows: list, series: dict, grid: pd.DataFrame) -> None:
    """T19_NH_H5.csv (строки теста, число открытий), ряды по зёрнам, по бумагам."""
    R.DATA.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df["openings_distinct"] = len(series)
    df.to_csv(R.DOC / "T19_NH_H5.csv", index=False)
    by = []
    for name, frames in series.items():
        for s, f in zip(R.SEEDS, frames):
            f[["date", "ticker", "rv", "f", "F", "G", "w"]].to_parquet(R.DATA / f"H5-T1.{name}.test.s{s}.parquet")
        L = score.loss_rows([f[["date", "ticker", "rv"]].assign(f=f["G"]) for f in frames], "loss")
        by.append(score.m17(L)[3].reset_index().assign(point=name))
    pd.concat(by).rename(columns={"point": "version"}).to_csv(R.DOC / "T19_NH_BY_TICKER_H5.csv", index=False)


def row(h: str, version: str, window: str, val, test, note: str = "") -> dict:
    g = GOALS[h]
    return {"h": h, "version": version, "train_window": window, "val_2018": val, "test_2019": test, "goal": g,
            "dev_pct": None if test is None else round(score.vs_goal_pct(test, g), 2), "note": note}


def fmt(x) -> str:
    return "—" if x is None or pd.isna(x) else f"{x:.4f}".replace(".", ",")


def md(rows: list) -> str:
    """Таблица ≤ 60 знаков: горизонт / версия / вал. 2018 / тест 2019 / цель / откл. %."""
    out = ["| h | версия | вал.18 | тест19 | цель | откл.% |", "|---|---|---|---|---|---|"]
    for r in rows:
        dv = "—" if r["dev_pct"] is None else f"{r['dev_pct']:+.1f}".replace(".", ",")
        out.append(f"| {r['h']} | {r['version']} | {fmt(r['val_2018'])} | {fmt(r['test_2019'])} | {fmt(r['goal'])[:5]} | {dv} |")
    return "\n".join(out) + "\n"
