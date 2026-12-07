"""VIDY.csv / VIDY.md: виды P, O, PO рядом с действующей версией и с новой HAR-J (опора как прогноз). Вид НЕ выбирается (выбирает дирижёр по Л-033).

Строгое окно dev: цель ≤ 31.12.2021, ряд — геометрическое среднее зёрен ансамбля (`devcmp.m17_dev_of`). Знак: плюс — лучше действующей = (1 − Q_вид / Q_действ)·100.
Чтение А справочно — `lgbm_nhc.chtenie.m17(…, "A", "dev")`. Ширина таблиц md ≤ 60 знаков.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.lgbm_h1a import metrics
from models_v2.gl3v.lgbm_h1f import devcmp
from models_v2.gl3v.lgbm_nh1 import dev, spec, support
from models_v2.gl3v.lgbm_nhc import chtenie

YEARS = (2017, 2018, 2019, 2020, 2021)


def _geo_tp(ens: dict, tp: pd.DataFrame) -> pd.DataFrame:
    return metrics.geo(ens).merge(tp, on=["date", "ticker"], how="left", validate="one_to_one")


def row(label: str, ens: dict | None, geo: pd.DataFrame, acting_geo: pd.DataFrame) -> dict:
    """Строка таблицы: `geo` — ряд (date, ticker, rv, f, tp); `ens` — зёрна (None у HAR-J, у неё зёрен нет)."""
    L = evalq.align({"b": acting_geo[["date", "ticker", "rv", "f"]], "c": geo[["date", "ticker", "rv", "f"]]})
    tb = evalq.by_ticker(L, ["b", "c"], YEARS)
    m = metrics.m17(L, "c")
    r = {"вид": label, "m17": m, "k_deistv_pct": metrics.gain(L, "b", "c"), "bumag_luchshe": int((tb["c"] < tb["b"]).sum()),
         "m17_A_dev": chtenie.m17(geo, "A", "dev")["m17"]}
    for y in YEARS:
        r[f"g{y}"] = metrics.gain(L, "b", "c", [y])
    for s in spec.SEEDS:
        r[f"z{s}"] = metrics.m17(evalq.align({"c": ens[s][["date", "ticker", "rv", "f"]]}), "c") if ens else float("nan")
    return r


def build(out: Path | None = None) -> pd.DataFrame:
    out = Path(out or spec.OUT)
    act = devcmp.saved_dev(spec.BASE)["ens"]
    first = dev.load(spec.paths("P", out)["dev"])["tr_raw"][42][["date", "ticker", "tp"]]
    tp = first.drop_duplicates(["date", "ticker"])
    a_geo = _geo_tp(act, tp)
    rows = [row("действующая", act, a_geo, a_geo)]
    for vid in spec.VIDS:
        ens = dev.load(spec.paths(vid, out)["dev"])["ens"]
        rows.append(row(vid, ens, _geo_tp(ens, tp), a_geo))
    h = support.read(spec.OPORA / "OPORA_h1.parquet", pd.Timestamp("2022-01-01"))
    h = h[h["f"].notna()].merge(a_geo[["date", "ticker"]], on=["date", "ticker"], how="inner")
    h = h.assign(rv=h["rv"]).sort_values(["ticker", "date"]).reset_index(drop=True)
    rows.append(row("HAR-J", None, h[["date", "ticker", "rv", "f", "tp"]], a_geo))
    return pd.DataFrame(rows)


def md(df: pd.DataFrame) -> str:
    f = lambda v: "—" if pd.isna(v) else f"{v:+.2f}"  # noqa: E731
    t1 = ["| вид | М17 dev | к дейст.,% | бумаг | чт.А |", "|---|---|---|---|---|"]
    t2 = ["| вид | 2017 | 2018 | 2019 | 2020 | 2021 |", "|---|---|---|---|---|---|"]
    t3 = ["| вид | з42 | з43 | з44 |", "|---|---|---|---|"]
    for _, r in df.iterrows():
        t1.append(f"| {r['вид']} | {r['m17']:.6f} | {f(r['k_deistv_pct'])} | {r['bumag_luchshe']} | {r['m17_A_dev']:.6f} |")
        t2.append(f"| {r['вид']} | " + " | ".join(f(r[f"g{y}"]) for y in YEARS) + " |")
        t3.append(f"| {r['вид']} | " + " | ".join("—" if pd.isna(r[f"z{s}"]) else f"{r[f'z{s}']:.6f}" for s in spec.SEEDS) + " |")
    head = ("# h1 на новой опоре: виды P, O, PO (dev 2017–2021)\n\nМ17 dev строгое (цель ≤ 31.12.2021). Плюс — лучше действующей. «бумаг» — из 17 лучше действующей. "
            "Выбор вида — за дирижёром (Л-033).\n\n")
    return head + "\n".join(t1) + "\n\nПо годам, % к действующей:\n\n" + "\n".join(t2) + "\n\nПо зёрнам, М17:\n\n" + "\n".join(t3) + "\n"


def write(env=None, out: Path | None = None, docs: Path | None = None) -> int:
    df, docs = build(out), Path(docs or spec.DOCS)
    text = md(df)
    wide = [ln for ln in text.splitlines() if ln.startswith("|") and len(ln) > 60]
    if wide:
        raise ValueError(f"строки таблицы шире 60 знаков: {wide}")
    docs.mkdir(parents=True, exist_ok=True)
    df.to_csv(docs / "VIDY.csv", index=False)
    (docs / "VIDY.md").write_text(text, encoding="utf-8")
    print(text)
    return 0
