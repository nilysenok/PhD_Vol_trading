"""Сборка T19: М17 теста 2019 (отдельный прогон, 4 284 строки) по версиям, известный ответ (размороженный протокол против записанных dev-рядов и ITOG_2019.csv), воспроизводимость, разбор хвоста, журнал чтений.

Читает ряды `data/regen/gl3v_lgbm/t19/` и сохранённые dev-ряды с предикатом `date < 2019-12-31`; цель последних сессий года — RV панели ≤ 2020-02-10 (`cut.read_target_ext`, только как цель строк 2019 года).
`docs/plany/lgbm/itog/ITOG_2019.csv` — строки 2019 общего ряда (полный год, 4 284 строки): известный ответ размороженного протокола, допуск 1e-9.
Выход: `docs/plany/lgbm/t19/T19.csv`, `T19_BY_TICKER.csv`, `T19_CHECKS.csv`, `T19_TAIL.csv`, `T19.md`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h1f import pipe
from models_v2.gl3v.lgbm_h22k import layer
from models_v2.gl3v.lgbm_t19 import cut, h1, h5, h22, k1, repro, score, tail

ROOT = Path(__file__).resolve().parents[3]
DOC, DATA = ROOT / "docs/plany/lgbm/t19", ROOT / "data/regen/gl3v_lgbm"
GOALS = {1: 0.284, 5: 0.372, 22: 0.445}
HOW = {1: "geo", 5: "loss", 22: "loss"}  # свёртка зёрен: h1 — QLIKE ряда геометрического среднего (H1A/H1B/H1F, ITOG); h5 — среднее потерь зёрен (UPR8, ITOG); h22 — один ряд
KEY = ["date", "ticker"]


def maxdln(a: pd.DataFrame, b: pd.DataFrame) -> tuple:
    """(max |Δ ln f| нашего ряда a против опорного b на ключах a, число ключей a); ключа нет в b — inf."""
    m = a[KEY + ["f"]].merge(b[KEY + ["f"]], on=KEY, how="left", suffixes=("", "_r"))
    if m["f_r"].isna().any():
        return float("inf"), len(m)
    return float(np.abs(np.log(m["f"]) - np.log(m["f_r"])).max()), len(m)


def on_keys(ref: pd.DataFrame, mine: pd.DataFrame) -> pd.DataFrame:
    return mine[KEY].merge(ref, on=KEY, how="left", validate="one_to_one")


def y19(d: pd.DataFrame) -> pd.DataFrame:
    return d[pd.to_datetime(d["date"]).dt.year == cut.Y_TEST].reset_index(drop=True)


def h1_items(ext: Path, log: list, chk: list) -> list:
    out = []
    for name in ("H1-5.VOL", "H1-5.OBA"):
        c = h1.cand(name)
        parts = h1.load_parts(c)
        rd = lambda p, cols: cut.read_dated(p, cols, log=log)  # noqa: E731
        rf = ["date", "ticker", "rv", "f"]
        sv = {"chain": {s: rd(DATA / f"h1a/{c.chain}.s{s}.parquet", rf) for s in cut.SEEDS},
              "raw": {s: rd(DATA / f"h1b/{c.tr}.s{s}.parquet", rf) for s in cut.SEEDS},
              "es": {s: rd(DATA / f"h1b/{c.tr}.es.s{s}.parquet", ["date", "ticker", "rv", "f_es", "step"]) for s in cut.SEEDS}}
        ref = pipe.combine(sv["chain"], sv["raw"], sv["es"])
        a, b = h1.assemble(parts, "a"), h1.assemble(parts, "b")
        for part, mine, refp in (("цепочка K1p", a["chain"], {s: y19(d) for s, d in sv["chain"].items()}), ("TR+K1p (а)", a["tr_k1p"], {s: y19(d) for s, d in ref["tr_k1p"].items()}),
                                 ("ансамбль (а)", a["ens"], {s: y19(d) for s, d in ref["ens"].items()})):
            d = max(maxdln(mine[s], refp[s])[0] for s in cut.SEEDS)
            chk.append({"check": f"{name} {part}: отдельный (размороженный по построению) против dev-ряда", "max_dln": d, "n": len(mine[42]), "ok": d == 0.0})
        same = [on_keys(y19(ref["ens"][s]), a["ens"][s]) for s in cut.SEEDS]
        out += [{"version": name, "variant": "а (финальная TR на 2014–2018)", "h": 1, "frames": [a["ens"][s] for s in cut.SEEDS], "same": same, "itog": name},
                {"version": name, "variant": "б (без дообучения на 2018)", "h": 1, "frames": [b["ens"][s] for s in cut.SEEDS], "same": same, "itog": None}]
    return out


def h5_item(ext: Path, log: list, chk: list) -> list:
    raw = h5.load_raw()
    for s in cut.SEEDS:
        ref = cut.read_dated(ext / f"data/regen/gl3v/UPR8/{h5.ID}_dev_s{s}.parquet", ["date", "ticker", "rv", "f"], log=log)
        d, n = maxdln(raw[s], ref)
        chk.append({"check": f"{h5.ID} сырой прогноз зерно {s} 2017–2019 против dev-ряда UPR8", "max_dln": d, "n": n, "ok": d == 0.0})
    fr, live = h5.calibrated(raw, True), h5.calibrated(raw, False)
    chk.append({"check": f"{h5.ID} замороженный КЛ1 по зёрнам", "max_dln": float("nan"), "n": 0, "ok": True, "note": json.dumps({s: round(v, 6) for s, v in h5.factor_of(raw).items()})})
    pairs = y19(raw[cut.SEEDS[0]])[["date", "ticker", "tp"]]
    return [{"version": h5.ID, "variant": "КЛ1 заморожена на 2018-12-31", "h": 5, "frames": [fr[s] for s in cut.SEEDS], "same": [live[s] for s in cut.SEEDS], "itog": h5.ID, "pairs": pairs}]


def h22_items(ext: Path, log: list, chk: list) -> list:
    fresh = h22.fresh()
    P, ext_rows = h22.read_panel(ext, log), h22.read_targets(ext, log)
    days, exp = h22.calendar(ext, log)
    D = h22.build_frame(ext, P, fresh, log, ext_rows)
    Ds = h22.build_frame(ext, P, None, log, ext_rows)  # сохранённые dev-ряды (известный ответ)
    for col in ("f3", "mon"):
        d, n = maxdln(D[KEY + [col]].rename(columns={col: "f"}), Ds[KEY + [col]].rename(columns={col: "f"}))
        chk.append({"check": f"h22 {col}: заново обученный шаг 2019 против сохранённого dev-ряда", "max_dln": d, "n": n, "ok": d == 0.0})
    e, ens = h22.ens(D, P, days, exp, True)
    _, ens_live = h22.ens(D, P, days, exp, False)
    g2 = k1.g2(ext, e, P, log)
    k1f, k1_live = layer.apply(ens, g2), layer.apply(ens_live, g2)
    refs = {"H22-11.ENS": DATA / "h22c/MON_ALL.h22.dev.parquet", "H22-18.ENSK1": DATA / "h22k/H22-18.ENSK1.h22.dev.parquet"}
    out, m = [], (D["date"].dt.year == cut.Y_TEST).to_numpy()
    for name, fz, lv in (("H22-11.ENS", ens, ens_live), ("H22-18.ENSK1", k1f, k1_live)):
        ref = cut.read_dated(refs[name], ["date", "ticker", "rv", "f"], log=log)
        d, n = maxdln(D[KEY].assign(f=lv), ref)
        chk.append({"check": f"{name}: размороженный (PIT внутри 2019) против dev-ряда", "max_dln": d, "n": n, "ok": d == 0.0})
        base = D.loc[m, ["date", "ticker", "rv"]]
        out.append({"version": name, "variant": "слои заморожены на 2018-12-31", "h": 22, "frames": [base.assign(f=fz[m])], "same": [base.assign(f=lv[m])], "itog": name, "pairs": D.loc[m, KEY + ["tp"]]})
    return out


def row_of(it: dict, itog: dict, chk: list, tails: list, dates: list) -> tuple:
    """(строка T19.csv, таблица по бумагам); проверки: строк 4 284, известный ответ против ITOG_2019.csv (допуск 1e-9)."""
    how = HOW[it["h"]]
    v, pool, n, tab = score.m17(score.loss_rows(it["frames"], how))
    vs = score.m17(score.loss_rows([f[["date", "ticker", "rv", "f"]] for f in it["same"]], how))[0]
    g, ref = GOALS[it["h"]], itog.get(it["itog"], float("nan"))
    chk.append({"check": f"{it['version']} {it['variant']}: строк теста = {cut.N_TEST}", "max_dln": float("nan"), "n": n, "ok": n == cut.N_TEST})
    if it["itog"] in itog:  # у H1-5.OBA общего ряда full нет (ворота full не открывались)
        chk.append({"check": f"{it['version']} {it['variant']}: строки 2019 общего ряда (размороженный) против ITOG_2019.csv, допуск 1e-9", "max_dln": vs - ref, "n": n, "ok": tail.matches(vs, ref)})
    if "pairs" in it:
        tails += [tail.table_row(it["version"], "заморожено (отдельный прогон)", it["frames"], it["pairs"], how), tail.table_row(it["version"], "размороженный общий ряд", it["same"], it["pairs"], how)]
        dates.append(tail.date_table(it["version"], it["frames"], it["pairs"], how))
    row = {"version": it["version"], "variant": it["variant"], "h": it["h"], "n_rows": n, "m17_t19": round(v, 9), "pool": round(pool, 9), "m17_common_same_rows": round(vs, 9),
           "m17_seed_loss_mean": round(score.m17(score.loss_rows(it["frames"], "loss"))[0], 9),
           "m17_common_full_year_itog": ref, "delta_common_vs_itog": vs - ref, "goal": g, "vs_goal_pct": round(score.vs_goal_pct(v, g), 2),
           "bar_plus5": round(score.bar(g, "5"), 6), "bar_plus2": round(score.bar(g, "2"), 6), "bar_goal": g,
           "level": next((n_ for k, n_ in (("0", "цель"), ("2", "+2 %"), ("5", "+5 %")) if v <= score.bar(g, k)), "вне +5 %")}
    return row, tab.reset_index().assign(version=it["version"], variant=it["variant"])


def run(ext: Path = cut.EXT) -> int:
    log, chk, rows, by, tails, dates = [], [], [], [], [], []
    items = h1_items(ext, log, chk) + h5_item(ext, log, chk) + h22_items(ext, log, chk)
    itog = pd.read_csv(ROOT / "docs/plany/lgbm/itog/ITOG_2019.csv").set_index("id")["view_a_m17"].to_dict()
    for it in items:
        r, t = row_of(it, itog, chk, tails, dates)
        rows.append(r)
        by.append(t)
    chk += repro.h1_rows() + repro.h5_rows() + repro.h22_rows(h22.OUT)
    jl = [json.loads(x) for x in (h1.OUT / "READS.jsonl").read_text().splitlines()]
    reads = [r for j in jl for r in j["reads"]] + log
    bad = cut.reads_problems(reads)
    mx = max(pd.read_parquet(p)["date"].max() for p in h1.OUT.glob("*.t19.s*.parquet"))
    tg = [r for r in reads if isinstance(r, dict) and r.get("target_only")]
    chk.append({"check": "G4: журнал чтений и ряды: max date ≤ 2019-12-30; чтения цели ≤ 2020-02-10 только date/ticker/rv", "max_dln": float("nan"), "n": len(reads), "ok": not bad and pd.Timestamp(mx) <= cut.LAST and len(tg) > 0,
                "note": f"max date рядов {pd.Timestamp(mx).date()}; нарушений {len(bad)}; чтений цели {len(tg)}, max {max(r['max_date'] for r in tg)}"})
    DOC.mkdir(parents=True, exist_ok=True)
    R, C, B, T = pd.DataFrame(rows), pd.DataFrame(chk), pd.concat(by), pd.DataFrame(tails)
    R.to_csv(DOC / "T19.csv", index=False)
    B.to_csv(DOC / "T19_BY_TICKER.csv", index=False)
    C.to_csv(DOC / "T19_CHECKS.csv", index=False)
    T.to_csv(DOC / "T19_TAIL.csv", index=False)
    pd.concat(dates).to_csv(DOC / "T19_TAIL_BY_DATE.csv", index=False)
    from models_v2.gl3v.lgbm_t19 import render
    (DOC / "T19.md").write_text(render.md(R, C, B, T), encoding="utf-8")
    print(R.to_string())
    print(T.to_string())
    print(C[["check", "max_dln", "n", "ok"]].to_string())
    return 0 if C["ok"].all() else 1


def main(ext: Path = cut.EXT) -> int:
    return run(ext)
