"""Таблицы листа: `VIDY.csv` / `VIDY.md` (три вида × две версии, строки действующей версии и новой HAR-J рядом; выбора вида нет) и `RAZBROS.csv` (4 возмущённых набора на вид).
Знак: плюс — лучше действующей версии (QLIKE ниже). М17 — `common.m17` через `lgbm_h22g.run.m17_of`; новая HAR-J — ряд из записки HAR-J (sha проверяется `lgbm_nhc.bylo`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import score as BS
from models_v2.gl3v.lgbm_nh22 import spec as S, world
from models_v2.gl3v.lgbm_nhc import bylo, chtenie

VERS = (("ENS", "без сигнала (H22-11.ENS.K)"), ("ENSK1", "с сигналом (H22-18.ENSK1.K)"))


def _act(ctx) -> dict:
    """Действующие версии: ряды на ключах кадра dev (из сохранённых dev-рядов)."""
    idx = pd.MultiIndex.from_frame(ctx.D[["date", "ticker"]])
    return {k: pd.read_parquet(S.REPO / "data/regen/gl3v_lgbm" / rel).set_index(["date", "ticker"])["f"].reindex(idx).to_numpy() for k, (_, rel, _m) in S.ACTING.items()}


def _harj(ctx) -> tuple:
    """(ряд новой HAR-J h22 на ключах кадра dev, М17 dev строгое по `lgbm_nhc` чтение Б)."""
    d, _, _ = bylo.harj_series(22)
    f = d.set_index(["date", "ticker"])["f"].reindex(pd.MultiIndex.from_frame(ctx.D[["date", "ticker"]])).to_numpy()
    if not np.isfinite(f).all():
        raise SystemExit("отказ: ключи новой HAR-J не покрыли кадр dev")
    return f, chtenie.m17(d, "B", "dev", "tp")["m17"]


def row(ctx, label: str, f: np.ndarray, act: np.ndarray, seeds: dict | None, dev_a: str) -> dict:
    """Строка таблицы: М17 dev, эффект к действующей, по годам, бумаг лучше из 17, по зёрнам."""
    m, ma = ctx.m17(f), ctx.m17(act)
    yr = {Y: 100 * (1 - BS.year_m17(ctx.D, f, Y) / BS.year_m17(ctx.D, act, Y)) for Y in S.YEARS}
    tb = int((BS.tickers_table(ctx.D, act, f)["эффект_%"] > 0).sum())
    r = {"row": label, "m17_dev": m, "eff_pct": 100 * (1 - m / ma), **{f"eff_{Y}": v for Y, v in yr.items()}, "tickers_better": tb, "dev_A": dev_a}
    for s in S.SEEDS:
        r[f"m17_s{s}"] = ctx.m17(seeds[s]) if seeds else np.nan
    return r


def vidy(ctx) -> pd.DataFrame:
    act, (hj, hj_m) = _act(ctx), _harj(ctx)
    out = []
    for key, vname in VERS:
        out.append({"version": key, **row(ctx, "действующая", act[key], act[key], None, "см. BYLO")})
        out.append({"version": key, **row(ctx, "новая HAR-J", hj, act[key], None, "см. BYLO")} | {"m17_dev": hj_m})
        for vid in S.VIDS:
            V = ctx.version(vid, seeds_too=True)
            out.append({"version": key, **row(ctx, vid, V[key], act[key], {s: V[f"{key}.{s}"] for s in S.SEEDS}, "н/о")})
    return pd.DataFrame(out)


def razbros(ctx) -> pd.DataFrame:
    out = []
    for vid in S.VIDS:
        rows = []
        for b in (0, *S.B_BAG):
            V = ctx.version(vid, bs=(b,))
            rows.append({"vid": vid, "b": b, "m17_ens": ctx.m17(V["ENS"]), "m17_ens_2020": BS.year_m17(ctx.D, V["ENS"], 2020),
                         "m17_k1": ctx.m17(V["ENSK1"]), "m17_k1_2020": BS.year_m17(ctx.D, V["ENSK1"], 2020)})
        d = pd.DataFrame(rows)
        one = d[d["b"] > 0]
        out += [d, pd.DataFrame([{"vid": vid, "b": "размах b=1..4", **{c: float(one[c].max() - one[c].min()) for c in d.columns[2:]}},
                                 {"vid": vid, "b": "среднее b=1..4", **{c: float(one[c].mean()) for c in d.columns[2:]}}])]
    return pd.concat(out, ignore_index=True)


def _fmt(x, p: int = 6, sign: bool = False) -> str:
    return "—" if pd.isna(x) else (f"{x:+.{p}f}" if sign else f"{x:.{p}f}").replace(".", ",")


def md(t: pd.DataFrame) -> str:
    """Таблицы ≤ 60 знаков: по каждой версии — итог, по годам, по зёрнам."""
    L = ["# VIDY: h22 на новой опоре", "", "dev, строгое окно: цель ≤ 31.12.2021.", "Плюс — лучше действующей. Вид не выбран", "(выбирает дирижёр по правилу Л-033).",
         "«н/о» — чтение А на dev не определено:", "нет 374 строк декабря 2021 (цель в 2022).", ""]
    for key, vname in VERS:
        d = t[t["version"] == key]
        L += [f"## {vname}", "", "| вид | М17 dev | к дейст, % | бумаг | чт.А |", "|---|---|---|---|---|"]
        L += [f"| {r.row} | {_fmt(r.m17_dev)} | {_fmt(r.eff_pct, 2, True)} | {'—' if r.row == 'действующая' else r.tickers_better} | {r.dev_A} |" for r in d.itertuples()]
        L += ["", "по годам, % к действующей", "", "| вид | 2017 | 2018 | 2019 | 2020 | 2021 |", "|---|---|---|---|---|---|"]
        L += ["| " + " | ".join([r["row"]] + [_fmt(r[f"eff_{Y}"], 1, True) for Y in S.YEARS]) + " |" for _, r in d.iterrows()]
        L += ["", "по зёрнам, М17 dev", "", "| вид | s42 | s43 | s44 |", "|---|---|---|---|"]
        L += ["| " + " | ".join([r["row"]] + [_fmt(r[f"m17_s{s}"]) for s in S.SEEDS]) + " |" for _, r in d[d["m17_s42"].notna()].iterrows()] + [""]
    return "\n".join(L) + "\n"


def main(root) -> int:
    from models_v2.gl3v.lgbm_h22n import panel
    pr = panel.build_matrix(root)[0]
    ctx = world.Ctx(root, pr)
    S.DOC.mkdir(parents=True, exist_ok=True)
    t = vidy(ctx)
    t.to_csv(S.DOC / "VIDY.csv", index=False)
    (S.DOC / "VIDY.md").write_text(md(t), encoding="utf-8")
    print((S.DOC / "VIDY.md").read_text())
    try:
        r = razbros(ctx)
    except SystemExit as e:
        print("RAZBROS не собран:", e)
        return 0
    r.to_csv(S.DOC / "RAZBROS.csv", index=False)
    print(r.to_string())
    return 0
