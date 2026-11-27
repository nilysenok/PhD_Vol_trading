"""T3, цикл 2: диагностика DG1 (по сохранённым рядам, без обучения; не выбор) и мост DB (dart с n_json на mix_med, цель ln, fit — все закрытые пары).

Запуск: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.t3.c2diag <h> db | dg1
DB регистрируется до расчёта (T3c2.DB, 1 seed 42), в реестр — как конфигурация (для честного N); DG1 в реестр не пишется.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t3 import c2core, c2dart, c2stage, eng, post, stage

DOC = c2dart.DOC
CODE = c2core.code_of(c2dart.__file__, c2stage.__file__, __file__)
Y = list(post.YEARS)


def db(h: int) -> None:
    spec = c2stage.dart_spec({"feat": "mix_med"}, {}, {})
    spec["dart_past"] = False  # мост: n фиксирован = n_json, выбора по прошлым шагам нет
    i, key = "T3c2.DB", eng.spec_sha({**spec, "_k": None}, h, (42,))
    if not any(r["kind"] == "reg" and r["id"] == i and r["h"] == str(h) for r in reestr.read()):
        reestr.register(i, "T3", "2", "dev", CODE, key, "мост: dart n_json, mix_med, цель ln, fit все закрытые пары, 1 seed (диагностика)", h=h)
    pq = eng.OUT / f"{i}.h{h}.s42.parquet"
    if not pq.exists():
        nj = c2dart.grid_n(h)[2]
        g = c2dart.train_grid(i, spec, h, 42, ns=[nj])
        g[["date", "ticker", "rv", "f"]].to_parquet(pq)
    if not any(r["kind"] == "res" and r["id"] == i and r["h"] == str(h) for r in reestr.read()):
        reestr.record(i, stage.d1_of({42: pd.read_parquet(pq)}), h=h)


def _f(df, L):
    return df.set_index(["date", "ticker"])["f"].reindex(pd.MultiIndex.from_frame(L[["date", "ticker"]])).to_numpy()


def dg1(h: int) -> None:
    fr = {f"F{s}": pd.read_parquet(eng.OUT / f"T3.F.h{h}.s{s}.parquet") for s in stage.SEEDS3}
    fr["S0"] = pd.read_parquet(eng.OUT / f"T3.S0.h{h}.s42.parquet")
    fr["C1"] = pd.read_parquet(eng.OUT / f"T3.C1.r2.h{h}.s0.parquet")
    if (eng.OUT / f"T3c2.DB.h{h}.s42.parquet").exists():
        fr["DB"] = pd.read_parquet(eng.OUT / f"T3c2.DB.h{h}.s42.parquet")
    L = evalq.align(fr)
    L["F"] = L[[f"F{s}" for s in stage.SEEDS3]].mean(axis=1)
    names = ["F", "S0", "C1"] + (["DB"] if "DB" in fr else [])
    out = [f"# DG1 h = {h} — диагностика цикла 1 по сохранённым рядам (dev 2017–2021; не для выбора)\n",
           "## D1 и по годам\n", _md(evalq.by_year(L, names).loc[Y].T.round(4).assign(D1=lambda d: d.mean(axis=1).round(4)))]
    bt = evalq.by_ticker(L, names, Y)
    d = (bt["F"] - bt["S0"]).sort_values()
    out += ["\n## По бумагам: D1 (F − S0 < 0 — F лучше)\n", _md(bt.assign(**{"F−S0": d}).round(4).sort_values("F−S0")), ""]
    yrs = (L.assign(dl=L["F"] - L["S0"]).groupby(["ticker", "year"])["dl"].mean().unstack().loc[:, Y])
    out += ["## Разность потерь F − S0 по бумага-годам (среднее; > 0 — F хуже)\n", _md(yrs.round(3)), ""]
    sc = []
    for n in ("F42", "S0") + (("DB",) if "DB" in fr else ()):
        r = L["rv"].to_numpy() / _f(fr[n], L)
        g = L.assign(r=r, lr=np.log(r)).groupby(["ticker", "year"])
        med = g["r"].median()
        sc.append({"ряд": n, "доля бумага-лет с медианой RV/F вне [0,5; 2]": float(((med < 0.5) | (med > 2)).mean()),
                   **{f"средний ln(RV/F) {yy}": float(L.assign(lr=np.log(r)).loc[L["year"] == yy, "lr"].mean()) for yy in Y}})
    out += ["## Масштаб прогноза\n", _md(pd.DataFrame(sc).set_index("ряд").round(3)), ""]
    steps = lambda p: json.loads(p.read_text())["steps"]  # noqa: E731
    bi = pd.DataFrame({"F: best_iteration": [s["best_iteration"] for s in steps(eng.OUT / f"T3.F.h{h}.s42.json")],
                       "F: n_fit": [s["n_fit"] for s in steps(eng.OUT / f"T3.F.h{h}.s42.json")],
                       "S0: деревьев": [s["n_trees"] for s in steps(eng.OUT / f"T3.S0.h{h}.s42.json")]}, index=Y)
    n2 = L[L["year"] != 2020]
    out += ["## Число деревьев по шагам (seed 42)\n", _md(bi), "",
            "## D1 без 2020\n", _md(pd.Series({n: float(evalq.d1(n2, [n], years=[2017, 2018, 2019, 2021])[n]) for n in names}, name="D1 без 2020").round(4).to_frame().T)]
    (DOC / f"DG1_h{h}.md").write_text("\n".join(out) + "\n")
    print("записано", DOC / f"DG1_h{h}.md")


def _md(df) -> str:
    df = df.copy()
    head = "| " + " | ".join([str(df.index.name or "")] + [str(c) for c in df.columns]) + " |"
    rows = ["| " + " | ".join([str(i)] + [f"{v:.4f}" if isinstance(v, float) else str(v) for v in r]) + " |" for i, r in zip(df.index, df.to_numpy())]
    return "\n".join([head, "|" + "---|" * (len(df.columns) + 1)] + rows)


if __name__ == "__main__":
    {"db": db, "dg1": dg1}[sys.argv[2]](int(sys.argv[1]))
