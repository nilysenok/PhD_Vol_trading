"""К11-П п. 7: оговорки проверяющего. (1) версия без одной бумаги: 17 значений М17 full (чтение А) на горизонт против HAR-J K14 (бумага исключается из среднего; модель не переобучается);
(2) по годам 2017-2025 (год даты прогноза): где версия хуже K14; (3) запас по каждой из восьми целей; (4) допущенные пары выбранной опоры по горизонтам; (5) опора без деревьев в формах версии.
Запуск: OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 docs/plany/xgb/proverki/k11/k11_p7_ogovorki.py"""
import csv
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, "docs/plany/xgb/proverki/k11")
import k11_metriki as M  # noqa: E402

VERSION = {1: ("T28lxc62gv100", "T2v"), 5: ("T28lxc62gv25", "T2a"), 22: ("T28lxc62gv25", "T2a")}
GOALS = {1: (0.390, 0.270, None), 5: (0.930, 0.385, 0.700), 22: (1.100, 0.459, 0.855)}


def loss(rv, f):
    r = np.asarray(rv, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def joint(h: int, stage: str, form: str) -> pd.DataFrame:
    """Строки чтения А (rv > 0, цель известна, год даты 2017-2025): потери версии и K14 по общим ключам."""
    df = M.fill_targets(M.read_cells(stage, h), h)
    f = M.forms(df, stage, h)[form]
    v = pd.DataFrame({"ticker": df["ticker"], "date": df["date"], "rv": df["rv"], "tdate": df["tdate"], "lv": loss(df["rv"], f)})
    v = v[(v["rv"] > 0) & v["tdate"].notna()]
    k = M.k14_rows(h)
    k = k[k["rv"] > 0][["ticker", "date", "f", "rv"]].rename(columns={"rv": "rv_k"})
    j = v.merge(k, on=["ticker", "date"], how="outer", indicator=True)
    print(f"  h{h}: строк версии {len(v)}, K14 {len(k)}, общих {int((j['_merge'] == 'both').sum())}, только версия {int((j['_merge'] == 'left_only').sum())}, только K14 {int((j['_merge'] == 'right_only').sum())}")
    j = j[j["_merge"] == "both"].copy()
    assert np.allclose(j["rv"], j["rv_k"], rtol=1e-12), "rv версии и K14 расходятся"
    j["lk"] = loss(j["rv"], j["f"])
    j["year"] = j["date"].dt.year
    return j


if __name__ == "__main__":
    out = {}
    print("(1) без одной бумаги: М17 full A по 16 бумагам; версия / K14 / разница в % (версия лучше при минусе)")
    for h, (st, fm) in VERSION.items():
        j = joint(h, st, fm)
        out[h] = j
        pt = j.groupby("ticker")[["lv", "lk"]].mean()
        full_v, full_k = pt["lv"].mean(), pt["lk"].mean()
        diffs = []
        for t in pt.index:
            r = pt.drop(index=t).mean()
            diffs.append((t, r["lv"], r["lk"], (r["lv"] / r["lk"] - 1) * 100))
        d = pd.DataFrame(diffs, columns=["без", "версия", "K14", "разница %"])
        print(f"  h{h}: все 17: версия {full_v:.6f}, K14 {full_k:.6f}, разница {(full_v / full_k - 1) * 100:.2f} %; без одной: разница от {d['разница %'].min():.2f} до {d['разница %'].max():.2f} %, версия лучше K14 во всех 17: {bool((d['версия'] < d['K14']).all())}")
        print(d.round(6).to_string(index=False))
        w = pt[pt["lv"] > pt["lk"]]
        print(f"  h{h}: бумаг, где версия хуже K14 по своему среднему: {len(w)} {list(w.index)}; лучшая бумага версии против K14 {((pt['lv'] / pt['lk'] - 1) * 100).min():.1f} %, худшая {((pt['lv'] / pt['lk'] - 1) * 100).max():.1f} %")
    print("(2) по годам даты прогноза: М17 версии / K14 / разница %")
    for h, j in out.items():
        y = j.groupby(["year", "ticker"])[["lv", "lk"]].mean().groupby("year").mean()
        y["разница %"] = (y["lv"] / y["lk"] - 1) * 100
        print(f"  h{h}: " + "; ".join(f"{yy}: {r['lv']:.4f}/{r['lk']:.4f} {r['разница %']:+.1f}%" for yy, r in y.iterrows()))
        print(f"      хуже K14 в годах: {[int(yy) for yy, r in y.iterrows() if r['lv'] > r['lk']]}")
        no22 = j[j["year"] != 2022].groupby("ticker")[["lv", "lk"]].mean().mean()
        print(f"      full без 2022: версия {no22['lv']:.6f}, K14 {no22['lk']:.6f}, разница {(no22['lv'] / no22['lk'] - 1) * 100:.2f} %; только 2022: разница {y.loc[2022, 'разница %']:+.1f} %")
    print("(3) запас по восьми целям: (цель - факт) / цель, %")
    vy = {r["h"]: r for r in csv.DictReader(open("docs/plany/xgb/tik/krug_11/VYBOR_K11.csv"), delimiter=";")}
    for h, (full, t19, plus) in GOALS.items():
        fa, t = float(vy[str(h)]["M17_full_A"].replace(",", ".")), float(vy[str(h)]["M17_2019"].replace(",", "."))
        items = [("full", fa, full), ("2019", t, t19)] + ([("full+", fa, plus)] if plus else [])
        print(f"  h{h}: " + "; ".join(f"{n} {a:.6f} против {b:.3f}: {(b - a) / b * 100:.2f} %" for n, a, b in items))
    print("(4) допущенные пары lxc62g по горизонтам (строки STUPENI_K11, роль vybor): всего пар / допущено (общие v, своя бумага b)")
    rows = [r for r in csv.DictReader(open("docs/plany/xgb/tik/krug_11/STUPENI_K11.csv"), delimiter=";") if r["gruppa"] == "lxc62g" and r["rol"] == "vybor"]
    for h in (1, 5, 22):
        g = [r for r in rows if int(r["h"]) == h]
        a = [r for r in g if r["dopusk"] == "да"]
        print(f"  h{h}: пар {len(g)}, допущено {len(a)} (v {sum(r['konstr'][0] == 'v' for r in a)}, b {sum(r['konstr'][0] == 'b' for r in a)}); ступени допущенных: {sorted({r['stupen'][-4:] for r in a})}")
    print("(5) опора lxc62g без деревьев (T28lxc62g_0) в формах версии: full A / full B / 2019 / dev")
    for h, (st, fm) in VERSION.items():
        df = M.fill_targets(M.read_cells("T28lxc62g_0", h), h)
        f = M.forms(df, "T28lxc62g_0", h)
        for name in ("T2a", "T2v"):
            m = M.four(df, f[name])
            print(f"  h{h} {name}: {m['full_A']:.6f} / {m['full_B']:.6f} / {m['t2019']:.6f} / {m['dev']:.6f}")
