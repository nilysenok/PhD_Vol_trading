"""Сводка пробных обучений шага 2020 (`runs`): распределение M17 года по случайным исключениям 23 строк, положение A (действующая) и B (исключение IRAO), связь зёрен и членов,
число деревьев, разброс прогноза по строкам, уровень ансамбля под слоями (`ens_draws`), «усреднённый по возмущениям» ансамбль (диагностика, не кандидат).
Запуск: `python3 -W ignore -m models_v2.gl3v.lgbm_irao.analiz --data-root R [--draws 16]`; таблицы — `docs/plany/lgbm/irao/*.csv`. Только dev.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22t import rjady
from models_v2.gl3v.lgbm_irao import ens_draws as ED
from models_v2.gl3v.lgbm_irao import probe as P
from models_v2.gl3v.lgbm_irao import runs
from models_v2.gl3v.lgbm_irao.static import DOC

SEEDS = ED.SEEDS


def table() -> pd.DataFrame:
    return pd.DataFrame([json.loads(p.read_text()) for p in sorted(runs.OUT.glob("*.json"))])


def member_rows(pr, test, names: list, mono: bool) -> pd.DataFrame:
    """По варианту и члену: M17 года по зёрнам и у геометрического среднего зёрен, деревья, смещение 2020-02…04."""
    m04, out = P.mask_0204(pr, test), []
    for v in names:
        full = ("M:" if mono else "") + v
        raw = ED.load_raw(full)
        if raw is None:
            continue
        g = np.mean([raw[s] for s in SEEDS], axis=0)
        row = {"вариант": v, "член": "MON" if mono else "F3", **{f"M17_зерно{s}": P.m17(pr, test, raw[s]) for s in SEEDS}, "M17_среднее_зёрен": P.m17(pr, test, g), "M17_0204_среднее_зёрен": P.m17(pr, test, g, m04),
               "смещение_0204_ln": float(np.mean(g[m04] - np.log(pr.loc[test, "y"].to_numpy() + P.EPS)[m04]))}
        row["деревьев_зёрна"] = "/".join(str(json.loads((runs.OUT / (runs.stem(full, s, 2020) + ".json")).read_text())["n_trees"]) for s in SEEDS)
        out.append(row)
    return pd.DataFrame(out)


def spread_by_row(pr, test, names: list, w: tuple) -> pd.DataFrame:
    """Разброс ln-прогноза шага 2020 (зерно 42) между случайными исключениями по строкам теста; группы — по тому, насколько признаки строки экзотичны для обучения (макс. перцентиль rv_d / rv_w / rv_m / rv_q)."""
    R = np.array([np.load(runs.OUT / (runs.stem(v, 42, 2020) + ".npy")) for v in names])
    sd = R.std(axis=0)
    _, X, y, cols, excl = w
    fit = P.split(pr, 2020)[0]
    pct = np.zeros(len(test))
    for c in ("rv_d", "rv_w", "rv_m", "rv_q"):
        j = cols.index(c)
        srt = np.sort(X[fit, j])
        pct = np.maximum(pct, np.searchsorted(srt, X[test, j]) / len(srt))
    m04 = P.mask_0204(pr, test)
    cat = pd.cut(pct, [-1, 0.9, 0.99, 0.999, 2], labels=["<90%", "90–99%", "99–99,9%", ">99,9%"])
    d = pd.DataFrame({"sd": sd, "cat": cat, "m04": m04})
    g = d.groupby("cat", observed=True).agg(строк=("sd", "size"), sd_ln_прогноза=("sd", "mean"), доля_2020_02_04=("m04", "mean")).reset_index()
    g.loc[len(g)] = ["все", len(d), float(sd.mean()), float(m04.mean())]
    return g


def ens_rows(env: ED.Env2020, names_ok: list) -> pd.DataFrame:
    rows = []
    for v in names_ok:
        f3, mon = ED.load_raw(v), ED.load_raw("M:" + v)
        for nm, a, b in (("F3 и MON", f3, mon), ("только F3", f3, None), ("только MON", None, mon)):
            e = env.effect(a, b)
            rows.append({"вариант": v, "заменено": nm, "эффект_%": e["gain"], "ENS_M17_2020": e["ens_m17_2020"], "F3_M17_2020": e["f3_m17_2020"], "MON_M17_2020": e["mon_m17_2020"], "без_2020-02…04_%": e["no2004"],
                         **{f"год{y}_%": g for y, g in zip(range(2017, 2022), e["years"])}})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--draws", type=int, default=16)
    a = ap.parse_args()
    w = rjady.world(a.data_root)
    pr = w[0]
    test = P.split(pr, 2020)[2]
    names = ["A", "B"] + [f"R{k}" for k in range(a.draws)]
    f3t, mont = member_rows(pr, test, names, False), member_rows(pr, test, names, True)
    mem = pd.concat([f3t, mont], ignore_index=True)
    mem.to_csv(DOC / "DRAWS_chleny.csv", index=False)
    print(mem.round(4).to_string(index=False))
    R = mem[mem["вариант"].str.startswith("R")]
    for nm, g in R.groupby("член"):
        a_, b_ = mem[(mem["вариант"] == "A") & (mem["член"] == nm)]["M17_среднее_зёрен"].item(), mem[(mem["вариант"] == "B") & (mem["член"] == nm)]["M17_среднее_зёрен"].item()
        x = g["M17_среднее_зёрен"]
        print(f"{nm}: случайные 23 строки n={len(x)}: M17 2020 среднее {x.mean():.4f}, медиана {x.median():.4f}, min {x.min():.4f}, max {x.max():.4f}, sd {x.std():.4f}; A {a_:.4f} (доля случайных не хуже A: {(x <= a_).mean():.2f}); B {b_:.4f} (доля случайных не лучше B: {(x >= b_).mean():.2f})")
    pv = R.pivot(index="вариант", columns="член", values="M17_среднее_зёрен")
    print("корреляция по случайным исключениям F3 vs MON (M17 2020 среднее зёрен):", round(float(pv["F3"].corr(pv["MON"])), 3))
    for nm in ("F3", "MON"):
        g = R[R["член"] == nm]
        print(nm, "корреляция зёрен 42 vs 43 / 42 vs 44 / 43 vs 44:", [round(float(g[f"M17_зерно{s}"].corr(g[f"M17_зерно{t}"])), 3) for s, t in ((42, 43), (42, 44), (43, 44))])
    t = table()
    t = t[(t["year"] == 2020) & t["variant"].str.match(r"^R\d+$") & (t["seed"] == 42)]
    print("корреляция Спирмена деревья vs M17 года (F3, зерно 42, R0…R25):", round(float(t["n_trees"].corr(t["m17_year"], method="spearman")), 3), "n =", len(t))
    sp = spread_by_row(pr, test, [f"R{k}" for k in range(26) if runs.have(f"R{k}", 42, 2020)], w)
    sp.to_csv(DOC / "DRAWS_razbros_po_strokam.csv", index=False)
    print(sp.round(4).to_string(index=False))
    env = ED.Env2020(a.data_root, pr, test)
    ok = [v for v in names if ED.load_raw(v) is not None and ED.load_raw("M:" + v) is not None]
    er = ens_rows(env, ok)
    er.to_csv(DOC / "DRAWS_ansambl.csv", index=False)
    print(er.round(3).to_string(index=False))
    rr = er[(er["заменено"] == "F3 и MON") & er["вариант"].str.startswith("R")]["эффект_%"]
    b = er[(er["заменено"] == "F3 и MON") & (er["вариант"] == "B")]["эффект_%"].item()
    print(f"ансамбль: эффект к ENS.K при случайных 23 строках: n={len(rr)}, среднее {rr.mean():+.2f} %, медиана {rr.median():+.2f} %, min {rr.min():+.2f}, max {rr.max():+.2f}, sd {rr.std():.2f}; IRAO {b:+.2f} %; доля случайных не лучше IRAO {(rr <= b).mean():.2f} (хуже или равны) / "
          f"доля лучше {(rr > b).mean():.2f}")
    ks = [v for v in names if v.startswith("R") and v in ok]
    avg = lambda pre: {s: np.mean([ED.load_raw(pre + v)[s] for v in ks], axis=0) for s in SEEDS}  # noqa: E731
    e = env.effect(avg(""), avg("M:"))
    print(f"ансамбль, усреднённый по {len(ks)} возмущениям (диагностика): эффект к ENS.K {e['gain']:+.2f} %, M17 dev {e['m17']:.5f}, по годам {e['years']}")


if __name__ == "__main__":
    main()
