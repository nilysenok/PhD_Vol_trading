"""G4 + G9: усреднение, ансамбль, слои, К1 — мой код — против рядов и таблиц автора. Печатает «автор — проверяющий — Δ»; пишет мои ряды и таблицы (PROV_*)."""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bag_lib as L  # noqa: E402
import bag_world as W  # noqa: E402

DOC = L.REPO / "docs/plany/lgbm/gipotezy_h22_r10"
ME = L.REPO / "docs/plany/lgbm/proverka/BAG"


def ens_of(w: W.World, spec_f3: list, spec_mon: list) -> np.ndarray:
    return w.stages(w.lnf(spec_f3, "F3"), w.lnf(spec_mon, "MON"))["CAL"]


def spec_b(bs, seeds=L.SEEDS, tag="main") -> list:
    return [(tag, s, b) for s in seeds for b in bs]


def main() -> int:
    pr, X, ylog, cols = L.build_matrix()
    w = W.World(pr)
    D = w.D
    base = ens_of(w, spec_b([0], tag="full"), spec_b([0], tag="full"))
    base_y = w.by_year(base)
    no20 = (D["date"].dt.year != 2020).to_numpy()
    no2004 = ~((D["tp"] >= "2020-02-01") & (D["tp"] <= "2020-04-30")).to_numpy()  # «без 2020-02…04»: по ДАТЕ ЦЕЛИ t⁺ (так в коде автора, `ens.masks`; в отчёте автора основание не названо)
    S, rows = {"ENS.K": base}, []
    for b in range(1, L.B + 1):
        f = ens_of(w, spec_b([b]), spec_b([b]))
        S[f"B{b:02d}"] = f
        r = {"b": b, "M17_dev": w.m17(f), "эффект_к_ENSK_%": 100 * (1 - w.m17(f) / w.m17(base)), "без_2020_%": 100 * (1 - w.m17(f, no20) / w.m17(base, no20))}
        for Y, v in w.by_year(f).items():
            r[f"M17_{Y}"], r[f"плохо_{Y}"] = v, int(v > base_y[Y] * 1.10)
        rows.append(r)
    A = pd.DataFrame(rows)
    for name, bs in (("BAG", range(1, 17)), ("BAGh1", range(1, 9)), ("BAGh2", range(9, 17))):
        S[name] = ens_of(w, spec_b(bs), spec_b(bs))
    for s in L.SEEDS:
        S[f"BAG.{s}"] = ens_of(w, spec_b(range(1, 17), (s,)), spec_b(range(1, 17), (s,)))
        S[f"ENS.K.{s}"] = ens_of(w, spec_b([0], (s,), "full"), spec_b([0], (s,), "full"))
    g2 = w.g2_k1()
    S["ENSK1.K"], S["BAGK1"] = W.K.layer(base, g2), W.K.layer(S["BAG"], g2)
    for s in L.SEEDS:
        S[f"BAGK1.{s}"], S[f"ENSK1.K.{s}"] = W.K.layer(S[f"BAG.{s}"], g2), W.K.layer(S[f"ENS.K.{s}"], g2)
    # ---- сверка с рядами автора ----
    ok = True
    for nm, key in (("BAG_ALL", "BAG"), ("BAGK1_ALL", "BAGK1")):
        a = pd.read_parquet(L.AUT / f"{nm}.h22.dev.parquet")
        a["date"] = pd.to_datetime(a["date"])
        L.guard(a, "date", nm)
        am = a.set_index(["date", "ticker"])["f"].reindex(pd.MultiIndex.from_frame(D[["date", "ticker"]])).to_numpy()
        d = float(np.abs(np.log(S[key]) - np.log(am)).max())
        print(f"ряд {nm}: max |Δ ln F| = {d:.3e}; строк > 1e-9: {int((np.abs(np.log(S[key]) - np.log(am)) > 1e-9).sum())}; ключи 21097 совпали")
        ok = ok and d <= 1e-9
    aA = pd.read_csv(DOC / "BAG_A_odinochnye.csv")
    dA = {c: float(np.abs(A[c].to_numpy(float) - aA[c].to_numpy(float)).max()) for c in A.columns if c != "b"}
    print("таблица одиночных (автор): max |Δ| по столбцам:", {k: f"{v:.2e}" for k, v in dA.items()})
    ok = ok and all(v <= (5e-5 if "%" in k else 5e-7) for k, v in dA.items() if not k.startswith("плохо")) and all(v == 0 for k, v in dA.items() if k.startswith("плохо"))
    aB = pd.read_csv(DOC / "BAG_B_sravnenie.csv").set_index("ряд")
    names = {"ENS.K": "ENS.K", "BAG": "BAG", "BAGh1": "BAG b1-8", "BAGh2": "BAG b9-16", "ENSK1.K": "ENSK1.K", "BAGK1": "BAGK1"}
    tab = []
    for k, nm in names.items():
        f = S[k]
        ref = S["ENSK1.K"] if "K1" in k else base
        mine = {"M17_dev": w.m17(f), **{f"M17_{Y}": v for Y, v in w.by_year(f).items()}, "эффект_к_базе_%": 100 * (1 - w.m17(f) / w.m17(ref)), "без_2020_%": 100 * (1 - w.m17(f, no20) / w.m17(ref, no20)),
                "без_2020-02…04_%": 100 * (1 - w.m17(f, no2004) / w.m17(ref, no2004))}
        for c, v in mine.items():
            tab.append((nm, c, float(aB.loc[nm, c]), v, v - float(aB.loc[nm, c])))
    T = pd.DataFrame(tab, columns=["ряд", "показатель", "автор", "проверяющий", "Δ"])
    bad = T[(T["показатель"].str.contains("%") & (T["Δ"].abs() > 5e-5)) | (~T["показатель"].str.contains("%") & (T["Δ"].abs() > 5e-7))]
    print(T.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("расхождения сверх допуска:", len(bad))
    ok = ok and len(bad) == 0
    # R2 к ENS.K для BAG и BAGK1: мои метрики (DM, годы, бумаги), по моему `h22c_own.metrics`
    for k, ref in (("BAG", "ENS.K"), ("BAGK1", "ENSK1.K")):
        m = W.C.metrics(D, S[ref], S[k])
        sg = [100 * (1 - w.m17(S[f"{k}.{s}"]) / w.m17(S[f"{ref}.{s}"] if ref != "ENS.K" else S[f"ENS.K.{s}"])) for s in L.SEEDS]
        print(f"{k} к {ref}: эффект {m['eff']:.4f} %, лет лучше {m['years']}, худший год {m['worst']:.2f} %, бумаг лучше {m['tick']}, p DM {m['p']:.4f}, зёрна {[round(x, 3) for x in sg]}")
    med = float(A["M17_dev"].median())
    print(f"одиночные: min {A['M17_dev'].min():.6f} / медиана {med:.6f} / среднее {A['M17_dev'].mean():.6f} / max {A['M17_dev'].max():.6f}; sd {A['M17_dev'].std(ddof=1):.6f}")
    A.to_csv(ME / "PROV_A_odinochnye.csv", index=False, float_format="%.6f")
    T.to_csv(ME / "PROV_B_avtor_proveryayushchij.csv", index=False, float_format="%.9f")
    L.OUT.mkdir(exist_ok=True)
    for k in ("BAG", "BAGK1", "ENS.K"):
        D[["date", "ticker", "rv"]].assign(f=S[k]).to_parquet(L.OUT / f"PROV_{k.replace('.', '_')}.h22.dev.parquet", index=False)
    L.SCR.mkdir(exist_ok=True)
    pickle.dump({"S": S, "A": A, "base_y": base_y}, open(L.SCR / "g4_state.pkl", "wb"))
    print("G4/G9:", "OK" if ok else "НЕ СОШЛОСЬ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
