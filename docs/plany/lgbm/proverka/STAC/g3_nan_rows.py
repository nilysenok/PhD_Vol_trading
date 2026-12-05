"""G3 (Г1c, Г1d): прогрев 252 сессий и пустые значения; число строк обучения у 61 / 63 / действующих; как модель видит пустые (заполнение медианой ≤ 2017)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib as L  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def split_mine(pr: pd.DataFrame, Y: int) -> tuple:
    """Своё P-деление: обучение — пары с t⁺ ≤ 31.12.(Y−2); тест — даты года Y."""
    fit = np.flatnonzero((pr["tp22"] <=pd.Timestamp(Y - 2, 12, 31)).to_numpy())
    test = np.flatnonzero((pr["date"].dt.year == Y).to_numpy())
    return fit, test


def main() -> None:
    pn = L.load_panel()
    pn61, cols61 = L.transform61(pn)
    own = L.own_cols()
    lv71 = [c for c in L.ext_cols() if L.my_class(c) in ("lvl", "der")]
    sta140 = [c for c in L.ext_cols() if L.my_class(c) == "sta"]
    new108 = [c for c in cols61 if "__" in c]
    pr = pn61[pn61["y22"].notna()].reset_index(drop=True)
    meta = pd.read_csv(L.REPO / "docs/plany/lgbm/gipotezy_h22_r11/STAC_META.csv")
    rows = []
    for Y in (2017, 2018, 2019, 2020, 2021):
        fit, test = split_mine(pr, Y)
        m61 = meta[(meta.stage == "H22-61") & (meta.year == Y) & (meta.b == 0) & (meta.seed == 42) & (meta.member == "F3")].iloc[0]
        m63 = meta[(meta.stage == "H22-63") & (meta.year == Y) & (meta.b == 0) & (meta.seed == 42) & (meta.member == "F3")].iloc[0]
        r = {"шаг": Y, "n_fit_мой": len(fit), "n_fit_61": int(m61.n_fit_split), "n_fit_63": int(m63.n_fit_split), "n_use_61": int(m61.n_use), "n_use_63": int(m63.n_use),
             "n_test_мой": len(test), "n_test_61": int(m61.n_test), "деревьев_61_F3": int(m61.n_trees), "деревьев_63_F3": int(m63.n_trees)}
        for name, cs in (("own23", own), ("sta140", sta140), ("lv71_как_есть", lv71), ("new108", new108)):
            sub = pr.loc[fit, cs]
            r[f"пустых_в_обучении_{name}_%"] = round(100 * float(sub.isna().to_numpy().mean()), 3)
            r[f"пустых_в_тесте_{name}_%"] = round(100 * float(pr.loc[test, cs].isna().to_numpy().mean()), 3)
        for f in ("d5", "d22", "d66", "dev252"):
            cs = [c for c in new108 if c.endswith("__" + f)]
            r[f"пустых_в_обучении_{f}_%"] = round(100 * float(pr.loc[fit, cs].isna().to_numpy().mean()), 3)
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(L.OUT / "G3_pustye_i_stroki.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(t.T.to_string())
    ok = bool(((t["n_fit_мой"] == t["n_fit_61"]) & (t["n_fit_61"] == t["n_fit_63"]) & (t["n_use_61"] == t["n_use_63"]) & (t["n_test_мой"] == t["n_test_61"])).all())
    print(f"n_fit у меня = 61 = 63 и n_test = 61 на всех шагах: {ok}")
    # как модель видит пустое: заполнение медианой — число различных значений столбца в обучении, доля строк «на медиане» после заполнения
    pn61f = pn61.copy()
    L.fill_median(pn61f, cols61)
    prf = pn61f[pn61f["y22"].notna()].reset_index(drop=True)
    for Y in (2019, 2021):
        fit, _ = split_mine(prf, Y)
        miss = pr.loc[fit, new108].isna().to_numpy()
        share_rows = float(miss.any(axis=1).mean())
        print(f"шаг {Y}: доля обучающих строк хотя бы с одним пустым из 108 преобразованных: {100 * share_rows:.2f} % (медианная подстановка; строки — первые сессии панели: "
              f"макс. дата таких строк {pr.loc[fit][miss.any(axis=1)]['date'].max().date() if miss.any() else '—'})")
    first = pn["date"].min()
    print(f"первая сессия панели {first.date()}; прогрев dev252 (22 наблюдения) и d66 заканчиваются: "
          f"{pd.Timestamp(sorted(pn['date'].unique())[21]).date()} / {pd.Timestamp(sorted(pn['date'].unique())[66]).date()}")
    nanc = pr.loc[:, new108 + sta140].isna().mean().sort_values(ascending=False)
    print("столбцы с наибольшей долей пустых во всём dev (до заполнения):", {k: round(float(v), 3) for k, v in nanc.head(6).items()})


if __name__ == "__main__":
    main()
