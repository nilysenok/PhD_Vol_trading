"""G10: устойчивость связи входного блока с рыночным уровнем цели. Для каждого столбца: корреляция по датам (ряд даты против среднего по бумагам ln RV цели на дату) на обучающих датах шага и на датах теста.
Показатели блока: доля столбцов с тем же знаком в тесте, средняя |corr| в обучении, средняя «перенесённая» связь corr_тест·знак(corr_обучение). Только dev."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib as L  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main() -> None:
    pn = L.load_panel()
    pn61, cols61 = L.transform61(pn)
    pr = pn61[pn61["y22"].notna()].copy()
    pr["lny"] = np.log(pr["y22"].to_numpy(float) + 1e-10)
    new108 = [c for c in cols61 if "__" in c]
    ext = L.ext_cols()
    groups = {"d5": [c for c in new108 if c.endswith("__d5")], "d22": [c for c in new108 if c.endswith("__d22")], "d66": [c for c in new108 if c.endswith("__d66")],
              "dev252": [c for c in new108 if c.endswith("__dev252")], "уровни как есть (27 баз)": [c for c in ext if L.my_class(c) == "lvl"],
              "стационарные 140": [c for c in ext if L.my_class(c) == "sta"]}
    dl = pr.groupby("date").agg({**{c: "first" for c in sum(groups.values(), [])}, "lny": "mean"})
    rows = []
    for Y in (2019, 2021):
        tr = dl[(dl.index <= pd.Timestamp(Y - 2, 12, 31) - pd.Timedelta(days=31))]  # даты обучения: цель закрыта к 31.12.(Y−2) (грубо: дата ≤ конец − 31 дн.)
        te = dl[dl.index.year == Y]
        for g, cs in groups.items():
            c_tr = np.array([tr[c].corr(tr["lny"]) for c in cs])
            c_te = np.array([te[c].corr(te["lny"]) for c in cs])
            ok = np.isfinite(c_tr) & np.isfinite(c_te)
            rows.append({"шаг": Y, "блок": g, "столбцов": int(ok.sum()), "средняя_|corr|_обучение": float(np.abs(c_tr[ok]).mean()), "средняя_|corr|_тест": float(np.abs(c_te[ok]).mean()),
                         "доля_тот_же_знак_в_тесте": float((np.sign(c_tr[ok]) == np.sign(c_te[ok])).mean()), "перенесённая_связь": float((c_te[ok] * np.sign(c_tr[ok])).mean())})
    t = pd.DataFrame(rows)
    t.to_csv(L.OUT / "G10_ustojchivost_svyazi.csv", index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
