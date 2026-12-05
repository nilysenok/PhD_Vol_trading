"""G5: Д1 — проверка сдвига −2…+1 по приращениям для рядов-источников (значения как в матрице features_pit_v3, т.е. после PIT-правил проекта).
ρ_j = corr(Δx(d), y(d+j)), Δx — приращение признака-уровня (Δ ln для положительных рядов, Δ для макро и ставок), y(t) = Δ ln средней по 17 бумагам ln RV (ряд `rv`
из features_all, dev). Подозрение: максимум |ρ| при j = +1 при |ρ| ≥ 0,05 и превышении |ρ_0| не меньше чем на 0,02 (GATES T4). Д1 слаб (ловит только грубый сдвиг); решает усечение (G3)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prizn_lib as L  # noqa: E402

JS = (-2, -1, 0, 1)


def main() -> None:
    cal = L.calendar()
    ysrc = L.read_dev(L.R / "moex_volatility/data/features/features_all.parquet", "date", ["date", "ticker", "rv"])
    y = np.log(ysrc[ysrc["rv"] > 0].assign(l=lambda d: np.log(d["rv"])).groupby("date")["l"].mean().reindex(cal)).diff() if False else \
        ysrc[ysrc["rv"] > 0].assign(l=lambda d: np.log(d["rv"])).groupby("date")["l"].mean().reindex(cal).diff()
    levels = [f"rv_{t}" for t in L.INDICES] + [f"close_{t}" for t in L.INDICES] + list(L.YAHOO) + list(L.MACRO)
    M = L.matrix_ext(levels).reindex(cal)
    rows = []
    for c in levels:
        x = M[c]
        dx = x.diff() if (c in L.MACRO or x.min() <= 0) else np.log(x).diff()
        r = {j: float(dx.corr(y.shift(-j))) for j in JS}
        a = {j: abs(v) for j, v in r.items()}
        best = max(JS, key=lambda j: a[j] if np.isfinite(a[j]) else -1)
        susp = best == 1 and a[1] >= 0.05 and a[1] - a[0] >= 0.02
        rows.append({"ряд": c, **{f"rho_{j:+d}": round(r[j], 4) for j in JS}, "argmax_j": best, "подозрение": "да" if susp else "нет"})
    t = pd.DataFrame(rows)
    L.OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(L.OUT / "G5_D1_sdvigi.csv", index=False, encoding="utf-8")
    print(t.to_string(index=False))
    print("подозрений:", int((t["подозрение"] == "да").sum()), "из", len(t))


if __name__ == "__main__":
    main()
