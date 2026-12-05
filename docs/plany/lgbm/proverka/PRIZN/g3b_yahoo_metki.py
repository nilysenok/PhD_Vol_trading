"""G4b: метки дат сырья Yahoo (10 рядов): пик взаимной корреляции Δ ln при лагах −1, 0, +1 (по меткам сырья, не по матрице) относительно ряда, метки которого сверены
с независимым источником (VIX: FRED VIXCLS, 99,5 % дат; Brent: EIA, корреляция 0,74 при нуле). Метка ряда верна, если пик у пары (|ρ| ≥ 0,2) — при лаге 0. Только dev."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prizn_lib as L  # noqa: E402

PAIRS = [("sp500", "vix"), ("eem", "sp500"), ("wti", "brent"), ("treasury_10y", "treasury_5y"), ("treasury_5y", "treasury_10y"), ("tbill_3m", "treasury_5y"),
         ("gold", "dxy"), ("dxy", "eem"), ("brent", "vix")]


def main() -> None:
    raw = L.load_raw()["yahoo"]
    lv = {n: raw[n].set_index("date")["close"] for n in raw}
    rows = []
    for a, b in PAIRS:
        x, y = lv[a], lv[b]
        da = (x.diff() if (x <= 0).any() or a in ("tbill_3m", "treasury_10y", "treasury_5y") else np.log(x).diff())
        db = (y.diff() if (y <= 0).any() or b in ("tbill_3m", "treasury_10y", "treasury_5y") else np.log(y).diff())
        r = {k: float(da.corr(db.shift(-k).reindex(da.index))) for k in (-1, 0, 1)}
        pk = max(r, key=lambda k: abs(r[k]))
        rows.append({"ряд": a, "опора": b, "rho_-1": round(r[-1], 3), "rho_0": round(r[0], 3), "rho_+1": round(r[1], 3), "пик_лаг": pk,
                     "метка_верна": "да" if (pk == 0 and abs(r[0]) >= 0.2) else ("слабая пара" if abs(r[0]) < 0.2 and abs(r[pk]) < 0.2 else "НЕТ")})
    t = pd.DataFrame(rows)
    t.to_csv(L.OUT / "G4b_yahoo_metki.csv", index=False, encoding="utf-8")
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
