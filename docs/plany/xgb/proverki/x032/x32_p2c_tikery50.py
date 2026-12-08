"""X032-П (б), поиск других ячеек с двойным округлением: значения csv закрытия/итога с цифрами 5-6 после запятой «50» (граница округления до 4 знаков).
Для TIKERY.csv (QLIKE бумаги) пересчитывает точные значения из ячеек (версия) и рядов K14 и показывает, что стоит в PRILOZHENIE.md и что даёт округление от точного.
Запуск: cd <копия>; OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 docs/plany/xgb/proverki/x032/x32_p2c_tikery50.py"""
import re
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, "docs/plany/xgb/proverki/x032")
import x32_lib as L  # noqa: E402

sys.path.insert(0, "docs/plany/xgb/proverki/x032")
import x32_p1_tri as P1  # noqa: E402


def q4(x: float) -> str:
    return str(Decimal(repr(float(x))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)).replace(".", ",")


def main() -> int:
    V = P1.vybor()
    rows = [r for r in L.read_semi(L.TIK + "/itog_x026/TIKERY.csv", ";")]
    cand = []
    for r in rows:
        for col in ("full_versiya", "full_k14", "t2019_versiya", "t2019_k14"):
            if re.search(r"50$", r[col]):
                cand.append((int(r["h"]), r["bumaga"], col, r[col]))
    print("кандидаты (csv заканчивается на 50):", cand)
    prz = open(L.ZAK + "/PRILOZHENIE.md", encoding="utf-8").read()
    bad = 0
    cache = {}
    for h, t, col, s in cand:
        if h not in cache:
            ver = P1.frame(V[h]["stupen"], V[h]["forma"], h)
            cache[h] = (ver, P1.loss_k14(h))
        ver, k14 = cache[h]
        df, w = (ver, "full") if col.startswith("full") else (ver, "2019")
        base = ver if col.endswith("versiya") else k14
        m = P1.win_mask(base, w)
        ex = float(base[m & (base["ticker"] == t).to_numpy()]["loss"].mean())
        csv_r = str(Decimal(s).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)).replace(".", ",")
        md = [ln for ln in prz.splitlines() if ln.startswith(t + " ")]
        print(f"h{h} {t} {col}: csv {s} -> {csv_r}; точное {ex!r} -> {q4(ex)}; {'ДВОЙНОЕ ОКРУГЛЕНИЕ' if csv_r != q4(ex) else 'совпало'}")
        bad += csv_r != q4(ex)
    print("ячеек с расхождением округления среди кандидатов TIKERY:", bad)
    return 0


if __name__ == "__main__":
    sys.exit(main())
