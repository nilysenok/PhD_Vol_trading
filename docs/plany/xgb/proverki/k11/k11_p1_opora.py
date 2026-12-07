"""К11-П п. 1: пересчёт ряда опоры lxc62g своим кодом (k11_opora_svoya) и сверка с opora_lxc62g_h*.parquet, 2016-2025, 17 бумаг, h 1/5/22.
Запуск из корня копии: OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 docs/plany/xgb/proverki/k11/k11_p1_opora.py"""
import sys
import time

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, "docs/plany/xgb/proverki/k11")
import k11_opora_svoya as S  # noqa: E402

OUT = "data/regen/gl3v/XGBTIK/opora_k14/opora_lxc62g_h{h}.parquet"
TOL = 1e-8


def compare(mine: pd.DataFrame, ref: pd.DataFrame, years) -> dict:
    ref = ref[ref["date"].dt.year.isin(list(years))]
    m = ref.merge(mine, on=["ticker", "date"], how="outer", suffixes=("_r", "_m"), indicator=True)
    both = m[m["_merge"] == "both"]
    res = {"n_ref": len(ref), "n_mine": int(len(mine[mine["date"].dt.year.isin(list(years))])), "only_ref": int((m["_merge"] == "left_only").sum()),
           "only_mine": int((m["_merge"] == "right_only").sum())}
    fr, fm = both["f_r"].to_numpy(float), both["f_m"].to_numpy(float)
    nanmis = np.isnan(fr) != np.isnan(fm)
    both_ok = ~np.isnan(fr) & ~np.isnan(fm)
    rel = np.abs(fm[both_ok] / fr[both_ok] - 1.0)
    res.update(nan_mismatch=int(nanmis.sum()), n_cmp=int(both_ok.sum()), max_rel=float(rel.max()) if len(rel) else 0.0, n_over=int((rel > TOL).sum()),
               n_bitwise=int((fm[both_ok] == fr[both_ok]).sum()), repl_diff=int((both["repl_r"].astype(bool) != both["repl_m"].astype(bool))[both_ok].sum()),
               npar_diff=int((both["n_par_r"] != both["n_par_m"])[both_ok].sum()))
    res["worst"] = both.loc[both_ok].assign(rel=np.abs(both.loc[both_ok, "f_m"] / both.loc[both_ok, "f_r"] - 1.0)).nlargest(5, "rel")[["ticker", "date", "f_r", "f_m", "rel"]]
    return res


def main(floor_over: str = "cand") -> None:
    t0 = time.time()
    panel = S.load_panel(upto="2025-12-31")
    full = S.load_panel()
    print("панель: строк до 31.12.2025:", len(panel), "бумаг", panel["ticker"].nunique(), "даты", panel["date"].min().date(), "..", panel["date"].max().date())
    for h in (1, 5, 22):
        # цели считаются по полной панели (до 03.02.2026 - как в пакете), строки опоры - до 30.12.2025
        mine = S.opora_lxc62g(full, h, years=range(2014, 2026), floor_over=floor_over)
        ref = pd.read_parquet(OUT.format(h=h))
        r = compare(mine, ref, range(2016, 2026))
        w = r.pop("worst")
        print(f"h{h} (floor={floor_over}):", r, f"{time.time() - t0:.0f} c")
        if r["n_over"] or r["nan_mismatch"]:
            print(w.to_string())
        r2 = compare(mine, ref, range(2017, 2026))
        print(f"   2017-2025: n_cmp {r2['n_cmp']} max_rel {r2['max_rel']:.3e} over {r2['n_over']} bitwise {r2['n_bitwise']}")
        for y in range(2016, 2026):
            ry = compare(mine, ref, [y])
            print(f"   {y}: n {ry['n_cmp']} max_rel {ry['max_rel']:.2e} over {ry['n_over']} nanmis {ry['nan_mismatch']} repl_diff {ry['repl_diff']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cand")
