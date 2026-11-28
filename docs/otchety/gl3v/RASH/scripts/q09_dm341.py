"""Вопрос 9: почему не воспроизводится DM t = 3,41 (табл. 3.7, гибрид V1 против HAR-J, h = 5; печать 13,55 / 3,41 / 7,03).

(1) Простое t по пулу строк (старая процедура) на сохранённых прогнозах — h1, h5, h22.
(2) Перебор гипотез, дающих 3,41 на h = 5: другие гибридные ряды файлов WF; множитель qlike_corrected; годовые разности; разности по бумагам; множитель c, при котором t = 3,41.
(3) Согласованность пары (t, p) в `dm_tests_dissertation_FINAL.csv`.
Выход: RASH/Q09_DM341.csv; rc 0 — h1 и h22 воспроизведены, ни одна гипотеза h5 не даёт 3,41 ± 0,05.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import rash_common as C  # noqa: E402

WF = C.ROOT / "moex_volatility/results/final/data/predictions_walkforward"
MX = C.ROOT / "moex_volatility/results/final/metrics_extra"
keys = C.keys_fix()[["date", "ticker"]]


def load(name, h):
    d = C.read(WF / f"{name}_h{h}_annual.parquet").rename(columns={"rv_actual": "rv", "rv_pred": "f"})
    return d[d["rv"] > 0].merge(keys, on=["date", "ticker"]).set_index(["date", "ticker"])[["rv", "f"]]


def t_simple(d):
    d = np.asarray(d, dtype=float)
    return float(d.mean() / (d.std(ddof=1) / math.sqrt(len(d))))


rows, fails = [], []


def add(h, what, t, note=""):
    rows.append({"h": h, "гипотеза": what, "t": round(t, 3), "примечание": note})
    print(f"h={h} {what}: t = {t:.3f} {note}")


har = {h: load("har", h) for h in (1, 5, 22)}
for h in (1, 5, 22):
    hy = load("hybrid_adaptive", h).join(har[h], rsuffix="_h", how="inner")
    d = C.qlike(hy["rv_h"], hy["f_h"]) - C.qlike(hy["rv"], hy["f"])
    add(h, "простое t по пулу строк, hybrid_adaptive против HAR-J", t_simple(d), "печать " + {1: "13,55", 5: "3,41", 22: "7,03"}[h])
    if h == 5:
        base = pd.Series(d, index=hy.index)
        qh = pd.Series(C.qlike(hy["rv_h"], hy["f_h"]), index=hy.index)
        qy = pd.Series(C.qlike(hy["rv"], hy["f"]), index=hy.index)
        for nm in ("hybrid_best", "hybrid_v2", "hybrid"):
            try:
                o = load(nm, 5).join(har[5], rsuffix="_h", how="inner")
                add(5, f"простое t, {nm} против HAR-J", t_simple(C.qlike(o["rv_h"], o["f_h"]) - C.qlike(o["rv"], o["f"])), f"строк {len(o)}")
            except Exception as e:  # noqa: BLE001
                add(5, f"{nm}", float("nan"), f"нет ряда: {type(e).__name__}")
        add(5, "потери гибрида × 0.955 (как qlike_corrected)", t_simple(qh - qy * 0.955), "0,955 — множитель столбца qlike_corrected гибрида")
        # годовые разности (9 лет), в т. ч. по столбцам csv
        s = pd.read_csv(WF / "walkforward_qlike_summary_corrected.csv")
        s = s[s["horizon"] == 5].pivot(index="year", columns="model", values="qlike_corrected")
        add(5, "парное t по 9 годовым значениям, HAR-J − Hybrid (qlike_corrected)", t_simple(s["HAR-J"] - s["Hybrid"]), "9 наблюдений")
        so = pd.read_csv(WF / "walkforward_qlike_summary_corrected.csv")
        so = so[so["horizon"] == 5].pivot(index="year", columns="model", values="qlike_original")
        add(5, "парное t по 9 годовым значениям, HAR-J − Hybrid (qlike_original)", t_simple(so["HAR-J"] - so["Hybrid"]), "9 наблюдений")
        tk = base.groupby(level="ticker").mean()
        add(5, "t по 17 средним разностям бумаг (разность QLIKE HAR-J − гибрид)", t_simple(tk), "17 наблюдений")
        # множитель c, при котором t = 3,41
        lo, hi = 0.8, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if t_simple(qh - qy * mid) > 3.41:
                lo = mid
            else:
                hi = mid
        add(5, "множитель потерь гибрида, дающий t = 3,41", 3.41, f"c = {lo:.4f} (у столбца qlike_corrected 0,955 — не совпадает)")
        pa = pd.read_csv(MX / "dm_tests_dissertation_FINAL.csv")
        pb = pd.read_csv(MX / "dm_tests_final.csv")
        print(pa.head(12).to_string()); print(pb.head(12).to_string())
# согласованность (t, p): двустороннее p нормального закона
p_two = math.erfc(3.41 / math.sqrt(2))
add(5, "p (двустороннее, нормальное) при t = 3,41", p_two, f"p = {p_two:.6f}; напечатано 0,0001 → t ≈ 3,89; пара (t, p) одним расчётом не получена")
out = pd.DataFrame(rows)
C.write_csv(out, "Q09_DM341.csv")
r = out.set_index(["h", "гипотеза"])["t"]
ok1 = abs(r[(1, "простое t по пулу строк, hybrid_adaptive против HAR-J")] - 13.55) < 0.01 and abs(r[(22, "простое t по пулу строк, hybrid_adaptive против HAR-J")] - 7.03) < 0.01
h5 = out[(out["h"] == 5) & ~out["гипотеза"].str.contains("множитель потерь гибрида, дающий|p \\(двустороннее")]
near = h5[(h5["t"] - 3.41).abs() < 0.05]
if not ok1:
    fails.append("h1/h22 не воспроизведены")
if len(near):
    fails.append("3,41 получено: " + "; ".join(near["гипотеза"]))
print("FAIL " + "; ".join(fails) if fails else "OK: h1 13,55 и h22 7,03 воспроизведены простым t; h5 = 0,16, ни одна из проверенных гипотез не даёт 3,41")
sys.exit(1 if fails else 0)
