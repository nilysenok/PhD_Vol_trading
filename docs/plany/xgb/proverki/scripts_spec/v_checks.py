"""Проверяющий, лист С: контроли входов и независимые якоря. Только vlib (модули проекта не импортируются).

1. Якоря из манифестов FIX (числа, посчитанные другим путём прежним конвейером).
2. КЛ1: перебор «в лоб» на случайных датах против cumsum-реализации.
3. КЛ1 на сыром ряде HAR-J h1 = готовый файл KAL.HARJ.KL1.full.h1.
4. t⁺ панели против t⁺ в файлах HAR-J; цель y панели против rv рядов.
5. Печатный «тест 2019»: QLIKE и сверка с печатью.
6. Нет строк после 31.12.2025 ни в одном прочитанном кадре.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vlib as V  # noqa: E402
import v_core as C  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
res: list = []


def rec(name, ok, detail):
    res.append(dict(check=name, ok=bool(ok), detail=detail))
    print(("OK   " if ok else "FAIL ") + name + " — " + str(detail))


def main() -> int:
    itog = pd.read_csv(OUT / "V_ITOG.csv").set_index(["h", "ser"])
    dm = pd.read_csv(OUT / "V_DM.csv")
    # 1. якоря из манифестов
    anchors = {(1, "UPR8.XG1.I120", "KL1", "cur"): "m17_full_cal", (5, "UPR8.XG5.I5", "KL1", "i5"): "m17_full_cal",
               (22, "UPR8.XG22.L6", "KL0", "cur"): "m17_full_cal"}
    for (h, sid, kl, key), fld in anchors.items():
        v = [x for x in json.load(open(V.ROOT / f"docs/otchety/gl3v/FIX/FIX_h{h}.json"))["versions"] if x["series_id"] == sid and x["kl"] == kl][0]
        mine = float(itog.loc[(h, key), "M17"])
        d1m = float(itog.loc[(h, key), "D1"])
        rec(f"якорь M17 {sid}", abs(mine - v[fld]) < 1e-9, f"манифест {v[fld]:.12f} моё {mine:.12f}")
        rec(f"якорь D1 {sid}", abs(d1m - v["d1_full"]) < 1e-9, f"манифест {v['d1_full']:.12f} моё {d1m:.12f}")
        rec(f"якорь M17 dev {sid}", abs(float(itog.loc[(h, key), "M17_dev"]) - v["m17_dev"]) < 1e-9, f"манифест {v['m17_dev']:.12f} моё {itog.loc[(h, key), 'M17_dev']:.12f}")
    for h, sid, kl in ((1, "T1-FULL-FINAL", "KL1"), (5, "T1c10.E1", "KL1"), (22, "UPR8.HJ22.N1", "KL0")):
        v = [x for x in json.load(open(V.ROOT / f"docs/otchety/gl3v/FIX/FIX_h{h}.json"))["versions"] if x["series_id"] == sid and x["kl"] == kl][0]
        mine = float(dm[(dm.h == h) & (dm.base == "exact") & (dm.ser == "cur") & (dm.window == "full")].m17_b.iloc[0])
        rec(f"якорь M17 точной HAR-J {sid}", abs(mine - v["m17_full_cal"]) < 5e-5, f"манифест {v['m17_full_cal']:.6f} моё {mine:.6f}")
    # 2. перебор КЛ1
    rng = np.random.default_rng(7)
    for h, stem in ((1, "UPR8/UPR8.XG1.I120"), (5, "LEST/XG5/LEST.XG5.XL6")):
        tick = sorted(V.frame(V.PRINT / f"xgboost_h{h}_annual.parquet", "rv_pred", "rv_actual")["ticker"].unique())
        tp = V.tp_panel(h, tick)
        fr = pd.concat([V.frame(V.RG / f"{stem}_{w}_s42.parquet", "F", "y") for w in ("dev", "add")], ignore_index=True)
        cal = V.kl1(fr, tp)
        c_fast = (cal["f"] / fr["f"]).to_numpy()
        ds = list(rng.choice(np.sort(fr["date"].unique()), 40, replace=False)) + [fr["date"].min(), fr["date"].max()]
        br = V.kl1_brute(fr, tp, ds)
        mx = 0.0
        for d in ds:
            i = np.flatnonzero(fr["date"].to_numpy() == d)[0]
            mx = max(mx, abs(c_fast[i] - br[d]))
        rec(f"КЛ1 перебор против cumsum h{h} (42 даты)", mx < 1e-12, f"max|Δc| {mx:.2e}; c ∈ [{c_fast.min():.4f}, {c_fast.max():.4f}]")
    # 3. КЛ1 на сыром HAR-J h1
    raw = pd.read_parquet(V.RG / "T1/T1-FULL-FINAL_h1.parquet", filters=[("date", "<=", V.LAST)])
    raw["date"] = pd.to_datetime(raw["date"])
    tick = sorted(raw["ticker"].unique())
    tp1 = V.tp_panel(1, tick)
    ref = V.frame(V.RG / "KAL/KAL.HARJ.KL1.full.h1.parquet", "f_s0", "rv")
    for col in ("f",):  # столбец F сырого файла — не прогноз RV (другая шкала), в пробу не берётся
        r = raw[["date", "ticker", "y", col]].rename(columns={"y": "rv", col: "f"})
        r = r[r["date"].dt.year.between(2017, 2025)].reset_index(drop=True)
        m = r.merge(ref, on=["date", "ticker"], suffixes=("", "_ref"))
        raw_ratio = float(np.nanmax(np.abs(m["f"] / m["f_ref"] - 1)))
        cal = V.kl1(r, tp1).merge(ref, on=["date", "ticker"], suffixes=("", "_ref"))
        rel = float(np.abs(cal["f"] / cal["f_ref"] - 1).max())
        rec(f"КЛ1 сырой HAR-J h1 (столбец {col}) → KAL.HARJ.KL1.full.h1", rel < 1e-6, f"строк {len(cal)}, max отн. расхождение {rel:.2e} (сырой/калиброванный: {raw_ratio:.3f})")
    # 4. t⁺ и y
    for h, p, fc in ((1, "KAL/KAL.HARJ.KL1.full.h1.parquet", None), (5, "T1/T1c10.E1.KL1.full.h5.parquet", None), (22, "UPR8/UPR8.HJ22.N1_full.parquet", None)):
        d = V.rd(V.RG / p)
        d = d[d["date"].dt.year.between(2017, 2025)]
        t = V.tp_panel(h, sorted(d["ticker"].unique()))
        m = d.merge(t, on=["date", "ticker"], how="left", suffixes=("", "_m"))
        d_tp = pd.to_datetime(m["tp"])
        have = m["tp_m"].notna()
        eq = (d_tp[have] == m["tp_m"][have]).all()
        beyond = (d_tp[~have] > V.LAST).all()
        yok = np.allclose(m["rv"][m["y"].notna()], m["y"][m["y"].notna()], rtol=1e-9)
        rec(f"t⁺ панели = t⁺ файла HAR-J h{h}", eq and beyond, f"в окне {int(have.sum())} строк совпали, вне окна {int((~have).sum())} строк с t⁺ > 2025: {bool(beyond)}")
        rec(f"цель y панели = rv ряда h{h}", yok, "allclose rtol 1e-9")
    # 5. печатный тест 2019
    pr = {1: 0.277, 5: 0.396, 22: 0.470}
    for h in (1, 5, 22):
        d = pd.read_parquet(V.ROOT / f"moex_volatility/results/final/data/predictions_test2019/xgboost_h{h}.parquet")
        d["date"] = pd.to_datetime(d["date"])
        assert d["date"].max() <= pd.Timestamp("2019-12-31")
        d = d[d["rv_actual"] > 0]
        q = float(V.qlike(d["rv_actual"], d["rv_pred"]).mean())
        rec(f"печатный тест 2019 h{h}: QLIKE против печати {pr[h]}", abs(q - pr[h]) <= 0.001, f"моё {q:.6f}, строк {len(d)}, даты {d['date'].min().date()}…{d['date'].max().date()}")
    # 6. даты кадров
    mx = V.rd(V.PANEL, ["date"])["date"].max()
    rec("панель features_all прочитана с фильтром date ≤ 2025-12-31", mx <= V.LAST, f"max {mx.date()}")
    pd.DataFrame(res).to_csv(OUT / "V_KONTROLI.csv", index=False)
    return 0 if all(r["ok"] for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
