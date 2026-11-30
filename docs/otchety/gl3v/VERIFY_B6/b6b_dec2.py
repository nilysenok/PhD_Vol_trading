"""VERIFY_B6 (Р7-VB6b): все ступени трёх упрощений — решение (42) своим кодом (библиотека проверяющего Р5-VERS), М17 каждого варианта КЛ против строк `res` реестра, роли (92).
Новая версия `b6_dec2.py` (актуальные имена T3S3; прежнюю часть «моё переобучение против рядов авторов» заменяет `b6b_cmp.py`, а вложения — тоже там).

(1) решение (42): h1 — D6, R2, G120, S1 (dev-часть) против T2-FULL; h22 — D3, D1, S1, Kc против K3; h5 — G250, ABL (диагностика, КЛ G250), S1 против T3S2.R2;
(2) для каждой ступени и варианта КЛ0…КЛ6b: моя М17 dev против `res.qlike_dev` реестра (id и id.KLx), а также `.full` (G120, S1 h1; S1 h5) — окно full 2017–2025;
(3) роли (92): точная = наименьшая М17 dev среди принятых и базы; простая = наименьшая (листья × зёрна, входы, моделей) среди принятых и базы; листья — из мет рядов (T3S3, T2S3, T2S4: дедуп по якорю).
Прежний `dec2_b6.csv` только читается (сверка). Запуск: PYTHONPATH=<корень> python3 -W ignore b6b_dec2.py → dec2_b6b.csv, regcmp_b6b.csv, roles_b6b.csv
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/VERIFY_R5S"))
import vboot as B  # noqa: E402
import vlib as V  # noqa: E402
import vsel as S  # noqa: E402

V.ROOT = str(ROOT) + "/"
V.RG = V.ROOT + "data/regen/gl3v/"
warnings.filterwarnings("ignore")
np.seterr(all="ignore")
RG = ROOT / "data/regen/gl3v"
RD = lambda p: pd.read_parquet(V.RG + p)  # noqa: E731
fr = lambda df, h, rv, f: V.frame(df, h, rv=rv, f=f)  # noqa: E731
seeds = (42, 43, 44)
R = pd.read_csv(ROOT / "docs/otchety/gl3v/REESTR.csv", dtype=str)
RES = {r.id: float(r.qlike_dev) for r in R[R["kind"] == "res"].itertuples() if isinstance(r.qlike_dev, str)}

T3 = "T3/T3S3.h5"
LAD = {  # (метка, h, id реестра, кадры dev, кадры full (или None), столбцы (rv, f), мета-JSON(ы) для листьев, зёрна, входов)
    1: [("T2S3.D6", "T2S3.D6", [f"U/T2S3/D6_h1_dev_s{s}.parquet" for s in seeds], None, ["U/T2S3/D6_h1_dev.json"], 3, 234),
        ("T2S3.R2", "T2S3.R2", [f"U/T2S3/R2_h1_dev_s{s}.parquet" for s in seeds], None, ["U/T2S3/R2_h1_dev.json"], 3, 234),
        ("T2S3.G120", "T2S3.G120", [f"U/T2S3/G120_h1_dev_s{s}.parquet" for s in seeds], [[f"U/T2S3/G120_h1_dev_s{s}.parquet", f"U/T2S3/G120_h1_add_s{s}.parquet"] for s in seeds], ["U/T2S3/G120_h1_dev.json", "U/T2S3/G120_h1_add.json"], 3, 234),
        ("T2S3.S1", "T2S3.S1", ["U/T2S3/S1_h1_dev_s42.parquet"], [["U/T2S3/S1_h1_dev_s42.parquet", "U/T2S3/S1_h1_add_s42.parquet"]], ["U/T2S3/S1_h1_dev.json", "U/T2S3/S1_h1_add.json"], 1, 234)],
    22: [("T2S4.D3", "T2S4.D3", [f"U/T2S4/D3_h22_s{s}.parquet" for s in seeds], None, ["U/T2S4/D3_h22.json"], 3, 1),
         ("T2S4.D1", "T2S4.D1", [f"U/T2S4/D1_h22_s{s}.parquet" for s in seeds], None, ["U/T2S4/D1_h22.json"], 3, 1),
         ("T2S4.S1", "T2S4.S1", ["U/T2S4/S1_h22_s42.parquet"], None, ["U/T2S4/S1_h22.json"], 1, 1),
         ("T2S4.Kc", "T2S4.Kc", ["U/T2S4/Kc_h22_s42.parquet"], None, ["U/T2S4/Kc_h22.json"], 1, 1)],
    5: [("T3S3.G250", "T3S3.h5.G250", [f"{T3}.G250.h5.s{s}.parquet" for s in seeds], None, [f"{T3}.G250.h5.s42.json"], 3, 23),
        ("T3S3.ABL", "T3S3.h5.ABL", [f"{T3}.ABL.h5.s{s}.parquet" for s in seeds], None, [f"{T3}.ABL.h5.s42.json"], 3, 23),
        ("T3S3.S1", "T3S3.h5.S1", [f"{T3}.S1.h5.s42.parquet"], [[f"{T3}.S1.h5.s42.parquet", f"{T3}.S1.full.h5.s42.parquet"]], [f"{T3}.S1.h5.s42.json", f"{T3}.S1.full.h5.s42.json"], 1, 23)],
}
COLS = {1: ("y", "F"), 22: ("y", "F"), 5: ("rv", "f")}
BASE = {1: ("T2-FULL", [f"T2/T2-FULL_h1_s{s}.parquet" for s in seeds], ["U/T2S3/B_control_h1.json"], 234),
        22: ("T2S2.K3", [f"U/T2S2/K3_h22_s{s}.parquet" for s in seeds], ["U/T2S4/K3_control_h22.json"], 1),
        5: ("T3S2.R2", [f"T3/T3S2.R2.h5.s{s}.parquet" for s in seeds], [f"{T3}.B_control.json"], 23)}


def leaves_mean(jsons):
    """Среднее листьев модели по якорям без повторов (якорь, зерно) — как в (43)."""
    seen, lv = set(), []
    for j in jsons:
        d = json.loads((RG / j).read_text())
        for m in d["models"]:
            key = (m.get("seed", d.get("seed", 0)), m.get("anchor", m.get("model_year")))
            if key not in seen:
                seen.add(key)
                lv.append(m["leaves"])
    return float(np.mean(lv)), len(seen)


dec, regc, roles = [], [], []
for h, rungs in LAD.items():
    rv, f = COLS[h]
    bname, bfiles, bjson, bfeat = BASE[h]
    base = [fr(RD(p), h, rv, f) for p in bfiles]
    sb = S.select(base, h)
    bfin = S.final_frames(base, sb["pick"])
    bl, bn = leaves_mean(bjson)
    cand_rows = [{"ступень": bname, "h": h, "принята": True, "база": True, "М17": None, "листья_модель": bl, "зёрна": 3, "входов": bfeat, "моделей": bn // 3 if bn % 3 == 0 else bn}]
    g250_pick = None
    for lab, rid, files, fullfiles, jsons, nseed, nfeat in rungs:
        raw = [fr(RD(p), h, rv, f) for p in files]
        sc = S.select(raw, h)
        pick = sc["pick"]
        if lab == "T3S3.ABL":
            pick = g250_pick  # диагностика без собственной калибровки: КЛ ступени G250 (по тексту отчёта авторов)
        if lab == "T3S3.G250":
            g250_pick = pick
        fin = S.final_frames(raw, pick)
        L = V.pair(fin, bfin, h, "dev")
        d = B.decision(L, h)
        acc = bool(d["loss"] <= 0.5 and d["up_own_big"] <= 1.0)
        dec.append({"ступень": lab, "h": h, "КЛ_база": sb["pick"], "КЛ_кандидат": pick, "М17_кандидат": V.m17(L, "a"), "М17_база": V.m17(L, "b"), "потеря_%": d["loss"], "верх_replica_%": d["up_replica"], "верх_own_B20000_%": d["up_own_big"],
                    "(а)": d["loss"] <= 0.5, "(б)": d["up_own_big"] <= 1.0, "принята": acc})
        print(dec[-1], flush=True)
        # реестр: res(id) = М17 dev финального ряда; res(id.KLx) = М17 варианта; ABL — без собственных КЛ
        for v, r in sc["rows"].items():
            if lab != "T3S3.ABL":
                regc.append({"id": f"{rid}.{v}", "моя_М17": r["M17"], "реестр": RES.get(f"{rid}.{v}", np.nan)})
        regc.append({"id": rid, "моя_М17": V.m17(L, "a"), "реестр": RES.get(rid, np.nan)})
        if fullfiles:
            ffr = [fr(pd.concat([RD(p) for p in fl], ignore_index=True), h, rv, f) for fl in fullfiles]
            Lf = V.pair(S.final_frames(ffr, pick), S.final_frames(ffr, pick), h, "full")  # a = собственные потери ряда (М17 full ряда без базы)
            regc.append({"id": f"{rid}.full", "моя_М17": V.m17(Lf, "a"), "реестр": RES.get(f"{rid}.full", np.nan)})
        lm, nm = leaves_mean(jsons)
        cand_rows.append({"ступень": lab, "h": h, "принята": acc and lab != "T3S3.ABL", "база": False, "М17": V.m17(L, "a"), "листья_модель": lm, "зёрна": nseed, "входов": nfeat, "моделей": nm // nseed if nm % nseed == 0 else nm})
        cand_rows[0]["М17"] = V.m17(L, "b")
    # роли (92): среди принятых и базы
    ok = [r for r in cand_rows if r["принята"]]
    acc_best = min(ok, key=lambda r: r["М17"])
    sim = min(ok, key=lambda r: (round(r["листья_модель"] * r["зёрна"]), r["входов"], r["моделей"]))
    for r in cand_rows:
        roles.append({**r, "листья_x_зёрна": round(r["листья_модель"] * r["зёрна"]), "точная": r is acc_best, "простая": r is sim})

# сверка с прежней таблицей 29.11 по общим ступеням (имена T3S3 в прежней — «T3S3.G250», «T3S3.S1 (dev)»)
D = pd.DataFrame(dec)
D.to_csv(OUT / "dec2_b6b.csv", index=False)
RC = pd.DataFrame(regc)
RC["разн"] = (RC["моя_М17"] - RC["реестр"]).abs()
RC["равны_1e-12"] = RC["разн"] <= 1e-12
RC.to_csv(OUT / "regcmp_b6b.csv", index=False)
RO = pd.DataFrame(roles)
RO.to_csv(OUT / "roles_b6b.csv", index=False)
old = pd.read_csv(OUT / "dec2_b6.csv")
ren = {"T2S3.D6": "T2S3.D6", "T2S3.R2": "T2S3.R2", "T2S3.G120": "T2S3.G120", "T2S3.S1": "T2S3.S1 (dev-часть)", "T2S4.D3": "T2S4.D3", "T2S4.D1": "T2S4.D1", "T2S4.S1": "T2S4.S1", "T3S3.G250": "T3S3.G250", "T3S3.S1": "T3S3.S1 (dev)"}
cmpd = []
for r in D.to_dict("records"):
    if r["ступень"] not in ren:
        continue
    o = old[old["ступень"] == ren[r["ступень"]]].iloc[0]
    cmpd.append({"ступень": r["ступень"], "потеря_нов": r["потеря_%"], "потеря_стар": o["потеря_%"], "верх_нов": r["верх_own_B20000_%"], "верх_стар": o["верх_own_B20000_%"], "принята_нов": r["принята"], "принята_стар": bool(o["принята"]),
                 "равны": bool(abs(r["потеря_%"] - o["потеря_%"]) < 1e-9 and abs(r["верх_own_B20000_%"] - o["верх_own_B20000_%"]) < 1e-9 and bool(r["принята"]) == bool(o["принята"]))})
CD = pd.DataFrame(cmpd)
CD.to_csv(OUT / "dec2_vs_old_b6b.csv", index=False)
print(D.round(4).to_string(index=False))
print(CD.to_string(index=False))
print(RC.round(6).to_string(index=False))
print("реестр: сверено", int(RC["реестр"].notna().sum()), "из", len(RC), "равны 1e-12:", int(RC["равны_1e-12"].sum()))
print(RO[["h", "ступень", "принята", "база", "М17", "листья_модель", "зёрна", "листья_x_зёрна", "входов", "моделей", "точная", "простая"]].round(4).to_string(index=False))
