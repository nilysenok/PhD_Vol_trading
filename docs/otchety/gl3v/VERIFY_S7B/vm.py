"""VERIFY_S7B (G7, G11): мутанты решения (42) и таблица сложности (43) по моим рядам и метам авторов; проверка «одно зерно — это то, что объявлено».
Запуск: PYTHONPATH=<корень> python3 -W ignore vm.py -> mut_s7b.csv, cx_s7b.csv, seeds_s7b.csv"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/VERIFY_R5S"))
import vboot as B  # noqa: E402
import vlib as V  # noqa: E402
import vsel as S  # noqa: E402

V.ROOT = str(ROOT) + "/"
V.RG = V.ROOT + "data/regen/gl3v/"
RG = ROOT / "data/regen/gl3v"
warnings.filterwarnings("ignore")
np.seterr(all="ignore")
MX = lambda tag: pd.read_parquet(HERE / f"mine_{tag}.parquet")  # noqa: E731
fr = lambda df, h, rv, f: V.frame(df, h, rv=rv, f=f)  # noqa: E731
SEEDS = (42, 43, 44)


def dec(cand, base, h, kl_c=None, kl_b=None):
    sb, sc = S.select(base, h), S.select(cand, h)
    pc, pb = kl_c or sc["pick"], kl_b or sb["pick"]
    L = V.pair(S.final_frames(cand, pc), S.final_frames(base, pb), h, "dev")
    d = B.decision(L, h)
    return {"КЛ_кандидат": pc, "КЛ_база": pb, "потеря_%": d["loss"], "верх_%": d["up_replica"], "принята": bool(d["loss"] <= 0.5 and d["up_replica"] <= 1.0)}


rows = []
x2b = [fr(MX(f"x2_D1_s{s}"), 5, "y", "F") for s in SEEDS]
x2c = [fr(MX(f"x2_K2_s{s}"), 5, "y", "F") for s in SEEDS]
l1b = [fr(MX(f"l1_R2_s{s}"), 5, "rv", "f") for s in SEEDS]
l1c = [fr(MX(f"l1_S1_s{s}"), 5, "rv", "f") for s in SEEDS]
x1b = [fr(MX(f"x1_G120_s{s}"), 1, "y", "F") for s in SEEDS]
x1c = [fr(MX("x1_D4_s42"), 1, "y", "F")]
for name, h, c, b in (("XGB h5 K2", 5, x2c, x2b), ("LightGBM h5 K2", 5, l1c, l1b), ("XGB h1 S1", 1, x1c, x1b)):
    rows.append({"объект": name, "вариант": "честно: кандидат по зёрнам, база — среднее трёх зёрен (61)", **dec(c, b, h)})
    rows.append({"объект": name, "вариант": "МУТАНТ № 221 а: база — только первое зерно (42)", **dec(c, b[:1], h)})
    rows.append({"объект": name, "вариант": "МУТАНТ № 221 а: кандидат — только первое зерно (42)", **dec(c[:1], b, h)})
    rows.append({"объект": name, "вариант": "МУТАНТ (37): КЛ0 вместо КЛ на собственном ряде", **dec(c, b, h, kl_c="KL0", kl_b="KL0")})
    rows.append({"объект": name, "вариант": "МУТАНТ (37): КЛ базы взята вместо КЛ кандидата (чужой ряд)", **dec(c, b, h, kl_c=S.select(b, h)["pick"])})
M = pd.DataFrame(rows)
M.to_csv(HERE / "mut_s7b.csv", index=False)
pd.set_option("display.width", 250)
print(M.round(4).to_string())

# сложность (43): листья на модель из мета рядов авторов (средние по якорям и зёрнам), входы, зёрна
def leaves(paths, key="leaves", sel=None):
    v = []
    for p in paths:
        m = json.loads((RG / p).read_text())["models"]
        v += [x[key] for x in m if sel is None or x.get("anchor", x.get("model_year")) in sel]
    return float(np.mean(v)), len(v)


CX = []
def add(obj, paths, inputs, seeds, extra=""):
    lv, n = leaves(paths)
    CX.append({"версия": obj, "входов": inputs, "листьев_на_модель": lv, "зёрен": seeds, "листьев_всего": lv * seeds, "моделей": n, "примечание": extra})


# XGBoost h5
for nm, id_, inp in (("T2S2.D1 (база)", None, 8), ("T2S5.F7", "F7", 7), ("T2S5.T300", "T300", 8), ("T2S5.T200", "T200", 8), ("T2S5.K2", "K2", 7)):
    if id_:
        add(nm, [f"T2/T2S5.{id_}_h5_dev_s{s}.json" for s in SEEDS] + [f"T2/T2S5.{id_}_h5_add_s{s}.json" for s in SEEDS], inp, 3)
    else:
        m = json.loads((RG / "U/T2S2/D1_h5.json").read_text())["models"]
        lv = float(np.mean([x["leaves"] for x in m]))
        CX.append({"версия": nm, "входов": inp, "листьев_на_модель": lv, "зёрен": 3, "листьев_всего": lv * 3, "моделей": len(m), "примечание": "мета базы"})
# XGBoost h1
add("T2S5.S1 (одно зерно)", ["T2/T2S5.S1_h1_dev_s42.json", "T2/T2S5.S1_h1_add_s42.json"], 234, 1)
m = json.loads((RG / "U/T2S3/S1_h1.json").read_text()) if (RG / "U/T2S3/S1_h1.json").exists() else None
for nm, tag, sd in (("T2S3.G120 (база решений, 3 зерна)", "x1_G120", 3), ("T2S3.S1 = G120 зерно 42 (действующая рекомендованная)", "x1_G120", 1), ("T2S5.S1 = D4 зерно 42 (моё переобучение)", "x1_D4", 1)):
    ls = []
    for s in (SEEDS if sd == 3 else (42,)):
        ls += [x["leaves"] for x in json.loads((HERE / f"mine_{tag}_s{s}.json").read_text())]
    CX.append({"версия": nm, "входов": 234, "листьев_на_модель": float(np.mean(ls)), "зёрен": sd, "листьев_всего": float(np.mean(ls)) * sd, "моделей": len(ls), "примечание": "мои листья"})
# LightGBM h5
for nm, tag, inp, sd in (("T3S2.R2 (база решений)", "l1_R2", 23, 3), ("T3S4.F15 (ES, 3 зерна)", "l1_F15", 15, 3), ("T3S4.GF250=ABL (3 зерна)", "l1_ABL", 23, 3), ("T3S4.K2 (3 зерна)", "l1_S1", 15, 3), ("T3S4.S1 (одно зерно)", "l1_S1", 15, 1)):
    ls = []
    for s in (SEEDS if sd == 3 else (42,)):
        p = HERE / f"mine_{tag}_s{s}.json"
        if p.exists():
            ls += [x["leaves"] for x in json.loads(p.read_text())]
    CX.append({"версия": nm, "входов": inp, "листьев_на_модель": float(np.mean(ls)), "зёрен": sd, "листьев_всего": float(np.mean(ls)) * sd, "моделей": len(ls), "примечание": "мои листья (F15 и ABL — одно зерно 42, у 3 зёрен по метам авторов близко)"})
add("T3S3.h5.S1 (действующая рекомендованная)", ["T3/T3S3.h5.S1.h5.s42.json", "T3/T3S3.h5.S1.full.h5.s42.json"], 23, 1, "мета автора")
CXD = pd.DataFrame(CX)
CXD.to_csv(HERE / "cx_s7b.csv", index=False)
print(CXD.round(1).to_string())

# «одно зерно — то, что объявлено»: у принятых S1 ровно одно зерно 42 в файле, в мете, в имени
S_ = []
for nm, f in (("XGB h1 T2S5.S1 dev", "T2/T2S5.S1_h1_dev_s42"), ("XGB h1 T2S5.S1 add", "T2/T2S5.S1_h1_add_s42"), ("XGB h5 T2S5.K2 dev s42", "T2/T2S5.K2_h5_dev_s42"), ("XGB h5 T2S5.K2 dev s43", "T2/T2S5.K2_h5_dev_s43"),
              ("XGB h5 T2S5.K2 dev s44", "T2/T2S5.K2_h5_dev_s44"), ("LightGBM h5 T3S4.S1 dev", "T3/T3S4.h5.S1.h5.s42"), ("LightGBM h5 T3S4.S1 full", "T3/T3S4.h5.S1.full.h5.s42")):
    d = pd.read_parquet(RG / f"{f}.parquet")
    m = json.loads((RG / f"{f}.json").read_text())
    cfg = m.get("cfg", {})
    S_.append({"ряд": nm, "столбец seed в ряду": sorted(d["seed"].unique().tolist()) if "seed" in d.columns else "нет столбца", "seed в мете": m.get("seed"), "зёрна в cfg": cfg.get("seeds"), "строк": len(d), "дубли (дата,бумага)": int(d.duplicated(["date", "ticker"]).sum())})
SD = pd.DataFrame(S_)
SD.to_csv(HERE / "seeds_s7b.csv", index=False)
print(SD.to_string())
