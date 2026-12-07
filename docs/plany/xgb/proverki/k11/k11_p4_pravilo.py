"""К11-П п. 4: правило выбора карточки К11 п. 4 своим кодом по krug_11/STUPENI_K11.csv; охват попыток в POPYTKI.csv.
Правило (карточка): допущена пара (ступень, форма), у которой в чтении А full и тест 2019 не выше целей (h1 0,390/0,270; h5 0,930/0,385; h22 1,100/0,459) и для h5, h22 full не выше 0,700/0,855.
Версия - на ОДНОЙ из шести опор. h5, h22: общие деревья (ov{u}), лучшая по dev среди допущенных. h1: лучшая по dev среди допущенных ov и ob; если лучшая - ob и лучшая допущенная ov хуже не более чем на 0,1 % (относительно) - ov.
Опора: среди тех, у кого допущенная пара есть на всех трёх h, - наименьшее среднее отношение dev выбранной пары к dev HAR-J K14 (dev K14 считается здесь своим кодом из рядов K14).
Запуск: OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 docs/plany/xgb/proverki/k11/k11_p4_pravilo.py"""
import csv
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, "docs/plany/xgb/proverki/k11")
import k11_metriki as M  # noqa: E402

D = "docs/plany/xgb/tik/"
SIX = ("lpc62k", "lpc62g", "lpc62m", "l0c62g", "lxc62g", "lxc62m")
TGT = {1: (0.390, 0.270, None), 5: (0.930, 0.385, 0.700), 22: (1.100, 0.459, 0.855)}
PAIR_TOL = 0.001


def num(s: str) -> float:
    return float(s.replace(",", "."))


def k14_dev(h: int) -> float:
    k = M.k14_rows(h)
    k = k[(k["rv"] > 0) & (k["tp"] <= pd.Timestamp("2021-12-31")) & k["date"].dt.year.between(2017, 2021)]
    r = k["rv"].to_numpy(float) / k["f"].to_numpy(float)
    return float(pd.Series(r - np.log(r) - 1).groupby(k["ticker"].to_numpy()).mean().mean())


def admitted(r: dict, h: int) -> bool:
    full, t19, plus = TGT[h]
    ok = num(r["M17_full_A"]) <= full and num(r["M17_2019"]) <= t19
    return ok and (plus is None or num(r["M17_full_A"]) <= plus)


def choose(rows: list, o: str, h: int, tol: float = PAIR_TOL, relative: bool = True):
    adm = [r for r in rows if r["gruppa"] == o and int(r["h"]) == h and r["rol"] == "vybor" and admitted(r, h)]
    v = [r for r in adm if r["konstr"].startswith("v")]
    b = [r for r in adm if r["konstr"].startswith("b")] if h == 1 else []
    bv = min(v, key=lambda r: num(r["M17_dev"])) if v else None
    bb = min(b, key=lambda r: num(r["M17_dev"])) if b else None
    if bv and bb:
        dv, db = num(bv["M17_dev"]), num(bb["M17_dev"])
        gap = (dv - db) / db if relative else (dv - db)
        return (bv if (dv <= db or gap <= tol) else bb), len(adm)
    return (bv or bb), len(adm)


def run(rows: list, kd: dict, **kw) -> dict:
    res = {}
    for o in SIX:
        pick = {h: choose(rows, o, h, **kw) for h in (1, 5, 22)}
        if all(p[0] for p in pick.values()):
            ratio = float(np.mean([num(pick[h][0]["M17_dev"]) / kd[h] for h in (1, 5, 22)]))
            res[o] = (ratio, {h: (pick[h][0]["stupen"], pick[h][0]["forma"], pick[h][1]) for h in pick})
    return res


if __name__ == "__main__":
    rows = list(csv.DictReader(open(D + "krug_11/STUPENI_K11.csv"), delimiter=";"))
    print("строк STUPENI:", len(rows), "пар (ступень, форма):", len({(r["stupen"], r["forma"]) for r in rows}))
    kd = {h: k14_dev(h) for h in (1, 5, 22)}
    print("dev K14 (свой счёт):", {h: round(v, 6) for h, v in kd.items()})
    # допуск в файле против своего
    mism = [(r["stupen"], r["forma"], r["h"]) for r in rows if (r["dopusk"] == "да") != admitted(r, int(r["h"]))]
    print("расхождений допуска (файл против своего правила):", len(mism), mism[:5])
    print("допущено строк всего:", sum(admitted(r, int(r["h"])) for r in rows), "из них опоры:", pd.Series([r["gruppa"] for r in rows if admitted(r, int(r["h"]))]).value_counts().to_dict())
    res = run(rows, kd)
    for o, (ratio, p) in sorted(res.items(), key=lambda x: x[1][0]):
        print(f"  {o}: среднее отношение {ratio:.6f}; " + "; ".join(f"h{h} {p[h][0]} {p[h][1]} (допущено пар {p[h][2]})" for h in p))
    best = min(res, key=lambda o: res[o][0])
    print("выбор:", best, res[best][1])
    vyb = list(csv.DictReader(open(D + "krug_11/VYBOR_K11.csv"), delimiter=";"))
    same = all((res[best][1][int(v["h"])][0], res[best][1][int(v["h"])][1]) == (v["stupen"], v["forma"]) for v in vyb)
    print("совпало с VYBOR_K11.csv:", same, [(v["h"], v["stupen"], v["forma"]) for v in vyb])
    # устойчивость трактовок: допуск 0,1 % абсолютный (разность dev), допуск 0 / 1 %
    for lab, kw in (("0,1 % абс.", dict(relative=False)), ("допуск 0", dict(tol=0.0)), ("допуск 1 %", dict(tol=0.01))):
        r2 = run(rows, kd, **kw)
        b2 = min(r2, key=lambda o: r2[o][0])
        print(f"трактовка {lab}: выбор {b2}", {h: r2[b2][1][h][:2] for h in (1, 5, 22)})
    # охват попыток
    pop = list(csv.DictReader(open(D + "POPYTKI.csv"), delimiter=";"))
    k11 = [p for p in pop if p["krug"] == "11"]
    ids = [int(p["popytka"]) for p in pop]
    pairs = {(r["stupen"], r["forma"]) for r in rows}
    pp = [(p["stupen"], p["forma"]) for p in k11]
    print("POPYTKI: всего", len(pop), "id подряд 1..N:", ids == list(range(1, len(ids) + 1)), "круг 11:", len(k11), f"id {k11[0]['popytka']}..{k11[-1]['popytka']}",
          "дублей пар:", len(pp) - len(set(pp)), "пары STUPENI ⊆ POPYTKI:", pairs <= set(pp), "пар STUPENI:", len(pairs), "пар POPYTKI круга 11 вне STUPENI:", len(set(pp) - pairs))
    print("sha_vhodov / sha_koda у круга 11:", {p["sha_vhodov"][:12] for p in k11}, {p["sha_koda"][:12] for p in k11}, "время:", {p["data_vremya"] for p in k11})
    prev = {(p["stupen"], p["forma"]) for p in pop if p["krug"] != "11"}
    print("пар круга 11, уже открытых в прежних кругах (повторные открытия):", len(set(pp) & prev))
