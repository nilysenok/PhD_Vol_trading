"""Сверка чисел карточки LESTNICA.md (HAR-J h1) с первичными отчётными таблицами. Только чтение, расчётов моделей нет.

Запуск: python3 -I docs/plany/lestnicy/HJ1/scripts/sverka_hj1.py [корень]   (корень по умолчанию — три уровня выше каталога docs)
Читает только: docs/otchety/gl3v/{UPR11/decisions_HJ1.json, T1/S7/*.csv, T1/S7/S7_DEV.md, T1/S3/*, COVERAGE/TSELI_12.csv, REESTR.csv, L0/N_PRIOR.csv}.
`data/`, выборка 2026 не открываются.
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[4]
G = ROOT / "docs/otchety/gl3v"
TARGET = 0.480
GATE = 0.97 * TARGET


def s(m17):
    return (TARGET - m17) / TARGET * 100


def losses(tab, cand, key):
    """потеря М17 кандидата против BASE (= K1E1), %, по строкам таблицы S7 (h = 1)"""
    rows = [r for r in tab if r["h"] == "1"]
    base = {r[key]: float(r["m17" if key == "year" else "qlike"]) for r in rows if r["cand"] == "BASE"}
    cand_v = {r[key]: float(r["m17" if key == "year" else "qlike"]) for r in rows if r["cand"] == cand}
    return {k: (cand_v[k] / base[k] - 1) * 100 for k in base}


def main():
    out = {}
    print(f"ворота цели: 0,97 x {TARGET} = {GATE:.4f}")
    d = json.load(open(G / "UPR11/decisions_HJ1.json"))
    base = d["base"]["m17"]
    print(f"K1E1 (base): dev {base['dev']:.4f} full {base['full']:.4f} S {s(base['full']):.1f} %")
    R9 = d["full"]["UPR11.HJ1.R9"]
    print(f"R9: dev {[x for x in d['steps'] if x['id']=='UPR11.HJ1.R9'][0]['m17_dev']:.4f} full {R9['m17_cand']:.4f} S {s(R9['m17_cand']):.1f} %; "
          f"2022-2025 cand {R9['add']['m17_cand']:.4f} ref {R9['add']['m17_ref']:.4f}")
    print("-- UPR11 (dev, против K1E1): id | dev M17 | потеря % | макс год % | макс бумага % | годов<=1.0 | бумаг<=1.0 | кризис 2020 | params/окно/оценок dev")
    for x in d["steps"]:
        st = x["vs_base"]["stab"]
        yy = st["years"]
        tt = st["tickers"]
        print(f"{x['id']} | {x['m17_dev']:.4f} | {x['vs_base']['loss_pct']:+.2f} | {max(yy.values()):.2f} | {max(tt.values()):.2f} | "
              f"{st['years_ok']}/5 | {st['tickers_ok']}/17 | {x['vs_base']['crisis']['2020-02…04']:+.2f} | {x['cx']['params']}/{x['cx']['window']}/{x['cx']['estimates']}")
        out[x["id"].split(".")[-1]] = (max(yy.values()), max(tt.values()), st["years_ok"], st["tickers_ok"])
    ys = list(csv.DictReader(open(G / "T1/S7/s7_dev_years.csv")))
    ts = list(csv.DictReader(open(G / "T1/S7/s7_dev_ticks.csv")))
    print("-- S7 (dev, h1, против BASE = K1E1): кандидат | макс год % | макс бумага % | годов<=1.0 | бумаг<=1.0 | бумаг<=6.7 | лет<=3.6")
    for c in ("E2", "G80", "G94", "HARRV"):
        ly, lt = losses(ys, c, "year"), losses(ts, c, "ticker")
        print(f"{c} | {max(ly.values()):.2f} ({max(ly, key=ly.get)}) | {max(lt.values()):.2f} ({max(lt, key=lt.get)}) | "
              f"{sum(v <= 1.0 for v in ly.values())}/5 | {sum(v <= 1.0 for v in lt.values())}/17 | {sum(v <= 6.7 for v in lt.values())}/17 | {sum(v <= 3.6 for v in ly.values())}/5")
        out[c] = (max(ly.values()), max(lt.values()), sum(v <= 1.0 for v in ly.values()), sum(v <= 1.0 for v in lt.values()))
    md = (G / "T1/S7/S7_DEV.md").read_text(encoding="utf-8").splitlines()
    for line in md:
        m = re.match(r"\| (T1S7\.h1\.(E2|G94|G80))\b.*", line)
        if m:
            cells = [c.strip() for c in line.strip("|").split("|")]
            print(f"S7_DEV.md: {cells[0]} | параметров {cells[4]} | гиперпараметров {cells[5]} | М17 dev {cells[9]} | КЛ {cells[8]}")
    print("-- S3 (Cj + КЛ1; калибровка КЛ1, а не K1 внутри)")
    for r in csv.DictReader(open(G / "T1/S3/s3_dev_variants.csv")):
        if r["cand"] == "Cj" and r["variant"] == "KL1":
            print(f"Cj KL1 dev {float(r['M17']):.5f}")
    for r in csv.DictReader(open(G / "T1/S3/s3_full_rows.csv")):
        if r["cand"] == "Cj" and r["h"] == "1":
            print("Cj full:", {k: r[k] for k in list(r)[:6]})
    print("-- отношение full/dev у записанных версий HAR-J h1")
    dev = {"K1E1": base["dev"], "R9": [x for x in d["steps"] if x["id"] == "UPR11.HJ1.R9"][0]["m17_dev"], "FINAL": 0.2836}
    full = {"K1E1": base["full"], "R9": R9["m17_cand"], "FINAL": 0.3737}
    ratios = {k: full[k] / dev[k] for k in dev}
    print({k: round(v, 3) for k, v in ratios.items()})
    lo, hi = min(ratios.values()), max(ratios.values())
    print("-- ОЦЕНКА full = dev x [мин., макс. отношение]; не измерение")
    for name, dv in (("DJ", 0.3139554879815679), ("DW", 0.2866694961084084), ("E2", 0.2847), ("G80", 0.3029), ("G94", 0.3596)):
        print(f"{name}: dev {dv:.4f} -> full {dv*lo:.4f}…{dv*hi:.4f}; S {s(dv*hi):.1f}…{s(dv*lo):.1f} %; порог {GATE:.4f}")
    rows = list(csv.DictReader(open(G / "REESTR.csv")))
    pairs = {(r["id"], r["h"]) for r in rows if r["kind"] == "reg" and r["scope"] in ("dev", "full")}
    prior = sum(int(r["n"]) for r in csv.DictReader(open(G / "L0/N_PRIOR.csv")) if r["in_n"] == "yes")
    print(f"N: пар (id,h) {len(pairs)} + прежние {prior} = {len(pairs)+prior}")
    for line in open(G / "COVERAGE/TSELI_12.csv", encoding="utf-8"):
        if line.startswith("HAR-J,h=1"):
            print("TSELI_12:", line[:110])


main()
