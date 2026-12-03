"""Сверка чисел карточки LESTNICA.md (HAR-J h1) с первичными отчётными таблицами. Только чтение, расчётов моделей нет.

Запуск: python3 -I docs/plany/lestnicy/HJ1/scripts/sverka_hj1.py [корень]   (корень по умолчанию — четыре уровня выше каталога scripts)
Читает только: docs/otchety/gl3v/{UPR11/decisions_HJ1.json, FIX/FIX_h1.json, T1/S7/*.csv, T1/S7/S7_DEV.md, T1/S3/*,
COVERAGE/TSELI_12.csv, REESTR.csv, L0/N_PRIOR.csv} и текст самой карточки. `data/`, выборка 2026 не открываются.
Все числа берутся из файлов (констант с результатами нет): цель — из TSELI_12.csv, dev/full версий HAR-J h1 — из FIX_h1.json,
dev ступеней — из decisions_HJ1.json и S7_DEV.md. Второй этап: каждое вычисленное число ищется в тексте LESTNICA.md в виде,
как оно напечатано (запятая); отсутствие — расхождение, код возврата 1.
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[5]
G = ROOT / "docs/otchety/gl3v"
DOC = ROOT / "docs/plany/lestnicy/HJ1/LESTNICA.md"
need = []  # (описание, строка, которая обязана стоять в тексте карточки)


def ru(x, nd):
    return f"{x:.{nd}f}".replace(".", ",")


def want(label, *strings):
    for s_ in strings:
        need.append((label, s_))


def comma(txt):
    return float(txt.strip().strip('"').replace(",", "."))


# --- цель и простая версия: COVERAGE/TSELI_12.csv --------------------------------------------------------------
tseli = None
for line in open(G / "COVERAGE/TSELI_12.csv", encoding="utf-8"):
    if line.startswith("HAR-J,h=1"):
        tseli = next(csv.reader([line]))
print("TSELI_12:", ",".join(tseli[:6]))
TARGET = comma(tseli[2])
GATE = 0.97 * TARGET
print(f"цель {TARGET}; ворота 0,97 x цель = {GATE:.4f}")
want("цель/ворота", ru(GATE, 4))


def s(m17):
    return (TARGET - m17) / TARGET * 100


# --- версии HAR-J h1: FIX_h1.json ------------------------------------------------------------------------------
fix = json.load(open(G / "FIX/FIX_h1.json"))
vers = [v for v in fix["versions"] if v.get("model") == "HAR-J" and v.get("h") == 1]
print("-- версии HAR-J h1 в FIX_h1.json: series_id | КЛ | dev | full | full/dev | сырой dev | сырой full | сырой full/dev")
rat_cal, rat_raw, byid = {}, {}, {}
for v in vers:
    n = v["numbers"]
    rc, rr = n["m17_full"] / n["m17_dev"], n["m17_full_raw"] / n["m17_dev_raw"]
    rat_cal[v["series_id"]], rat_raw[v["series_id"]], byid[v["series_id"]] = rc, rr, n
    print(f"{v['series_id']} | {v['kl']} | {n['m17_dev']:.4f} | {n['m17_full']:.4f} | {rc:.4f} | {n['m17_dev_raw']:.4f} | {n['m17_full_raw']:.4f} | {rr:.4f}")
all_r = list(rat_cal.values()) + list(rat_raw.values())
RLO, RHI = min(all_r), max(all_r)
k0 = [rat_cal[k] for k, v in zip(rat_cal, vers) if v["kl"] == "KL0"]  # K1 внутри модели (как у ступеней лестницы)
K0LO, K0HI = min(k0), max(k0)
arg = lambda d_, f: f(d_, key=d_.get)
print(f"отношение full/dev: все записанные (с сырыми рядами) {RLO:.4f} ({arg({**rat_cal, **{k+' raw': x for k, x in rat_raw.items()}}, min)})…"
      f"{RHI:.4f} ({arg({**rat_cal, **{k+' raw': x for k, x in rat_raw.items()}}, max)}); версии с K1 внутри (KL0): {K0LO:.4f}…{K0HI:.4f}")
want("диапазон отношений", ru(RLO, 3), ru(RHI, 3), ru(K0LO, 3), ru(K0HI, 3))

# --- решения UPR11 (dev ступеней DJ, DW, R3, R9, C1) -----------------------------------------------------------
d = json.load(open(G / "UPR11/decisions_HJ1.json"))
base = d["base"]["m17"]
print(f"K1E1 (base): dev {base['dev']:.4f} full {base['full']:.4f} S {s(base['full']):.1f} %")
want("K1E1", ru(base["dev"], 4), ru(base["full"], 4), ru(s(base["full"]), 1))
R9 = d["full"]["UPR11.HJ1.R9"]
steps = {x["id"].split(".")[-1]: x for x in d["steps"]}
print(f"R9: dev {steps['R9']['m17_dev']:.4f} full {R9['m17_cand']:.4f} S {s(R9['m17_cand']):.1f} %; 2022-2025 cand {R9['add']['m17_cand']:.4f} ref {R9['add']['m17_ref']:.4f}")
want("R9", ru(steps["R9"]["m17_dev"], 4), ru(R9["m17_cand"], 4), ru(s(R9["m17_cand"]), 1), ru(R9["add"]["m17_cand"], 4), ru(R9["add"]["m17_ref"], 4))
print("-- UPR11 (dev, против K1E1): id | dev M17 | потеря % | год мин…макс % | бумага мин…макс % | годов<=1.0 | бумаг<=1.0 | кризис 2020")
dev = {"K1E1": base["dev"]}
for k, x in steps.items():
    st, vb = x["vs_base"]["stab"], x["vs_base"]
    yy, tt = list(st["years"].values()), list(st["tickers"].values())
    print(f"{k} | {x['m17_dev']:.4f} | {vb['loss_pct']:+.2f} | {min(yy):.2f}…{max(yy):.2f} | {min(tt):.2f}…{max(tt):.2f} | {st['years_ok']}/5 | {st['tickers_ok']}/17 | {vb['crisis']['2020-02…04']:+.2f}")
    dev[k] = x["m17_dev"]
    want(f"{k} dev, макс. год / бумага", ru(x["m17_dev"], 4), ru(max(yy), 2), ru(max(tt), 2))
    if k in ("DJ", "DW", "R9"):
        want(f"{k} потеря", ru(abs(vb["loss_pct"]), 2), f"{st['years_ok']}/5", f"{st['tickers_ok']}/17")
    if k in ("DJ", "DW"):
        want(f"{k} кризис 2020", ru(abs(vb["crisis"]["2020-02…04"]), 2))
    if k == "DJ":
        want("DJ мин. год / бумага", ru(min(yy), 2), ru(min(tt), 2))

# --- S7: E2, G80, G94 ------------------------------------------------------------------------------------------
def losses(tab, cand, key):
    rows = [r for r in tab if r["h"] == "1"]
    col = "m17" if key == "year" else "qlike"
    b = {r[key]: float(r[col]) for r in rows if r["cand"] == "BASE"}
    c = {r[key]: float(r[col]) for r in rows if r["cand"] == cand}
    return {k: (c[k] / b[k] - 1) * 100 for k in b}


ys = list(csv.DictReader(open(G / "T1/S7/s7_dev_years.csv")))
ts = list(csv.DictReader(open(G / "T1/S7/s7_dev_ticks.csv")))
print("-- S7 (dev, h1, против BASE = K1E1): кандидат | макс год % | макс бумага % | годов<=1.0 | бумаг<=1.0")
for c in ("E2", "G80", "G94", "HARRV"):
    ly, lt = losses(ys, c, "year"), losses(ts, c, "ticker")
    print(f"{c} | {max(ly.values()):.2f} ({max(ly, key=ly.get)}) | {max(lt.values()):.2f} ({max(lt, key=lt.get)}) | "
          f"{sum(v <= 1.0 for v in ly.values())}/5 | {sum(v <= 1.0 for v in lt.values())}/17")
    if c != "HARRV":
        want(f"{c} S7", ru(max(ly.values()), 2), ru(max(lt.values()), 2), f"{sum(v <= 1.0 for v in ly.values())}/5", f"{sum(v <= 1.0 for v in lt.values())}/17")
for line in (G / "T1/S7/S7_DEV.md").read_text(encoding="utf-8").splitlines():
    m = re.match(r"\| T1S7\.h1\.(E2|G94|G80)\b", line)
    if m:
        cells = [c.strip() for c in line.strip("|").split("|")]
        dev[m.group(1)] = float(cells[9])
        print(f"S7_DEV.md: {m.group(1)} | параметров {cells[4]} | гиперпараметров {cells[5]} | М17 dev {cells[9]} | потеря {cells[15]}")
        want(f"{m.group(1)} dev", ru(float(cells[9]), 4))

# --- S3: Cj ----------------------------------------------------------------------------------------------------
print("-- S3 (Cj + КЛ1; калибровка КЛ1, а не K1 внутри)")
for r in csv.DictReader(open(G / "T1/S3/s3_dev_variants.csv")):
    if r["cand"] == "Cj" and r["variant"] == "KL1":
        print(f"Cj KL1 dev {float(r['M17']):.5f}")
        want("Cj dev", ru(float(r["M17"]), 5))
for r in csv.DictReader(open(G / "T1/S3/s3_full_rows.csv")):
    if r["cand"] == "Cj" and r["h"] == "1":
        print("Cj full:", {k: r[k] for k in list(r)[:6]})

# --- оценка full и условие прохождения ворот -----------------------------------------------------------------
print(f"-- УСЛОВИЕ прохождения ворот: full/dev <= {GATE:.4f} / dev. Оценка full = dev x [отношение]; не измерение")
print(f"   записанные отношения: все {RLO:.3f}…{RHI:.3f}; KL0 {K0LO:.3f}…{K0HI:.3f}")
for name in ("DJ", "DW", "E2", "G80", "G94"):
    dv = dev[name]
    rstar = GATE / dv
    lossK = (GATE / base["full"] - 1) * 100
    print(f"{name}: dev {dv:.4f}; порог отношения {rstar:.3f}; full (все) {dv*RLO:.4f}…{dv*RHI:.4f}, S {s(dv*RHI):.1f}…{s(dv*RLO):.1f} %; "
          f"full (KL0) {dv*K0LO:.4f}…{dv*K0HI:.4f}, S {s(dv*K0HI):.1f}…{s(dv*K0LO):.1f} %; {'внутри диапазона' if RLO <= rstar <= RHI else ('диапазон ниже порога' if rstar > RHI else 'диапазон выше порога')}")
    want(f"{name} оценка", ru(rstar, 3), ru(dv * RLO, 4), ru(dv * RHI, 4), ru(dv * K0HI, 4), ru(s(dv * RHI), 1), ru(s(dv * RLO), 1))
lossK = (GATE / base["full"] - 1) * 100
print(f"потеря на full против K1E1, при которой ступень впервые не пройдёт ворота: {lossK:.1f} % (K1E1 full {base['full']:.4f})")
want("порог потери против K1E1", ru(lossK, 1))

# --- реестр и N -------------------------------------------------------------------------------------------------
rows = list(csv.DictReader(open(G / "REESTR.csv")))
pairs = {(r["id"], r["h"]) for r in rows if r["kind"] == "reg" and r["scope"] in ("dev", "full")}
prior = sum(int(r["n"]) for r in csv.DictReader(open(G / "L0/N_PRIOR.csv")) if r["in_n"] == "yes")
N = len(pairs) + prior
print(f"N: пар (id,h) {len(pairs)} + прежние {prior} = {N}")
want("N", f"{N:,}".replace(",", " "), f"{N+12:,}".replace(",", " "), f"{N+9:,}".replace(",", " "))

# --- вторая фаза: числа вычислены — они обязаны стоять в тексте карточки -----------------------------------
text = DOC.read_text(encoding="utf-8")
miss = [(a, b) for a, b in need if b not in text]
print(f"-- сверка с текстом карточки: проверено {len(need)} строк-чисел, не найдено в тексте: {len(miss)}")
for a, b in miss:
    print(f"   НЕТ в тексте: {a}: «{b}»")
sys.exit(1 if miss else 0)
