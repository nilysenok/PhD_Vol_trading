"""Сверка DIV_VARIANTY.md с первичными таблицами. Только чтение (csv, json, md в docs/); stdlib; расчётов нет.
Запуск (из любой папки): python3 -I docs/plany/div/scripts/chk.py <paths|nine|numbers|inputs|registered|all>
Код возврата 1, если любая проверка не прошла."""
import csv, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
G = ROOT / "docs/otchety/gl3v"
K1 = G / "T4/K1"
DOC = (ROOT / "docs/plany/div/DIV_VARIANTY.md").read_text()
fails = []


def fail(msg):
    fails.append(msg)
    print("FAIL:", msg)


def ru(v, nd):
    return f"{v:.{nd}f}".replace(".", ",")


def rp(p):  # p-значение, как в документе: < 0,01 — научная запись с 2 знаками, иначе 3 значащие цифры
    return (f"{p:.2e}" if p < 0.01 else f"{p:.3g}").replace(".", ",")


def has(label, text):
    if text in DOC:
        return 1
    fail(f"{label}: в документе нет «{text}»")
    return 0


def paths():
    found = {m for m in re.findall(r"`(docs/[^`\s]+)`", DOC)}
    found = {p.rstrip(".,;") for p in found if "*" not in p and "{" not in p}
    missing = sorted(p for p in found if not (ROOT / p).exists())
    print(f"paths: found {len(found)} missing {len(missing)} {missing}")
    if missing or len(found) < 12:
        fail("paths")


def nine():
    sec = DOC.split("## 3.")[1].split("## 4.")[0]
    rows = [l for l in sec.splitlines() if re.match(r"\| (HAR-J|XGBoost|LightGBM) h(1|5|22) \|", l)]
    print(f"nine: {len(rows)} of 9")
    if len(rows) != 9:
        fail("nine")


def numbers():
    vkl = list(csv.DictReader(open(K1 / "K1S_VKL_H1.csv", newline="")))
    pot = list(csv.DictReader(open(K1 / "K1_POTOLOK.csv", newline="")))
    n = 0
    eff = {r["model"]: r for r in vkl if r["variant"] == "эффект сигнала" and r["window"] == "full"}
    for m, r in eff.items():
        if m != "гибрид":
            n += has(f"эффект {m}", ru(float(r["delta_pct"]), 2))
            n += has(f"{m} с сигналом full 4 зн.", ru(float(r["m17_hybrid"]), 4))
    for r in vkl:
        if r["h"] != "1" or r["variant"] not in ("с сигналом", "без сигнала"):
            continue
        n += has(f"Δ {r['window']} {r['model']} {r['variant']}", ru(float(r["delta_pct"]), 2))
        n += has(f"p Холма m=9 {r['window']} {r['model']} {r['variant']}", rp(float(r["p_holm_m9"])))
    for r in pot:
        if r["table"] == "potolok" and r["variant"] == "K1s" and r["h"] == "5" and r["window"] in ("full", "2022-2025") and r["base"] in ("HAR-J", "XGBoost", "LightGBM"):
            n += has(f"К1s h5 {r['base']} {r['window']}", ru(float(r["m17_var"]), 4))
            if r["window"] == "full":
                n += has("163 строки", "163")
                n += has(f"Δ h5 full {r['base']}", ru(float(r["delta_pct"]), 2))
    for r in pot:  # h22: слой пуст
        if r["table"] == "potolok" and r["variant"] == "K1s" and r["h"] == "22" and r["window"] == "full":
            if r["n_rows"] != "0" or float(r["m17_base"]) != float(r["m17_var"]):
                fail(f"h22 слой не пуст: {r['base']}")
            n += 1
    print(f"numbers: {n} ok, fail {len([f for f in fails if f != 'paths'])}")
    if n < 8:
        fail("numbers: меньше 8")


def inputs():
    tseli = {(r[0], r[1]): r for r in csv.reader(open(G / "COVERAGE/TSELI_12.csv", newline="")) if r and r[0] in ("HAR-J", "XGBoost", "LightGBM")}
    ok = 0
    for h in (1, 5, 22):
        fix = json.load(open(G / f"FIX/FIX_h{h}.json"))
        for v in fix["versions"]:
            if v["role"] == "exact" and v["model"] in ("HAR-J", "XGBoost", "LightGBM"):
                row = tseli[(v["model"], f"h={h}")]
                got = f"{v['m17_full_cal']:.4f}".replace(".", ",")
                if got != row[3]:
                    fail(f"{v['model']} h{h}: FIX {got} против TSELI {row[3]}")
                else:
                    ok += 1
    print(f"inputs: {ok} of 9 ok")
    if ok != 9:
        fail("inputs")


def registered():
    rows = [(n, r) for n, r in enumerate(csv.DictReader(open(G / "REESTR.csv", newline="")), start=2) if "K1S" in r["id"] or r["id"].startswith(("T4K1SH", "T4K1H", "T4K1U"))]
    fullreg = sorted({r["id"] for n, r in rows if r["kind"] == "reg" and r["scope"] == "full" and r["id"].startswith("T4K1SH")})
    xdev = sorted({(r["id"], r["h"]) for n, r in rows if r["kind"] == "reg" and r["scope"] == "dev" and ".X." in r["id"] and r["id"].startswith("T4K1SH")})
    print("full-регистрации T4K1SH:", fullreg)
    print("dev-регистрации «модель + K1s» (id, h):", len(xdev), xdev)
    if fullreg != ["T4K1SH1.K1.full", "T4K1SH1.X.LGBM.full"]:
        fail("registered: состав full-регистраций изменился")
    byh = {h: sum(1 for i, hh in xdev if hh == h) for h in ("1", "5", "22")}
    print("число dev-рядов по h:", byh)
    if byh != {"1": 3, "5": 4, "22": 3}:
        fail("registered: состав dev-рядов изменился")
    tot = {p: sum(1 for n, r in rows if r["kind"] == "reg" and r["id"].startswith(p)) for p in ("T4K1H", "T4K1SH", "T4K1U")}
    print("всего reg:", tot, sum(tot.values()))
    dev22 = [r for n, r in rows if r["kind"] == "res" and r["id"] == "T4K1SH22.X.HARJ"]
    print("T4K1SH22.X.HARJ dev h22 (res):", dev22[0]["qlike_dev"] if dev22 else None)


cmds = {"paths": paths, "nine": nine, "numbers": numbers, "inputs": inputs, "registered": registered}
arg = sys.argv[1] if len(sys.argv) > 1 else "all"
for c in (cmds if arg == "all" else [arg]):
    cmds[c]()
sys.exit(1 if fails else 0)
