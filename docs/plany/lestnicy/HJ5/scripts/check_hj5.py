"""Проверка чисел карточки HJ5: читает только отчётные таблицы (docs/otchety/gl3v), ничего не считает по данным и не пишет.
Запуск из корня копии:  python3 -I docs/plany/lestnicy/HJ5/scripts/check_hj5.py [gate|stab|est|all]
Арифметика — над уже записанными числами (М17 dev/full, потери против базы E2P6 из decisions_HJ5.json); оценки помечены словом «оценка».
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
O = ROOT / "docs/otchety/gl3v"
TARGET = 0.740


def load(p):
    return json.loads((O / p).read_text(encoding="utf-8"))


def has(p, s):
    return s in (O / p).read_text(encoding="utf-8")


U11 = load("UPR11/decisions_HJ5.json")
U8 = load("UPR8/decisions_HJ5.json")
BASE_DEV, BASE_FULL = U11["base"]["m17"]["dev"], U11["base"]["m17"]["full"]
C1_FULL = U11["choice"]["tried"][0]["m17_full"]
S1_FULL, E1_FULL, E1_DEV = 0.6323739, 0.6334, 0.3739  # S1: FIX/FIX_h5.json m17_full_raw; E1: COVERAGE/TSELI_12.csv, UPR11/S1_FULL.md
assert has("FIX/FIX_h5.json", "0.6323739") and has("COVERAGE/TSELI_12.csv", "0,6334") and has("UPR11/S1_FULL.md", "0.3739")
STEPS = {s["id"].split(".")[-1]: s for s in U11["steps"]}
STEPS.update({"U8." + s["id"].split(".")[-1]: s for s in U8["steps"]})


def gate():
    thr = 0.97 * TARGET
    print("порог 0,97 x цель:", round(thr, 4))
    for n, v in (("C1 (k=9)", C1_FULL), ("S1", S1_FULL), ("E1", E1_FULL), ("E2P6 (база)", BASE_FULL)):
        print(f"S {n}: {(TARGET - v) / TARGET * 100:.2f} %  проходит={v <= thr}")


def stab_row(k, s):
    v = s["vs_base"]
    st = v["stab"]
    y, t = st["years"], st["tickers"]
    cr = (v.get("crisis") or {}).get("2020-02…04")
    return {"loss": v["loss_pct"], "dev": s.get("m17_dev"),
            "v2": (sum(x <= 1.0 for x in t.values()), sum(x <= 1.0 for x in y.values()), cr),
            "v3": (sum(x <= 3.0 for x in t.values()), sum(x <= 3.0 for x in y.values()), max(y.values()), max(t.values()))}


def stab():
    print("шаг | dev | потеря% | В2: бумаг<=1,0 / лет<=1,0 / кризис2020 -> проходит | В3: бумаг<=3,0 / лет<=3,0 / худший год -> проходит(5/5) (4/5)")
    for k, s in STEPS.items():
        r = stab_row(k, s)
        t1, y1, cr = r["v2"]
        t3, y3, ymax, _ = r["v3"]
        p2 = t1 >= 14 and y1 >= 4 and cr is not None and cr <= 1.0
        p3, p3b = t3 >= 14 and y3 == 5, t3 >= 14 and y3 >= 4
        print(f"{k:8s} | {r['dev']:.4f} | {r['loss']:+.2f} | {t1}/17 {y1}/5 {cr:+.2f} -> {p2} | {t3}/17 {y3}/5 {ymax:+.2f} -> {p3} ({p3b})")


def est():
    ratios = {"E2P6": BASE_FULL / BASE_DEV, "C1": C1_FULL / STEPS["C1"]["m17_dev"], "S1": S1_FULL / STEPS["S1"]["m17_dev"], "E1": E1_FULL / E1_DEV}
    lo, hi = min(ratios.values()), max(ratios.values())
    print("отношение full/dev (записанные числа):", {k: round(v, 3) for k, v in ratios.items()}, f"диапазон {lo:.3f}…{hi:.3f}")
    thr = 0.97 * TARGET
    print(f"порог отношения full/dev при dev=x: {thr:.4f}/x. Оценка full = dev x диапазон (оценка, не счёт; другая спецификация ≠ точное воспроизведение)")
    for k in ("P1", "P3", "P4", "R2", "DW", "DJ", "U8.P5", "U8.N2"):
        d = STEPS[k]["m17_dev"]
        a, b = d * lo, d * hi
        print(f"{k:6s} dev {d:.4f} -> оценка full {a:.4f}…{b:.4f}; S {(TARGET - b) / TARGET * 100:.1f}…{(TARGET - a) / TARGET * 100:.1f} %; порог 0,7178 {'проходит' if b <= thr else ('может не пройти' if a <= thr else 'не проходит')}")


def ladder():
    """Разбирает таблицу §2.3 карточки: порядок строк = ключ (компоненты, параметры, оценки, -k, окно); оценки = параметры × переоцнки dev; k ≤ 2; ln J в спецификации."""
    doc = (Path(__file__).resolve().parents[1] / "LESTNICA.md").read_text(encoding="utf-8")
    sec = doc.split("### 2.3.")[1].split("**Контроль")[0]
    rows = []
    for ln in sec.splitlines():
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) >= 12 and c[0].isdigit():
            est_txt = c[7].split()[0]
            rows.append({"n": int(c[0]), "id": c[1].strip("`"), "spec": c[2], "comp": int(c[3]), "par": int(c[4]), "k": int(c[5]), "re_dev": int(c[6].split("/")[0]), "est": int(est_txt), "win": int(c[8])})
    keys = [(r["comp"], r["par"], r["est"], -r["k"], r["win"]) for r in rows]
    ok_order = keys == sorted(keys) and [r["n"] for r in rows] == list(range(1, len(rows) + 1))
    ok_est = all(r["est"] == r["par"] * r["re_dev"] for r in rows)
    ok_k = all(r["k"] <= 2 for r in rows)
    jump_json = all(st["cfg"]["jump"] for st in U11["steps"]) and U11["base"]["cfg"]["jump"]
    derived = ("E2P6", "L1", "L3")  # спецификация задана ссылкой на ступень, где ln J есть
    no_j = [r["id"] for r in rows if "J" not in r["spec"] and not any(d in r["spec"] for d in derived)]
    print(f"ступеней: {len(rows)}; порядок по ключу: {ok_order}; оценки = парам × переоц.: {ok_est}; k ≤ 2: {ok_k}; без ln J в тексте и без ссылки на ступень с ln J: {no_j}; jump=True у всех шагов и базы UPR11 (decisions_HJ5.json): {jump_json}")
    print("новых ступеней (UPR12):", sum(r["id"].startswith("UPR12") for r in rows))


if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, f in (("gate", gate), ("stab", stab), ("est", est), ("ladder", ladder)):
        if w in (name, "all"):
            print(f"== {name}")
            f()
