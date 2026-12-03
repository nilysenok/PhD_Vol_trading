"""Проверка карточки HJ5 (второй круг, 03.12): читает исходный текст спецификаций (ast, без импорта и без запуска кода проекта),
отчётные таблицы docs/otchety/gl3v и сам документ LESTNICA.md. Расчётов по данным и записи нет; каталог данных, выборка 2026 и закрытые каталоги не открываются.
Запуск из корня копии:  python3 -I docs/plany/lestnicy/HJ5/scripts/check_hj5.py [gate|stab|est|ladder|order|doc|all]
Состав ступени (члены модели, наклоны, параметры, окно, переоценки) выводится из кода спецификации (upr8/spec.py, upr11/spec.py, upr11/harj.py),
числа М17 — из decisions_HJ5.json, FIX_h5.json, S1_FULL.md; у новых ступеней L0a…L3 (в коде их нет) — из столбцов таблицы §2.3 документа.
Код возврата 1, если хотя бы одна сверка не прошла (строки «ОШИБКА»)."""
import ast
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = HERE.parent / "LESTNICA.md"
ROOT = HERE.parents[4]
O = ROOT / "docs/otchety/gl3v"
FAILS = []


def fail(msg):
    FAILS.append(msg)
    print("ОШИБКА:", msg)


def text(p, base=ROOT):
    return (base / p).read_text(encoding="utf-8")


def jload(p):
    return json.loads((O / p).read_text(encoding="utf-8"))


# ---- чтение исходного текста спецификаций (ast) ----
def _tree(path):
    return ast.parse(text(path))


def const(path, name):
    """Значение константы уровня модуля; поддержан вид `A, B = 14, 4`."""
    for n in _tree(path).body:
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    return ast.literal_eval(n.value)
                if isinstance(t, ast.Tuple) and name in [e.id for e in t.elts]:
                    return dict(zip([e.id for e in t.elts], ast.literal_eval(n.value)))[name]
    raise KeyError(f"{path}: нет {name}")


def node_of(path, name):
    for n in _tree(path).body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            return n.value
    raise KeyError(f"{path}: нет {name}")


def sub(node, key):
    for k, v in zip(node.keys, node.values):
        if isinstance(k, ast.Constant) and k.value == key:
            return v
    raise KeyError(key)


H11, S11, S8, H8 = ("models_v2/gl3v/upr11/harj.py", "models_v2/gl3v/upr11/spec.py", "models_v2/gl3v/upr8/spec.py", "models_v2/gl3v/upr8/harj.py")
NAMES, SLOPES, WINDOW = (const(H11, n) for n in ("NAMES", "SLOPES", "WINDOW"))
CAND11 = ast.literal_eval(sub(node_of(S11, "CAND"), "HJ5"))
CAND8 = ast.literal_eval(sub(node_of(S8, "CAND"), "HJ5"))
LIM_PCT, MIN_T, MIN_Y, GATE_WIN = (const(S8, n) for n in ("LIM_PCT", "MIN_TICKERS", "MIN_YEARS", "GATE_WINDOW"))
ANCH0 = 2017
assert "ANCHOR0 + k * ((min(y, S.LAST_ANCHOR) - S.ANCHOR0) // k)" in text("models_v2/gl3v/t1s5/calc.py")  # правило якорей, как в коде
DEV_YEARS, FULL_YEARS = range(2017, 2022), range(2017, 2026)


def anchors(k, years):
    return len({y if y < ANCH0 else ANCH0 + k * ((min(y, 2025) - ANCH0) // k) for y in years})


def _hspec_fields():
    f = {}
    for n in _tree(H8).body:
        if isinstance(n, ast.ClassDef) and n.name == "HSpec":
            for b in n.body:
                if isinstance(b, ast.AnnAssign):
                    f[b.target.id] = ast.literal_eval(b.value) if b.value is not None else None
    return f


def base_cfg():
    call = sub(node_of(S8, "BASE"), "HJ5")
    cfg = _hspec_fields()
    for name, a in zip(list(cfg), call.args):
        cfg[name] = ast.literal_eval(a)
    cfg.update({k.arg: ast.literal_eval(k.value) for k in call.keywords})
    return cfg


BASE = base_cfg()
U11, U8 = jload("UPR11/decisions_HJ5.json"), jload("UPR8/decisions_HJ5.json")
TARGET = U11["target"]
THR = 0.97 * TARGET
FIXV = {v.get("series_id"): v for v in jload("FIX/FIX_h5.json")["versions"] if v.get("series_id")}
S1F = text("docs/otchety/gl3v/UPR11/S1_FULL.md")


def s1full_row(label):
    for ln in S1F.splitlines():
        if ln.startswith("|") and label in ln.split("|")[1]:
            return [c.strip() for c in ln.strip().strip("|").split("|")]
    raise KeyError(label)


E1_ROW = s1full_row("T1c10.E1")  # ряд | dev | full | 2022-2025 | кризис | параметры / ... | переоценка | КЛ
E1_DEV, E1_FULL = float(E1_ROW[1]), FIXV["T1c10.E1"]["numbers"]["m17_full"]
S1_FULL = FIXV["UPR11.HJ5.S1"]["numbers"]["m17_full"]
BASE_DEV, BASE_FULL = U11["base"]["m17"]["dev"], U11["base"]["m17"]["full"]
C1_FULL = U11["choice"]["tried"][0]["m17_full"]
STEPS = {s["id"].split(".")[-1]: s for s in U11["steps"]}
STEPS.update({s["id"].split(".")[-1]: s for s in U8["steps"]})
CONTROL = ("C1", "R9")


# ---- состав ступени из кода ----
def members(cfg):
    m = set("".join(NAMES[cfg["rv"]]).replace("+", "")) & set("dwm")
    return [x for x in "dwm" if x in m] + (["J"] if cfg["jump"] else [])


def intercepts(cfg):
    return {"pool": 1, "fe": 17, "grp": cfg["ng"]}[cfg["het"]]  # как upr11/spec.py:n_intercepts (17 бумаг)


def derive(cfg, kl):
    slopes = SLOPES[cfg["rv"]] + int(cfg["jump"])
    params = slopes + intercepts(cfg) + int(cfg["sig"]) + (0 if kl == "KL0" else 1)
    re_dev, re_full = anchors(cfg["k"], DEV_YEARS), anchors(cfg["k"], FULL_YEARS)
    return {"cfg": cfg, "kl": kl, "mem": members(cfg), "slopes": slopes, "params": params, "re_dev": re_dev, "re_full": re_full,
            "est": params * re_dev, "win": WINDOW[cfg["rv"]], "k": cfg["k"]}


def recorded():
    """Ступени, записанные в коде и таблицах: ключ -> (derive, М17 dev, М17 full | None)."""
    R = {}
    for key, s in STEPS.items():
        if key in CAND11 or key in CAND8:
            cfg = dict(BASE)
            cfg.update((CAND11.get(key) or CAND8[key])[2])
        elif key == "C1":  # сочетание R9 + P1 (UPR11.md §1; COMBO в upr11/spec.py)
            cfg = dict(BASE)
            cfg.update(CAND11["R9"][2])
            cfg.update(CAND11["P1"][2])
        else:
            continue
        if cfg != s["cfg"]:
            fail(f"{key}: конфигурация по коду {cfg} ≠ decisions {s['cfg']}")
        d = derive(s["cfg"], s["kl"])
        if "cx" in s and "params" in s["cx"] and s["cx"]["params"] != d["params"]:
            fail(f"{key}: параметры по коду {d['params']} ≠ decisions {s['cx']['params']}")
        if "cx" in s and "estimates" in s["cx"] and s["cx"]["estimates"] != d["est"]:
            fail(f"{key}: оценки по коду {d['est']} ≠ decisions {s['cx']['estimates']}")
        R[key] = (d, s["m17_dev"], C1_FULL if key == "C1" else None)
    R["E2P6"] = (derive(BASE, U11["base"]["kl"]), BASE_DEV, BASE_FULL)
    if U11["base"]["cx"]["params"] != R["E2P6"][0]["params"] or U11["base"]["cx"]["estimates"] != R["E2P6"][0]["est"]:
        fail("E2P6: параметры/оценки по коду ≠ decisions base.cx")
    # E1 (T1c10.E1) в CAND нет: состав — по T1/C10/CARD.md §7 («один коэффициент у ln RV_w + ln RV_m; 3 наклона»), свободные члены по бумагам, КЛ1
    card = text("docs/otchety/gl3v/T1/C10/CARD.md")
    if "**E1** — один коэффициент у ln RV_w + ln RV_m" not in card or "3 наклона" not in card:
        fail("E1: CARD.md не подтверждает «w + m общий коэффициент, 3 наклона»")
    cfg = dict(BASE, rv="d_wm", het="fe", ng=0, k=1, sig=False)
    d = derive(cfg, "KL1")
    if not E1_ROW[5].startswith(f"{d['params']} /"):
        fail(f"E1: параметры по составу {d['params']} ≠ S1_FULL.md «{E1_ROW[5]}»")
    R["E1"] = (d, E1_DEV, E1_FULL)
    R["S1"] = (R["S1"][0], R["S1"][1], S1_FULL)
    # D4: варианты без калибровки (`.0`) записанных ступеней с КЛ ≠ КЛ0. М17 dev — `cal_rows[0].M17_KL0` из decisions (сырой ряд), у E2P6 и E1 — dev/full
    # сырого ряда из FIX_h5.json (m17_dev_raw, m17_full_raw). Состав — тот же cfg, параметры без параметра калибровки (derive(..., "KL0")).
    fixid = {"E2P6": "T1S7.h5.Z.E2P6", "E1": "T1c10.E1"}
    for key in [k for k, v in R.items() if v[0]["kl"] != "KL0" and k not in CONTROL]:
        d0 = derive(R[key][0]["cfg"], "KL0")
        if key in fixid:
            nn = FIXV[fixid[key]]["numbers"]
            dev0, full0 = nn["m17_dev_raw"], nn["m17_full_raw"]
        else:
            dev0, full0 = STEPS[key]["cal_rows"][0]["M17_KL0"], None
        R[key + "k0"] = (d0, dev0, full0)
    return R


REC = recorded()


# ---- таблица §2.3 документа ----
def doc_rows():
    sec = text(DOC.name, DOC.parent).split("### 2.3.")[1].split("**Контроль")[0]
    rows = []
    for ln in sec.splitlines():
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) >= 15 and c[0].isdigit():
            rows.append({"n": int(c[0]), "ns": int(c[1]), "id": c[2].split("`")[1], "spec": c[3], "rv": c[4].strip("`"), "mem": c[5], "slopes": int(c[6]), "params": int(c[7]),
                         "k": int(c[8]), "re": c[9], "est": int(c[10].split()[0]), "win": int(c[11]), "kl": c[12], "dev": c[13], "full": c[14]})
    return rows


def fmt(x):
    return f"{x:.4f}".replace(".", ",")


def full_ladder():
    """Ступени лестницы: код/таблицы для записанных, столбцы документа для новых L*. Возвращает {ключ: derive + dev/full}."""
    L = {}
    for r in doc_rows():
        key = r["id"].split(".")[-1]
        if key in REC:
            d, dev, full = REC[key]
        else:
            cfg = dict(BASE, rv=r["rv"], het="pool", ng=0, sig="σ̂²" in r["spec"], k=r["k"])
            d, dev, full = derive(cfg, "KL0"), None, None
        L[key] = dict(d, dev=dev, full=full, row=r)
    return L


def main_key(d, key):
    return (len(d["mem"]), d["params"], d["est"], -d["k"], d["slopes"], d["win"], key)


def slope_key(d, key):
    return (d["slopes"], d["params"], d["est"], -d["k"], d["win"], key)


def orders(L):
    main = sorted(L, key=lambda k: main_key(L[k], k))
    slo = sorted(L, key=lambda k: slope_key(L[k], k))
    return main, slo


def ladder():
    L = full_ladder()
    main, slo = orders(L)
    for pos, key in enumerate(main, 1):
        r, d = L[key]["row"], L[key]
        exp = {"mem": ", ".join(d["mem"]), "slopes": d["slopes"], "params": d["params"], "est": d["est"], "win": d["win"], "k": d["k"], "rv": d["cfg"]["rv"], "re": f"{d['re_dev']} / {d['re_full']}", "kl": d["kl"], "n": pos, "ns": slo.index(key) + 1}
        for f, v in exp.items():
            got = r[f]
            if f == "kl":
                got = got.replace("КЛ0", "KL0").replace("КЛ1", "KL1").replace("КЛ2", "KL2")
            if str(got) != str(v):
                fail(f"{key}: столбец «{f}» документа {got!r} ≠ по коду {v!r}")
        if d["dev"] is not None and r["dev"] != fmt(d["dev"]):
            fail(f"{key}: М17 dev документа {r['dev']} ≠ {fmt(d['dev'])}")
        if d["full"] is not None and r["full"] != fmt(d["full"]):
            fail(f"{key}: М17 full документа {r['full']} ≠ {fmt(d['full'])}")
        if d["dev"] is None and not r["dev"].startswith("не считал"):
            fail(f"{key}: у новой ступени dev должен быть «не считалась»")
        if d["full"] is None and key not in CONTROL and not r["full"].startswith("не считал"):
            fail(f"{key}: full записан в документе, а в файлах нет")
    ties = lambda od, kf: [(a, b) for a, b in zip(od, od[1:]) if kf(L[a], a)[:-1] == kf(L[b], b)[:-1]]
    ties_main, ties_slo = ties(main, main_key), ties(slo, slope_key)
    print(f"ступеней: {len(L)}; контроль (вне лестницы, k > 2): {[(c, REC[c][0]['k']) for c in CONTROL if c in REC]}")
    print("порядок, основное прочтение (члены d, w, m, J → параметры → оценки → −k → наклоны → окно):", " → ".join(main))
    print("порядок, по наклонам (справочно; наклоны → параметры → оценки → −k → окно):", " → ".join(slo))
    print("ничьи по всем мерам: основной", ties_main, "| по наклонам", ties_slo, "(разрыв по алфавиту id, на выбор ступени не влияет)")
    nk = [k for k in L if L[k]["k"] > 2 or not L[k]["cfg"]["jump"]]
    print(f"k ≤ 2 и ln J на каждой ступени лестницы: {not nk}; нарушают: {nk}; контроль: " + ", ".join(f"{c}: k={REC[c][0]['k']}, jump={REC[c][0]['cfg']['jump']}" for c in CONTROL))
    if nk:
        fail(f"ступени с k > 2 или без скачков: {nk}")
    for c in CONTROL:
        if REC[c][0]["k"] <= 2:
            fail(f"контроль {c} должен нарушать k ≤ 2")
    print("новых ступеней (UPR12):", sum(L[k]["row"]["id"].startswith("UPR12.HJ5.L") for k in L), "| число строк таблицы:", len(doc_rows()))
    k0 = [k for k in L if k.endswith("k0")]
    print(f"вариантов без калибровки (`k0`, D4): {len(k0)}: {', '.join(k0)}; различных моделей (обучений сверх ступени `.K` нет): {len(L) - len(k0)}")
    if len(k0) != len([k for k in REC if k.endswith('k0')]):
        fail("варианты `.0` в документе не равны записанным ступеням с КЛ ≠ КЛ0")
    sl = {k: (SLOPES[L[k]['cfg']['rv']] + 1) for k in L}
    print("число наклонов (справочно):", sl)


def order():
    L = full_ladder()
    main, slo = orders(L)
    print("членов модели:", {k: len(L[k]["mem"]) for k in main})
    for name, od in (("основное", main), ("по наклонам", slo)):
        print(f"-- {name}")
        for pos, k in enumerate(od, 1):
            d = L[k]
            print(f"{pos:2d} {k:5s} члены {','.join(d['mem']):8s} накл {d['slopes']} парам {d['params']:2d} оц {d['est']:3d} k {d['k']} окно {d['win']:2d} dev {d['dev'] if d['dev'] is None else round(d['dev'], 4)}")


# ---- ворота, устойчивость, оценки ----
def gate():
    print("порог 0,97 x цель:", round(THR, 4), "(цель из decisions_HJ5.json:", TARGET, ")")
    for n, v in (("C1 (k=9)", C1_FULL), ("S1", S1_FULL), ("E1", E1_FULL), ("E2P6 (база)", BASE_FULL)):
        print(f"S {n}: {(TARGET - v) / TARGET * 100:.2f} %  проходит={v <= THR}")


def stab_row(s):
    v = s["vs_base"]
    st = v["stab"]
    y, t = st["years"], st["tickers"]
    cr = (v.get("crisis") or {}).get(GATE_WIN)
    return {"loss": v["loss_pct"], "dev": s.get("m17_dev"),
            "v2": (sum(x <= LIM_PCT for x in t.values()), sum(x <= LIM_PCT for x in y.values()), cr),
            "v3": (sum(x <= 3.0 for x in t.values()), sum(x <= 3.0 for x in y.values()), max(y.values()))}


def verdicts():
    out = {}
    for k, s in STEPS.items():
        r = stab_row(s)
        t1, y1, cr = r["v2"]
        t3, y3, ymax = r["v3"]
        out[k] = (r, t1 >= MIN_T and y1 >= MIN_Y and cr is not None and cr <= LIM_PCT, t3 >= MIN_T and y3 == 5, t3 >= MIN_T and y3 >= 4)
    return out


def stab():
    print(f"пороги В2 из upr8/spec.py: потеря ≤ {LIM_PCT} %, бумаг ≥ {MIN_T}, лет ≥ {MIN_Y}, окно {GATE_WIN}; В3 (автора): ≤ 3,0 %, бумаг ≥ {MIN_T}, лет 5 из 5 / 4 из 5")
    print("шаг | dev | потеря% | В2: бумаг<=1,0 / лет<=1,0 / кризис2020 -> проходит | В3: бумаг<=3,0 / лет<=3,0 / худший год -> проходит(5/5) (4/5)")
    V = verdicts()
    for k, (r, p2, p3, p3b) in V.items():
        t1, y1, cr = r["v2"]
        t3, y3, ymax = r["v3"]
        print(f"{k:5s} | {r['dev']:.4f} | {r['loss']:+.2f} | {t1}/17 {y1}/5 {cr:+.2f} -> {p2} | {t3}/17 {y3}/5 {ymax:+.2f} -> {p3} ({p3b})")
    L = full_ladder()
    main, slo = orders(L)
    for name, od in (("основное прочтение", main), ("по наклонам (справочно)", slo)):
        for lab, idx in (("В2", 1), ("В3, 5 из 5", 2), ("В3, 4 из 5", 3)):
            first, below_rec, below_unk = None, [], []
            for pos, k in enumerate(od, 1):
                if k in V and k not in CONTROL:
                    if V[k][idx]:
                        first = (pos, k)
                        break
                    below_rec.append(k)
                elif k not in V:
                    below_unk.append(k)
            print(f"{name}; {lab}: первая проходящая по записанному — № {first[0]} {first[1]}; ниже записанные, не прошедшие: {below_rec}; ниже без чисел: {below_unk}")


SEVEN = ("P1", "P3", "P4", "R2", "P5", "N2", "DW")


def est_numbers():
    ratios = {"E2P6": BASE_FULL / BASE_DEV, "C1": C1_FULL / STEPS["C1"]["m17_dev"], "S1": S1_FULL / STEPS["S1"]["m17_dev"], "E1": E1_FULL / E1_DEV}
    lo, hi = min(ratios.values()), max(ratios.values())
    return ratios, lo, hi


def est():
    ratios, lo, hi = est_numbers()
    print("отношение full/dev (записанные числа):", {k: round(v, 3) for k, v in ratios.items()}, f"диапазон {lo:.3f}…{hi:.3f}")
    print(f"порог: М17 full ≤ {THR:.4f}, т. е. отношение ≤ {THR:.4f}/dev. Оценка full = dev x диапазон — оценка по отношению, не счёт; другая спецификация ≠ воспроизведение")
    allv = {}
    for k in SEVEN + ("DJ",):
        d = STEPS[k]["m17_dev"]
        a, b = d * lo, d * hi
        allv[k] = (a, b)
        print(f"{k:5s} dev {d:.4f} -> оценка full {a:.4f}…{b:.4f}; S {(TARGET - b) / TARGET * 100:.1f}…{(TARGET - a) / TARGET * 100:.1f} %; предельное отношение {THR / d:.3f}; "
              f"{'проходит при любом из четырёх отношений' if b <= THR else ('может не пройти' if a <= THR else 'не проходит')}")
    a7, b7 = min(allv[k][0] for k in SEVEN), max(allv[k][1] for k in SEVEN)
    print(f"семь ступеней {', '.join(SEVEN)}: оценка full {a7:.4f}…{b7:.4f}; S {(TARGET - b7) / TARGET * 100:.1f}…{(TARGET - a7) / TARGET * 100:.1f} %")


def doc():
    """Сверка текста документа с вычисленным: диапазоны, порядок, первые проходящие."""
    t = DOC.read_text(encoding="utf-8")
    ratios, lo, hi = est_numbers()
    c = lambda x: f"{x:.4f}".replace(".", ",")
    c1 = lambda x: f"{x:.1f}".replace(".", ",")
    a7 = min(STEPS[k]["m17_dev"] * lo for k in SEVEN)
    b7 = max(STEPS[k]["m17_dev"] * hi for k in SEVEN)
    need = [f"{c(a7)}…{c(b7)}", f"S {c1((TARGET - b7) / TARGET * 100)}…{c1((TARGET - a7) / TARGET * 100)} %",
            f"{lo:.3f}…{hi:.3f}".replace(".", ",")]
    L = full_ladder()
    main, slo = orders(L)
    need += ["**Порядок, основное прочтение:** " + " → ".join(main), "**Порядок по наклонам (справочно):** " + " → ".join(slo)]
    V = verdicts()
    for lab, idx in (("В2", 1), ("В3, 5 из 5", 2), ("В3, 4 из 5", 3)):
        cells = []
        for od in (main, slo):
            for pos, k in enumerate(od, 1):
                if k in V and k not in CONTROL and V[k][idx]:
                    cells.append(f"№ {pos} ({k})")
                    break
        need.append(f"| {lab} | {cells[0]} | {cells[1]} |")
    for s in need:
        ok = s in t
        print(("есть  " if ok else "НЕТ   "), s)
        if not ok:
            fail(f"в документе нет: {s}")


if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, f in (("gate", gate), ("stab", stab), ("est", est), ("ladder", ladder), ("order", order), ("doc", doc)):
        if w in (name, "all") and not (name == "order" and w == "all"):
            print(f"== {name}")
            f()
    print(f"ошибок: {len(FAILS)}")
    sys.exit(1 if FAILS else 0)
