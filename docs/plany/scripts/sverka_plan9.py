"""Сверка чисел плана по девяти конфигурациям с первичными отчётными таблицами. Только чтение; расчётов моделей нет.

Запуск (из корня копии):  python3 -I docs/plany/scripts/sverka_plan9.py [--self-test]
Читает только: docs/otchety/gl3v/{FIX/FIX_h{1,5,22}.json, FIX/arhiv/FIX_h{1,5,22}_9010324d.json, COVERAGE/TSELI_12.csv,
STAT/SLOZHNOST_V2.csv, UPR8/decisions_{XG1,XG5,XG22,LG5,HJ22}.json, UPR10/decisions_{LG1,LG22}.json,
UPR11/decisions_{HJ1,HJ5}.json, REESTR.csv, L0/N_PRIOR.csv}, карточки лестниц (строки с N) и сам план.
`data/`, выборка 2026, код проекта не открываются.

Все проверяемые числа берутся из файлов (констант с результатами нет). Для каждой из девяти строк итоговой таблицы плана
скрипт сам вычисляет: М17 full точной и простой (4 знака), цель (3 знака), запас S (1 знак), порог 0,97 × цель (4 знака),
КЛ, меры сложности; затем ищет каждое число в своей ячейке строки. Отдельно: роли R13/R14 (находка о R9/C1), частота
переоценки R9/C1/K1E1/S1, база N в карточках лестниц и арифметика таблицы объёма. Расхождение — код возврата 1.
--self-test: подменяет по одному числу в копии текста (в памяти) и требует, чтобы сверка упала на каждой подмене.
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "docs/otchety/gl3v"
PLAN = ROOT / "docs/plany/2026-12-03_plan_9_konfiguracij.md"
LAD = ROOT / "docs/plany/lestnicy"


def ru(x, nd):
    s = f"{abs(x):.{nd}f}"
    ip, _, fp = s.partition(".")
    if len(ip) > 4:  # 10 000 и больше — с пробелом
        ip = f"{int(ip):,}".replace(",", " ")
    s = ip + ("," + fp if fp else "")
    return ("−" if x < 0 and float(f"{abs(x):.{nd}f}") != 0 else "") + s


def num(txt):
    return float(str(txt).strip().strip('"').replace(",", ".").replace("−", "-"))


def jload(rel):
    return json.load(open(G / rel, encoding="utf-8"))


FIX = {h: jload(f"FIX/FIX_h{h}.json") for h in (1, 5, 22)}
R13 = {h: jload(f"FIX/arhiv/FIX_h{h}_9010324d.json") for h in (1, 5, 22)}


def ver(h, sid, kl=None, rel=FIX):
    hits = [v for v in rel[h]["versions"] if v["series_id"] == sid and (kl is None or v["kl"] == kl)]
    if not hits:
        raise SystemExit(f"нет версии {sid} h{h} в FIX")
    return hits[0]


def full(v):
    n = v.get("numbers") or {}
    return n.get("m17_full") if n.get("m17_full") is not None else v["m17_full_cal"]


TSELI = {}
for r in csv.DictReader(open(G / "COVERAGE/TSELI_12.csv", encoding="utf-8")):
    TSELI[(r["Модель"], r["h"])] = num(r["Цель"])
SLO = {(r["h"], r["version"]): r for r in csv.DictReader(open(G / "STAT/SLOZHNOST_V2.csv", encoding="utf-8"))}


def cx_step(rel, sid):
    d = jload(rel)
    for s in d.get("steps", []):
        if s.get("id") == sid:
            return s["cx"]
    raise SystemExit(f"нет шага {sid} в {rel}")


def base_cx(rel):
    d = jload(rel)
    return d.get("base_cx") or d["base"]["cx"]


# ---- ожидания по строкам итоговой таблицы: (строка, номер ячейки, текст, откуда) ------------------------------
def expectations():
    E = []  # (конфигурация, ячейка, строка, описание)

    def row(conf, model, h, exact, simple=None, simple_role="simple", ref=None):
        tgt = TSELI[(model, f"h={h}")]
        ve = ver(h, exact, rel=FIX)
        assert ve["role"] == "exact", (exact, ve["role"])
        qe = full(ve)
        E.append((conf, 1, exact, "id точной"))
        E.append((conf, 1, "КЛ" + ve["kl"][2:], f"КЛ точной ({ve['kl']})"))
        E.append((conf, 3, ru(qe, 4), f"М17 full точной {exact}"))
        E.append((conf, 4, ru(tgt, 3), "цель, TSELI_12"))
        E.append((conf, 5, ru((tgt - qe) / tgt * 100, 1), "S точной"))
        E.append((conf, 6, ru(0.97 * tgt, 4), "порог 0,97 × цель"))
        if simple:
            vs = ver(h, simple, rel=FIX)
            if simple_role:
                assert vs["role"] == simple_role, (simple, vs["role"])
            qs = full(vs)
            E.append((conf, 2, simple, "id простой"))
            E.append((conf, 2, "КЛ" + vs["kl"][2:], f"КЛ простой ({vs['kl']})"))
            E.append((conf, 3, ru(qs, 4), f"М17 full простой {simple}"))
            E.append((conf, 5, ru((tgt - qs) / tgt * 100, 1), "S простой"))
        if ref:  # справочная версия в ячейке простой (R14 «simple», но не простая по Ж-341)
            vr = ver(h, ref, rel=FIX)
            qr = full(vr)
            E.append((conf, 2, ref, "id справочной"))
            E.append((conf, 3, ru(qr, 4), f"М17 full справочной {ref}"))
            E.append((conf, 5, ru((tgt - qr) / tgt * 100, 1), "S справочной"))
        return tgt

    # HAR-J h1: точная FINAL; простая до счёта — K1E1 (роль extra в R14); R9 — справочно (simple в R14, исключена)
    row("HAR-J h1", "HAR-J", 1, "T1-FULL-FINAL", "T1S5.h1.Z.K1E1", simple_role=None, ref="UPR11.HJ1.R9")
    p = int(SLO[("1", "T1-FULL-FINAL")]["params"])
    E.append(("HAR-J h1", 7, f"{p} параметров", "SLOZHNOST: параметры FINAL"))
    E.append(("HAR-J h1", 7, f"{(p + 1) * 5} / {(p + 1) * 9}", "оценки FINAL dev/full = (параметры + КЛ1) × 5 / 9 якорей"))
    k = jload("UPR11/decisions_HJ1.json")["base"]["cx"]  # база UPR11 h1 = K1E1
    E.append(("HAR-J h1", 8, f"{k['params']} параметров", "UPR11 cx K1E1: параметры"))
    E.append(("HAR-J h1", 8, f"{k['estimates']} / {k['params'] * k['reest_full']}", "UPR11 cx K1E1: оценки dev/full"))

    # HAR-J h5: точная E1; простая до счёта — S1 (R14 simple)
    row("HAR-J h5", "HAR-J", 5, "T1c10.E1", "UPR11.HJ5.S1")
    p = int(SLO[("5", "T1c10.E1")]["params"])
    E.append(("HAR-J h5", 7, f"{p + 1} параметр", "SLOZHNOST: параметры E1 + КЛ1"))
    s1 = cx_step("UPR11/decisions_HJ5.json", "UPR11.HJ5.S1")
    E.append(("HAR-J h5", 8, f"{s1['params']} параметров", "UPR11 cx S1: параметры"))
    E.append(("HAR-J h5", 8, f"{s1['estimates']} оценок", "UPR11 cx S1: оценки dev"))

    # HAR-J h22: только точная
    row("HAR-J h22", "HAR-J", 22, "UPR8.HJ22.N1")
    n1 = cx_step("UPR8/decisions_HJ22.json", "UPR8.HJ22.N1")
    E.append(("HAR-J h22", 7, f"{n1['params']} параметров", "UPR8 cx N1"))

    # XGBoost
    row("XGBoost h1", "XGBoost", 1, "T2S5.S1", "UPR8.XG1.I120", ref="T2H.Kv")
    b = base_cx("UPR8/decisions_XG1.json")
    E.append(("XGBoost h1", 7, f"{int(b['features'])} вход", "UPR8 XG1 base_cx: входы"))
    E.append(("XGBoost h1", 7, ru(b["leaves"], 1), "UPR8 XG1 base_cx: листья"))
    c = cx_step("UPR8/decisions_XG1.json", "UPR8.XG1.I120")
    E.append(("XGBoost h1", 8, f"{int(c['features'])} вход", "I120 cx: входы"))
    E.append(("XGBoost h1", 8, f"{int(c['trees'])} деревьев", "I120 cx: деревья"))
    E.append(("XGBoost h1", 8, ru(c["leaves"], 1), "I120 cx: листья"))

    row("XGBoost h5", "XGBoost", 5, "T2S2.D1", "UPR8.XG5.I5")
    sd = SLO[("5", "T2S2.D1")]
    E.append(("XGBoost h5", 7, f"{sd['features']} вход", "SLOZHNOST D1: входы"))
    E.append(("XGBoost h5", 7, f"{sd['params']} лист", "SLOZHNOST D1: листья на модель"))
    c = cx_step("UPR8/decisions_XG5.json", "UPR8.XG5.I5")
    E.append(("XGBoost h5", 8, f"{int(c['features'])} вход", "I5 cx: входы"))
    E.append(("XGBoost h5", 8, ru(c["trees"], 1), "I5 cx: деревья"))
    E.append(("XGBoost h5", 8, ru(c["leaves"], 1), "I5 cx: листья"))

    row("XGBoost h22", "XGBoost", 22, "T2S4.Kc", "UPR8.XG22.L6")
    b = base_cx("UPR8/decisions_XG22.json")
    E.append(("XGBoost h22", 7, f"{int(b['trees'])} дерев", "UPR8 XG22 base_cx: деревья"))
    E.append(("XGBoost h22", 7, f"{int(b['leaves'])} лист", "UPR8 XG22 base_cx: листья"))
    c = cx_step("UPR8/decisions_XG22.json", "UPR8.XG22.L6")
    E.append(("XGBoost h22", 8, f"{int(c['trees'])} дерев", "L6 cx: деревья"))
    E.append(("XGBoost h22", 8, f"{int(c['leaves'])} лист", "L6 cx: листья"))

    # LightGBM
    row("LightGBM h1", "LightGBM", 1, "T3c5.F2f")
    b = base_cx("UPR10/decisions_LG1.json")
    E.append(("LightGBM h1", 7, f"{int(b['features'])} признак", "UPR10 LG1 base_cx: признаки"))
    E.append(("LightGBM h1", 7, ru(b["trees"], 1), "UPR10 LG1 base_cx: деревья"))
    E.append(("LightGBM h1", 7, ru(b["leaves"], 1), "UPR10 LG1 base_cx: листья"))

    row("LightGBM h5", "LightGBM", 5, "T3S2.R2", "UPR8.LG5.GF175")
    sr = SLO[("5", "T3S2.R2")]
    E.append(("LightGBM h5", 7, f"{sr['features']} признак", "SLOZHNOST R2: признаки"))
    E.append(("LightGBM h5", 7, f"{sr['params']} лист", "SLOZHNOST R2: листья шага 2021"))
    c = cx_step("UPR8/decisions_LG5.json", "UPR8.LG5.GF175")
    E.append(("LightGBM h5", 8, f"{int(c['features'])} признак", "GF175 cx: признаки"))
    E.append(("LightGBM h5", 8, f"{int(c['trees'])} деревьев", "GF175 cx: деревья"))
    E.append(("LightGBM h5", 8, f"{int(c['leaves'])}", "GF175 cx: листья"))

    row("LightGBM h22", "LightGBM", 22, "T3c3.F3", ref="UPR10.LG22.T400")
    b = base_cx("UPR10/decisions_LG22.json")
    E.append(("LightGBM h22", 7, ru(b["trees"], 1), "UPR10 LG22 base_cx: деревья"))
    E.append(("LightGBM h22", 7, ru(b["leaves"], 1), "UPR10 LG22 base_cx: листья"))
    c = cx_step("UPR10/decisions_LG22.json", "UPR10.LG22.T400")
    E.append(("LightGBM h22", 8, ru(c["trees"], 1), "T400 cx: деревья"))
    E.append(("LightGBM h22", 8, ru(c["leaves"], 1), "T400 cx: листья"))
    return E


CONFS = ["HAR-J h1", "HAR-J h5", "HAR-J h22", "XGBoost h1", "XGBoost h5", "XGBoost h22",
         "LightGBM h1", "LightGBM h5", "LightGBM h22"]


def section(text, head):
    m = re.search(r"^## " + re.escape(head) + r".*?$(.*?)(?=^## |\Z)", text, re.S | re.M)
    return m.group(1) if m else ""


def table_rows(sec):
    rows = {}
    for line in sec.splitlines():
        if line.startswith("| ") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells[0] in CONFS:
                rows[cells[0]] = cells
    return rows


def check(text, E, verbose=True):
    errs = []
    rows = table_rows(section(text, "10. Итоговая таблица"))
    if sorted(rows) != sorted(CONFS):
        errs.append(f"итоговая таблица: строки {sorted(rows)} ≠ девять конфигураций")
    for conf, i, s, what in E:
        cells = rows.get(conf)
        ok = cells is not None and len(cells) > i and s in cells[i]
        if verbose:
            print(("OK  " if ok else "ERR ") + f"{conf:13s} ячейка {i}: «{s}» — {what}")
        if not ok:
            errs.append(f"{conf}, ячейка {i}: нет «{s}» ({what})")

    # находка о R9 / C1: роли R13 и R14, частота переоценки, числа в разделе 2
    fnd = section(text, "2. Находка")
    facts = []
    r13_h5 = [v["series_id"] for v in R13[5]["versions"] if v["role"] == "simple" and v["model"] == "HAR-J"]
    r14_h5 = [v["series_id"] for v in FIX[5]["versions"] if v["role"] == "simple" and v["model"] == "HAR-J"]
    r14_h1 = [v["series_id"] for v in FIX[1]["versions"] if v["role"] == "simple" and v["model"] == "HAR-J"]
    r13_h1 = [v["series_id"] for v in R13[1]["versions"] if v["role"] == "simple" and v["model"] == "HAR-J"]
    facts += [(r13_h5[0], "простая HAR-J h5 в R13"), (r14_h5[0], "простая HAR-J h5 в R14"),
              (r14_h1[0], "простая HAR-J h1 в R14"), (r13_h1[0], "простая HAR-J h1 в R13")]
    facts += [(ru(full(ver(5, "UPR11.HJ5.C1")), 4), "М17 full C1"), (ru(full(ver(1, "UPR11.HJ1.R9")), 4), "М17 full R9")]
    r9 = cx_step("UPR11/decisions_HJ1.json", "UPR11.HJ1.R9")
    c1 = cx_step("UPR11/decisions_HJ5.json", "UPR11.HJ5.C1")
    s1 = cx_step("UPR11/decisions_HJ5.json", "UPR11.HJ5.S1")
    kb = jload("UPR11/decisions_HJ1.json")["base"]["cx"]
    facts += [(f"reest = {r9['reest']}", "R9: переоценок за dev"), (f"reest = {c1['reest']}", "C1: переоценок за dev"),
              (f"{s1['reest']} / {s1['reest_full']}", "S1: переоценок dev / full"),
              (f"{kb['reest']} / {kb['reest_full']}", "K1E1: переоценок dev / full")]
    for s, what in facts:
        ok = s in fnd
        if verbose:
            print(("OK  " if ok else "ERR ") + f"находка: «{s}» — {what}")
        if not ok:
            errs.append(f"раздел 2: нет «{s}» ({what})")

    # N: база в карточках лестниц = база плана; живой N — только печать (класс № 178: не сверять закрытое с живым)
    pairs = {(r["id"], r["h"]) for r in csv.DictReader(open(G / "REESTR.csv", encoding="utf-8"))
             if r["kind"] == "reg" and r["scope"] in ("dev", "full")}
    prior = sum(int(r["n"]) for r in csv.DictReader(open(G / "L0/N_PRIOR.csv", encoding="utf-8")) if r["in_n"] == "yes")
    n_live = len(pairs) + prior
    base = None
    for card in ("HJ1", "XG5", "LG5"):
        t = (LAD / card / "LESTNICA.md").read_text(encoding="utf-8")
        m = re.search(r"(\d\d \d\d\d)\s*\(?3 459 \+ 36 681|3 459 \+ 36 681 = \*?\*?(\d\d \d\d\d)", t)
        b = (m.group(1) or m.group(2)) if m else None
        if verbose:
            print(f"{'OK  ' if b else 'ERR '}база N в карточке {card}: {b}")
        if not b:
            errs.append(f"карточка {card}: база N не найдена")
        base = base or b
    vol = section(text, "6. Порядок и объём")
    if base and base not in vol:
        errs.append(f"раздел 6: нет базы N {base}")
    if verbose:
        print(f"INFO N живого реестра сейчас = {n_live} (пар {len(pairs)} + prior {prior}); не сверяется (№ 178)")
    if base and n_live < int(base.replace(" ", "")):
        errs.append(f"живой N {n_live} меньше базы {base}: реестр только дополняется — нарушение")
    # арифметика таблицы объёма: сумма новых пар = «Итого», база + сумма = итоговый N
    vr = {}
    for line in vol.splitlines():
        if line.startswith("| ") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            vr[cells[0]] = cells
    try:
        parts = [int(re.search(r"(\d+)", vr[k][1]).group(1)) for k in ("HJ1", "HJ5", "XG5", "LG5")]
        tot = int(re.search(r"(\d+)", vr["Итого"][1]).group(1))
        nb = int(base.replace(" ", ""))
        ok = sum(parts) == tot and ru(nb + tot, 0) in vr["Итого"][1]
        if verbose:
            print(("OK  " if ok else "ERR ") + f"объём: {parts} → сумма {sum(parts)}, итого {tot}, N {ru(nb + tot, 0)}")
        if not ok:
            errs.append("таблица объёма: сумма пар или итоговый N не сходится")
        boost = [int(re.search(r"(\d+)", vr[k][2]).group(1)) for k in ("XG5", "LG5")]
        extra = int(re.search(r"\+ ?(\d+)", vr["LG5"][2]).group(1))
        okb = f"≤ {sum(boost) + extra}" in vr["Итого"][2]
        if verbose:
            print(("OK  " if okb else "ERR ") + f"объём: обучения бустинга {boost} + {extra} = {sum(boost) + extra}")
        if not okb:
            errs.append("таблица объёма: сумма обучений бустинга не сходится")
    except (KeyError, AttributeError, TypeError) as e:
        errs.append(f"таблица объёма не разобрана: {e!r}")
    errs += d4_checks(text, verbose)
    return errs


def d4_checks(text, verbose=True):
    """D4: единое определение В2 (строки upr8/spec.py сверены с файлом), запас XGBoost h5 из записанного минимума КЛ0,
    определения несведённых чисел (K1E1, точная LightGBM h5) с источниками, состав прироста N."""
    errs = []

    def chk(ok, msg):
        if verbose:
            print(("OK  " if ok else "ERR ") + "D4: " + msg)
        if not ok:
            errs.append("D4: " + msg)

    sp = (ROOT / "models_v2/gl3v/upr8/spec.py").read_text(encoding="utf-8").splitlines()
    at = lambda n, *w: n <= len(sp) and all(x in sp[n - 1] for x in w)
    chk(at(24, "LIM_PCT") and at(25, "MIN_TICKERS", "MIN_YEARS") and at(26, "CRISIS") and at(27, "GATE_WINDOW")
        and at(35, '"HJ1"') and at(36, '"HJ5"') and at(39, '"XG5"') and at(41, '"LG5"'),
        "upr8/spec.py: строки 24–27 (пороги, кризис, окно) и 35/36/39/41 (базы HJ1, HJ5, XG5, LG5) на местах")
    s3 = section(text, "3. Главный вопрос")
    chk("upr8/spec.py:24–27" in s3 and "без условия (42)" in s3 and "против базы UPR8 клетки" in s3, "раздел 3: В2 — пороги против базы клетки без (42)")
    chk("без условия (42)" in section(text, "8. Вопросы") and "против базы клетки" in section(text, "8. Вопросы"), "вопрос 1 разд. 8 содержит единое определение В2")
    # запас XGBoost h5 при В1: границы из записанных full КЛ0 версий XGBoost h5 (FIX_h5.json), не округлённые
    g = TSELI[("XGBoost", "h=5")]
    raw = [ver(5, i)["m17_full_raw"] for i in ("T2S2.D1", "T2S5.K2", "UPR8.XG5.I5", "T2U.Kv.r2")]
    lo, hi = ru((g - 0.80) / g * 100, 1), ru((g - min(raw)) / g * 100, 1)
    rng = f"{lo}–{hi} %"
    chk(rng in text and "14,0–19,4" not in text, f"запас XGBoost h5 при В1 = {rng} (нижняя граница full {ru(min(raw), 4)} — записанный минимум КЛ0)")
    # несведённые числа: определения и источники названы
    s9 = section(text, "9. Противоречия")
    k = jload("UPR11/decisions_HJ1.json")["base"]["cx"]["params"]
    p4 = SLO[("1", "T1S5.h1.Z.K1E1")]["params"]
    chk(f"**{k}**" in s9 and f"**{p4}**" in s9 and "SLOZHNOST_V2.csv" in s9 and "decisions_HJ1.json" in s9, f"K1E1: названы оба числа ({k} и {p4}) с источниками")
    r2 = SLO[("5", "T3S2.R2")]["params"]
    s4 = (G / "T3/S4/S4_FULL.md").read_text(encoding="utf-8")
    m = re.search(r"(\d{4}) \((\d{3,4})–(\d{4})\)", s4)
    avg = m.group(1) if m else None
    chk(f"**{r2}**" in s9 and avg is not None and f"**≈ {avg}**" in s9 and "S4_FULL.md" in s9, f"точная LightGBM h5: названы {r2} (SLOZHNOST_V2.csv) и ≈ {avg} (S4_FULL.md)")
    return errs


def main():
    text = PLAN.read_text(encoding="utf-8")
    E = expectations()
    errs = check(text, E)
    if "--self-test" in sys.argv:
        print("\n--- self-test: подмены в памяти ---")
        rows = table_rows(section(text, "10. Итоговая таблица"))
        caught = 0
        probes = [E[2], E[3], E[4], E[5], E[-1]]  # М17 точной, цель, S, порог, последняя мера сложности
        for conf, i, s, what in probes:
            line = "| " + " | ".join(rows[conf]) + " |"
            bad = line.replace(s, s[:-1] + ("0" if s[-1] != "0" else "1"), 1)
            t2 = text.replace(line, bad, 1) if line in text else None
            if t2 is None:  # строка в файле записана с иными пробелами — ищем по первой ячейке
                orig = next(l for l in text.splitlines() if l.startswith("| " + conf + " |"))
                t2 = text.replace(orig, orig.replace(s, s[:-1] + ("0" if s[-1] != "0" else "1"), 1), 1)
            e2 = check(t2, E, verbose=False)
            hit = len(e2) > len(errs)
            caught += hit
            print(("поймана " if hit else "НЕ ПОЙМАНА ") + f"подмена «{s}» ({conf}, {what})")
        base_line = "40 140"
        t3 = text.replace(base_line, "40 139")
        hit = len(check(t3, E, verbose=False)) > len(errs)
        caught += hit
        print(("поймана " if hit else "НЕ ПОЙМАНА ") + f"подмена базы N {base_line}")
        d4m = [("14,0–19,9", "14,0–19,4", "старая граница запаса XGBoost h5"), ("без условия (42)", "с условием (42)", "В2 с условием (42)"),
               ("≤ 54 → N 40 140 → ≤ 40 194", "≤ 54 → N 40 140 → ≤ 40 185", "N не сходится с суммой"), ("**≈ 1974**", "**≈ 1975**", "число листьев точной LightGBM h5")]
        for old, new, what in d4m:
            hit = old in text and len(check(text.replace(old, new), E, verbose=False)) > len(errs)
            caught += hit
            print(("поймана " if hit else "НЕ ПОЙМАНА ") + f"подмена D4 «{old}» → «{new}» ({what})")
        if caught != len(probes) + 1 + len(d4m):
            errs.append(f"self-test: поймано {caught} из {len(probes) + 1 + len(d4m)}")
    print(f"\nпроверок чисел таблицы: {len(E)}; расхождений: {len(errs)}")
    for e in errs:
        print("  -", e)
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
