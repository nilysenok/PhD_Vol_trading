"""Гейты круга В2 (Ж-346 / Ж-347, 03.12.2026): сверка раздела «Критерий выбора» карточки лестницы с первичными файлами.

Запуск: python3 -I docs/plany/lestnicy/<ID>/scripts/check_v2.py [корень]; только чтение, код проекта не исполняется (разбор `ast` и текста).
Один и тот же файл лежит в каталогах HJ1, HJ5, XG5, LG5; лестницу определяет по своему пути.
Проверяет:
 1. пороги В2 (`LIM_PCT`, `MIN_TICKERS`, `MIN_YEARS`, `CRISIS`, `GATE_WINDOW`) и строку базы клетки — из `models_v2/gl3v/upr8/spec.py`; в разделе они выписаны теми же числами и ссылками на строки;
 2. цель из `docs/otchety/gl3v/COVERAGE/TSELI_12.csv` и ворота 0,97 × цель — выписаны в разделе;
 3. только HJ1, HJ5: таблица допуска «d / w / m / J» — состав каждой ступени сверен с формулой таблицы ступеней карточки (HJ1) или с колонкой «Члены» и кодом `upr11/harj.py` (HJ5);
    допуск = все четыре «да»; числа «допущено ниже текущей простой» и «исключено условием HAR-J» пересчитаны и стоят в тексте;
 4. обязательные формулировки: слова владельца, пометка «пороги записаны до счёта», «без условия (42)».
Код возврата 1 при любом расхождении.
"""
import ast
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
CARD = HERE.parents[1].name
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[5]
DOC = HERE.parents[1] / "LESTNICA.md"
CFG = {  # model, h в TSELI_12.csv; ключ клетки в BASE upr8/spec.py; hj — применяется условие HAR-J
    "HJ1": ("HAR-J", 1, "HJ1", True),
    "HJ5": ("HAR-J", 5, "HJ5", True),
    "XG5": ("XGBoost", 5, "XG5", False),
    "LG5": ("LightGBM", 5, "LG5", False),
}
model, h, cell, hj = CFG[CARD]
FAILS = []


def say(ok, msg):
    print(("ok    " if ok else "FAIL  ") + msg)
    if not ok:
        FAILS.append(msg)


text = DOC.read_text(encoding="utf-8")
m = re.search(r"^## Критерий выбора \(решение владельца Ж-346 / Ж-347.*?(?=^## )", text, re.M | re.S)
say(bool(m), "раздел «Критерий выбора (решение владельца Ж-346 / Ж-347…)» есть и стоит до раздела «Изменения»")
sec = m.group(0) if m else ""
if m:
    say(text.find("## Изменения") == -1 or m.start() < text.find("## Изменения"), "раздел стоит в начале карточки (до «Изменения»)")

# --- 1. пороги из upr8/spec.py
spec_path = ROOT / "models_v2/gl3v/upr8/spec.py"
tree = ast.parse(spec_path.read_text(encoding="utf-8"))
val, line = {}, {}
base_line = None
for n in tree.body:
    if not isinstance(n, ast.Assign):
        continue
    t = n.targets[0]
    if isinstance(t, ast.Name) and t.id in ("LIM_PCT", "GATE_WINDOW", "CRISIS"):
        val[t.id], line[t.id] = ast.literal_eval(n.value), n.lineno
    elif isinstance(t, ast.Tuple) and [e.id for e in t.elts] == ["MIN_TICKERS", "MIN_YEARS"]:
        a, b = ast.literal_eval(n.value)
        val["MIN_TICKERS"], val["MIN_YEARS"], line["MIN"] = a, b, n.lineno
    elif isinstance(t, ast.Name) and t.id == "BASE":
        for k in n.value.keys:
            if k.value == cell:
                base_line = k.lineno
lo, hi = min(line["LIM_PCT"], line["MIN"], line["CRISIS"], line["GATE_WINDOW"]), max(line["LIM_PCT"], line["MIN"], line["CRISIS"], line["GATE_WINDOW"])
say(val["LIM_PCT"] == 1.0 and (val["MIN_TICKERS"], val["MIN_YEARS"]) == (14, 4), f"spec.py: LIM_PCT {val['LIM_PCT']}, MIN_TICKERS {val['MIN_TICKERS']}, MIN_YEARS {val['MIN_YEARS']} (ожидалось 1.0, 14, 4)")
cr = val["CRISIS"]["2020-02…04"]
say(cr == ("2020-02-01", "2020-04-30") and val["GATE_WINDOW"] == "2020-02…04", f"spec.py: кризис {cr}, решающее окно {val['GATE_WINDOW']}")
say(base_line is not None, f"spec.py: база клетки {cell} стоит в строке {base_line}")
need = [
    f"upr8/spec.py:{lo}–{hi}", f"upr8/spec.py:{base_line}",
    f"`LIM_PCT = {val['LIM_PCT']}`", f"`MIN_TICKERS, MIN_YEARS = {val['MIN_TICKERS']}, {val['MIN_YEARS']}`", f"`GATE_WINDOW = \"{val['GATE_WINDOW']}\"`",
    "2020-02-01…2020-04-30", "1,0 %", f"{val['MIN_TICKERS']} из 17", f"{val['MIN_YEARS']} из 5", "без условия (42)",
]
# --- 2. цель и ворота
rows = list(csv.DictReader(open(ROOT / "docs/otchety/gl3v/COVERAGE/TSELI_12.csv", encoding="utf-8")))
r = [x for x in rows if x["Модель"] == model and x["h"] == f"h={h}"][0]
target = float(r["Цель"].replace(",", "."))
gate = round(0.97 * target, 4)
need += [f"{target:.3f}".replace(".", ","), f"{gate:.4f}".rstrip("0").replace(".", ",")]
say(True, f"TSELI_12.csv: цель {target}, ворота 0,97 × цель = {gate}")
# --- 4. слова владельца и пометка
need += [
    "Критерий ступени: В2, а не В1. Цель на full с буфером 3% плюс пороги устойчивости, записанные до счёта.",
    "Результаты по В1 и В3 показать рядом справочно, на выбор они не влияют.",
    "пороги записаны до счёта, 03.12.2026, коммит — следующий после этой правки; после просмотра результатов не двигаются (`otbor_statistika.md` п. 5)",
]
if hj:
    need += ["Для HAR-J обязательны дневная, недельная и месячная компоненты и скачок."]
for s in need:
    say(s in sec, f"в разделе есть «{s}»")

# --- 3. условие HAR-J
if hj:
    sub = re.search(r"^### Допуск по условию HAR-J.*?(?=^#{2,3} )", sec + "\n## ", re.M | re.S)
    say(bool(sub), "подраздел «Допуск по условию HAR-J» есть")
    body = sub.group(0) if sub else ""
    tab = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in body.splitlines() if ln.startswith("|")]
    tab = [x for x in tab[2:]]  # без шапки и разделителя
    # состав из таблицы ступеней карточки
    comp = {}
    if CARD == "HJ1":
        s13 = text.split("### 1.3. Ступени", 1)[1].split("### 1.4", 1)[0]
        for ln in s13.splitlines():
            mm = re.match(r"\| (S\d\d|верх) \|", ln)
            if mm:
                c = [x.strip() for x in ln.strip().strip("|").split("|")]
                spec = c[2]
                if c[0] == "верх":
                    comp["верх"] = ("да", "да", "да", "да")
                else:
                    ew = "EWMA" in spec
                    comp[c[0]] = tuple("да" if (not ew and f"x_{x}" in spec) else "нет" for x in "dwm") + ("да" if "γJ" in spec else "нет",)
        keyf = lambda c0: re.search(r"\((S\d\d)\b", c0).group(1) if re.search(r"\((S\d\d)\b", c0) else ("верх" if c0.startswith("верх") else None)
        simple = "S13"
    else:
        harj = (ROOT / "models_v2/gl3v/upr11/harj.py").read_text(encoding="utf-8")
        names = ast.literal_eval(re.search(r"^NAMES = (\{.*\})\s*$", harj, re.M).group(1))
        s23 = text.split("### 2.3.", 1)[1].split("**Контроль", 1)[0]
        for ln in s23.splitlines():
            mm = re.match(r"\| (\d+) \| (\d+) \|", ln)
            if mm:
                c = [x.strip() for x in ln.strip().strip("|").split("|")]
                members = {x.strip() for x in c[5].split(",")}
                rv = c[4].strip("` ")
                letters = {x for part in names[rv] for x in re.findall(r"[dwm]", part)}
                say(letters | {"J"} == members, f"№ {c[0]} {c[2]}: члены «{c[5]}» = окна кода {rv} {sorted(letters)} + J")
                comp[c[0]] = tuple("да" if x in members else "нет" for x in "dwm") + ("да" if "J" in members else "нет",)
        keyf = lambda c0: (re.match(r"№ (\d+) ·", c0).group(1) if re.match(r"№ (\d+) ·", c0) else None)
        simple = "12"
    say(len(tab) == len(comp), f"строк в таблице допуска {len(tab)} = строк таблицы ступеней {len(comp)}")
    admitted_below = excluded = 0
    seen_simple = False
    for c in tab:
        k = keyf(c[0])
        marks = tuple(c[1:5])
        ok_vals = all(x in ("да", "нет", "не записано") for x in marks)
        adm = c[6].startswith("допущена")
        want = all(x == "да" for x in marks)
        say(ok_vals and adm == want and (k in comp) and (marks == comp[k] if k in comp else False), f"{c[0]}: d/w/m/J = {'/'.join(marks)}; допуск «{c[6][:28]}» (состав из карточки: {'/'.join(comp.get(k, ('?',)))})")
        if k == simple:
            seen_simple = True
        if not seen_simple and k != simple:
            if adm:
                admitted_below += 1
            else:
                excluded += 1
    say(seen_simple, f"текущая простая ({simple}) есть в таблице допуска и допущена")
    say(f"допущено ниже текущей простой: {admitted_below}" in sec.lower() and f"исключено условием har-j: {excluded}" in sec.lower(),
        f"в разделе стоят «допущено ниже текущей простой: {admitted_below}» и «исключено условием HAR-J: {excluded}» (пересчитано по таблице)")
else:
    say("к бустингам не относится" in sec, "в разделе сказано, что условие HAR-J к бустингам не относится")

print(f"{CARD}: нарушений {len(FAILS)}")
sys.exit(1 if FAILS else 0)
