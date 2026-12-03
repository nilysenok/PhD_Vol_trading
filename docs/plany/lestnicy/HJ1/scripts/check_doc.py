"""Структурная проверка LESTNICA.md. Читает сам документ и код спецификации `models_v2/gl3v/upr11/harj.py` (только чтение, код не исполняется).

Запуск: python3 -I docs/plany/lestnicy/HJ1/scripts/check_doc.py [путь к LESTNICA.md]
Проверяет таблицу 1.3:
 1. порядок по мере (компонент, параметров, окно) не убывает; оценки = параметров x 3 / x 5; скачок и переоценка у каждой ступени;
 2. состав ступени считается из формулы в самой таблице (окна x_d, x_w, x_m / EWMA, число β, α, γJ, σ̂²) и сверяется с колонками;
 3. для ступеней, чья форма есть в коде (`SLOPES`, `WINDOW`, `NAMES` в harj.py), параметры = наклоны + 3 (α, γJ, σ̂²), окно, число окон
    сверяются с кодом — не с константами проверки;
 4. число регистрируемых id и оценок пересчитывается и сверяется с текстом раздела 5; в тексте нет устаревшей метки «A13».
"""
import ast
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[5]
p = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "LESTNICA.md"
text = p.read_text(encoding="utf-8")
code = (ROOT / "models_v2/gl3v/upr11/harj.py").read_text(encoding="utf-8")


def table(name):
    m = re.search(rf"^{name} = (\{{.*\}})\s*$", code, re.M)
    return ast.literal_eval(m.group(1))


SLOPES, WINDOW, NAMES = table("SLOPES"), table("WINDOW"), table("NAMES")
FORM = {"DJ": "d", "Dw1": "sum_dw", "DW": "d_w", "E2": "sum", "K1E1": "d_wm", "Cj": "dwm"}  # id ступени -> форма в коде

sec = text.split("### 1.3. Ступени", 1)[1].split("### 1.4", 1)[0]
rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in sec.splitlines() if re.match(r"\| (S\d\d|верх) ", ln)]
bad = []
prev = None
registered = 0
checked_code = 0
for r in rows:
    name, ident, spec, comp, par, est, win, jump, reest = r[:9]
    if name == "верх":
        continue
    c, k = int(comp), int(re.match(r"\d+", par).group())
    w = int(win) if win.isdigit() else 10**6  # EWMA: окно не определено — после конечных
    key = (c, k, w)
    if prev and key < prev:
        bad.append(f"{name}: порядок нарушен {prev} -> {key}")
    prev = key
    if est.split(" / ")[0] != str(k * 3) or est.split(" / ")[1] != str(k * 5):
        bad.append(f"{name}: оценки {est} != {k*3} / {k*5}")
    if jump != "да" or reest != "да":
        bad.append(f"{name}: скачок/переоценка нарушены")
    if "γJ" not in spec:
        bad.append(f"{name}: нет γJ в спецификации")
    # состав из формулы
    ewma = "EWMA" in spec
    wins = {1} if ewma else {x for x in "dwm" if f"x_{x}" in spec}
    comp_f = (1 if ewma else len(wins)) + 1
    beta = spec.count("β")
    par_f = beta + 3  # β..., α, γJ, σ̂²
    if comp_f != c:
        bad.append(f"{name}: компонент {c}, по формуле {comp_f}")
    if par_f != k:
        bad.append(f"{name}: параметров {k}, по формуле {par_f}")
    # состав из кода
    short = re.search(r"UPR12\.HJ1\.(\w+)|T1S5\.h1\.Z\.(\w+)", ident)
    sid = (short.group(1) or short.group(2)) if short else ""
    if sid in FORM:
        checked_code += 1
        f = FORM[sid]
        n_win = len({x for part in NAMES[f] for x in re.findall(r"[dwm]", part)})
        if SLOPES[f] + 3 != k:
            bad.append(f"{name}: параметров {k}, по коду ({f}) {SLOPES[f] + 3}")
        if WINDOW[f] != w:
            bad.append(f"{name}: окно {w}, по коду ({f}) {WINDOW[f]}")
        if n_win + 1 != c:
            bad.append(f"{name}: компонент {c}, по коду ({f}) {n_win + 1}")
    if "не регистрируется" not in ident and sid != "K1E1" and not ident.startswith("`T1S5"):
        registered += 1
print(f"ступеней в таблице 1.3: {len(rows) - 1} + верх; форма сверена с кодом у {checked_code}; регистрируется id: {registered}")
exp = f"{registered} × 3 = {registered*3} на dev + {registered} × 5 = {registered*5} на full = {registered*8}"
if f"{registered} новых id" not in text:
    bad.append(f"раздел 5: нет «{registered} новых id»")
if exp not in text:
    bad.append(f"раздел 5: нет «{exp}»")
# D4: единое определение В2 — ссылки на строки upr8/spec.py сверяются с самим файлом (чтение); обязательные формулировки
spec = (ROOT / "models_v2/gl3v/upr8/spec.py").read_text(encoding="utf-8").splitlines()
at = lambda n, *w: n <= len(spec) and all(x in spec[n - 1] for x in w)
if not (at(24, "LIM_PCT") and at(25, "MIN_TICKERS", "MIN_YEARS") and at(26, "CRISIS") and at(27, "GATE_WINDOW") and at(35, '"HJ1"', "K1E1")):
    bad.append("upr8/spec.py: строки 24–27 и 35 не содержат LIM_PCT, MIN_TICKERS/MIN_YEARS, CRISIS, GATE_WINDOW, HJ1 (K1E1)")
for must in ("upr8/spec.py:24–27", "без условия (42)", "Что считается «оценкой»", "«компонента» = член модели (d, w, m, J)", "upr8/spec.py:35"):
    if must not in text:
        bad.append(f"D4: в тексте нет «{must}»")
for old in ("upr8/spec.py:25–28", "**Вопрос 2.**", "оценка, потолок"):
    if old in text:
        bad.append(f"D4: осталась старая формулировка «{old}»")
if "A13" in text:
    bad.append("в тексте осталась метка «A13»")
if "оценка, потолок" in text:
    bad.append("оценка full названа потолком")
print(f"нарушений: {len(bad)}")
for b in bad:
    print(" ", b)
sys.exit(1 if bad else 0)
