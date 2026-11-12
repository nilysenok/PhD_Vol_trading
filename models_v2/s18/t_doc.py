"""S-T-DOC (Ж-262, Ж-263; `S_T_SPEC.md` разд. 9.4–9.6, 11.5): отчёт `S_TL_REPORT.md` пилота N1.6 — собирается ТОЛЬКО из таблиц `S_TL_*.csv`, `S_T_C0.csv`, `S_T_DATA.md`, ключей `S.T.C0` / `S.T.registered` / `S.T.eval` (включая `amended`) и файлов гейтов; ни одно число не вписано вручную.
Имя отчёта — `S_TL_REPORT.md`: выходы прежнего этапа Ж-256 (имена `S_T_*`, кроме `S_T_C0.csv`, `S_T_DATA.md`) не читаются.
Порядок: первая строка — пометка разд. 9.6; 0) раскрытия (W.G6 (б) красный, переименование); 1) таблица рядов; 2) C0; 3) H-T1, H-T2, T-DEC; 4) защита А и Б; 5) статистика; 6) годы и концентрация; 7) диагностика; 8) параметры; 9) стоимость; 10) ограничения; 11) следующий шаг.
При C0 ложном — только раздел C0 и T-DEC-0. `--write` пишет отчёт; `--check` пересобирает в памяти и сравнивает (только чтение; sha256 отчёта до и после).
Запуск: `python3 -W ignore -m models_v2.s18.t_doc [--write | --check]`."""
from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

from models_v2.s18 import t_doc_fmt as F
from models_v2.s18.t_doc_s1 import data_line, section0, section1, section2, section3
from models_v2.s18.t_doc_s2 import dm_cap, section4, section5, section6, section7
from models_v2.s18.t_doc_s3 import section8, section9, section10, section11

REPORT = "S_TL_REPORT.md"
FIRST = "исследовательский результат на раскрытой истории, не OOS; гипотеза выбрана после просмотра S-C, S-R, S-RCD, Б10"
ORDER = ("X1", "W5-G", "S-RCK", "S-RCD", "S-RCKT", "S-RCKTp", "S-RCKTs", "S-RCKT0", "S-RCDT", "K2", "K3", "K1", "B_mix", "S-RCKZ", "S-RL1")
SELF = sorted(Path(__file__).parent.glob("t_doc*.py"))


def c0_true(rep=F.REP) -> bool:
    v = pd.read_csv(rep / "S_T_C0.csv").set_index("item")["value"]
    return int(v["C0"]) == 1


def short(rep=F.REP) -> str:
    """C0 ложно (разд. 11.5): только раздел C0 и T-DEC-0."""
    v = pd.read_csv(rep / "S_T_C0.csv").set_index("item")["value"].astype(float)
    cp = json.loads(F.CKPT.read_text(encoding="utf-8"))
    sec = section2({"c0": pd.read_csv(rep / "S_T_C0.csv")}, cp, data_line(rep))
    dec = "N1.6 не запускался: условие C0 ложно (ā = %s, интервал [%s; %s], corr(ln q, ln q^p) = %s, corr(ln q, ln(c/RV)) = %s); следующий кандидат N1.5" % (F.pct(v["a_bar"]), F.pct(v["a_lo90"]), F.pct(v["a_hi90"]), F.g(v["corr_q_qp"]), F.g(v["corr_q_cshare"]))
    return md_gaps("\n".join(["# " + FIRST, ""] + sec + ["## 3. T-DEC", "**T-DEC-0:** " + dec]) + "\n")


def build(t: dict, cp: dict, rep=F.REP) -> str:
    head = ["# " + FIRST, "", "Выведено из таблиц `S_TL_*.csv`, `S_T_C0.csv`, ключей CHECKPOINT и файлов гейтов (`t_doc`); D_M: %s. N программы %d / %d. Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD." % (dm_cap(t), cp["S.T.registered"]["n"], cp["S.T.registered"]["n_wide"]), ""]
    body = section0(cp, rep) + section1(t, cp) + section2(t, cp, data_line(rep)) + section3(t, cp) + section4(t) + section5(t, cp) + section6(t) + section7(t) + section8(t) + section9(cp) + section10(t, cp) + section11(t)
    return md_gaps("\n".join(head + body) + "\n")


def md_gaps(txt: str) -> str:
    """Пустая строка перед таблицей markdown, если перед ней текст."""
    return re.sub(r"(?m)^(?![|\n])(.+)\n(\|)", r"\1\n\n\2", txt)


def current(rep=F.REP, ckpt=F.CKPT) -> str:
    if not c0_true(rep):
        return short(rep)
    return build(F.load(rep), json.loads(Path(ckpt).read_text(encoding="utf-8")), rep)


def words(txt: str, t: dict) -> list:
    """«подтверждено» / «лучше» — только внутри формулировок разд. 9.4 (столбец verdict) и текста T-DEC; «эквивалент» — нигде; «восстановлен…», «надёжн…» — только с отрицанием."""
    rest = txt
    for s in list(t["stats"]["verdict"].dropna()) + [str(t["dec"][t["dec"]["id"] == "T-DEC"]["text"].iloc[0])]:
        rest = rest.replace(s, "")
    bad = ["слово «подтверждено» / «лучше» вне формулировок разд. 9.4"] * bool(re.search(r"(?<![а-яё])(подтверждено|лучше)(?![а-яё])", rest))
    bad += ["слово «эквивалент» в отчёте"] * ("эквивалент" in txt)
    for m in re.finditer(r"восстанов\w*|восстанавл\w*|надёжн\w*|надежн\w*", txt):
        bad += ["«%s» без отрицания" % m.group(0)] * (not re.search(r"\bне\s+(?:\w+\s+){0,2}$", txt[max(0, m.start() - 25):m.start()]))
    return bad


def sources_clean() -> list:
    """В генераторе нет вписанных результатов: ни вещественных констант, ни строк с числом из ≥ 3 десятичных знаков."""
    bad = []
    for p in SELF:
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Constant) and isinstance(n.value, float):
                bad.append("%s: вещественная константа %r" % (p.name, n.value))
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and re.search(r"[0-9][.,][0-9]{3,}", n.value):
                bad.append("%s: число в строке %r" % (p.name, n.value[:40]))
    return bad


def keys_vs_tables(t: dict, cp: dict, rep=F.REP) -> list:
    ev, d = cp["S.T.eval"], t["dec"].set_index("id")
    bad = ["таблица %s ≠ sha256 в ключе S.T.eval" % n for n in F.OUTS.values() if hashlib.sha256((rep / n).read_bytes()).hexdigest() != ev["outputs"].get(n)]
    s = t["stats"]
    bad += ["N Холма таблицы ≠ ключу S.T.registered"] * (int(s["n_holm"].iloc[0]) != cp["S.T.registered"]["n"] or int(s["n_holm_wide"].iloc[0]) != cp["S.T.registered"]["n_wide"])
    bad += ["T-DEC таблицы ≠ ключу S.T.eval"] * (str(int(float(d.loc["T-DEC", "value"]))) != str(ev["decision"]))
    bad += ["H-T1 / H-T2 таблицы ≠ ключу"] * ((str(d.loc["H-T1", "passed"]) == "True") != ev["h_t1"] or (str(d.loc["H-T2", "passed"]) == "True") != ev["h_t2"])
    v, k0 = t["c0"].set_index("item")["value"], cp["S.T.C0"]
    bad += ["C0 таблицы ≠ ключу S.T.C0"] * (not math.isclose(float(v["a_bar"]), k0["a_bar"], rel_tol=1 / 10**9) or int(v["n_S0"]) != k0["n_S0"] or (int(v["C0"]) == 1) != k0["c0"])
    return bad


def verdicts(t: dict, txt: str) -> list:
    """Каждая формулировка вердикта (разд. 9.4) = правилу по Δ, p Холма (N) и p SPA своей строки; и в таблице, и в отчёте."""
    alpha, bad = 5 / 100, []
    for _, r in t["stats"][t["stats"]["kind"] == "main"].iterrows():
        if not r["delta_pct"] < 0:
            want = "численно не лучше %s; не подтверждено" % r["base"]
        elif r["p_holm_N"] < alpha and r["p_spa_c"] < alpha:
            want = "лучше %s; подтверждено (p Холма N < 0,05 и p SPA < 0,05)" % r["base"]
        else:
            want = "численно лучше %s; не подтверждено (p Холма N ≥ 0,05 или p SPA ≥ 0,05)" % r["base"]
        bad += ["вердикт %s в STATS ≠ правилу разд. 9.4" % r["hypothesis"]] * (r["verdict"] != want)
        bad += ["вердикт %s в отчёте ≠ правилу разд. 9.4" % r["hypothesis"]] * (not txt.rstrip().count("; " + want) and want not in txt)
    return bad


def structure(txt: str, t: dict) -> list:
    bad = ["первая строка не пометка разд. 9.6"] * (not txt.startswith("# " + FIRST + "\n")) + ["пометка ≠ первой строке S_TL_TABLE.csv"] * (F.first_comment() != FIRST)
    bad += ["нет границ дат и n у таблиц"] * (txt.count(dm_cap(t)) < 7)
    heads = [txt.find("\n## %d." % i) for i in range(12)]
    bad += ["порядок разделов ≠ заданию"] * (min(heads) < 0 or heads != sorted(heads))
    w, tab = txt.find("W.G6 (б) красный"), txt.find("\n| ряд |")
    bad += ["раскрытие W.G6 (б) не раньше таблиц и выводов"] * (w < 0 or not w < tab or not w < txt.find("\n## 3."))
    pos = [txt.find("\n| %s |" % c) for c in cells(t["table"])]
    bad += ["первая таблица: порядок рядов ≠ разд. 9.6"] * (list(t["table"][t["table"]["role"] == "main"]["series"]) != list(ORDER) or min(pos) < 0 or pos != sorted(pos))
    return bad


def cells(tb) -> list:
    return [r["series"] + (" — " + r["label"] if isinstance(r["label"], str) else "") for _, r in tb[tb["role"] == "main"].iterrows()]


def check(rep=F.REP, ckpt=F.CKPT) -> list:
    p = rep / REPORT
    txt = p.read_text(encoding="utf-8") if p.exists() else ""
    try:                                   # таблицы, из которых отчёт не собирается, — отказ проверки, не падение
        bad = [] if p.exists() and txt == current(rep, ckpt) else ["отчёт ≠ пересборке из таблиц"]
        bad += sources_clean()
        if not c0_true(rep):
            return bad + ["при C0 ложном нет T-DEC-0"] * ("T-DEC-0" not in txt)
        t, cp = F.load(rep), json.loads(Path(ckpt).read_text(encoding="utf-8"))
        return bad + verdicts(t, txt) + structure(txt, t) + keys_vs_tables(t, cp, rep) + words(txt, t)
    except (KeyError, IndexError, ValueError, SystemExit) as e:
        return ["таблицы не разбираются (%s: %s): отчёт не пересобирается" % (type(e).__name__, str(e)[:60])]


if __name__ == "__main__":
    out = F.REP / REPORT
    if "--write" in sys.argv:
        out.write_text(current(), encoding="utf-8")
        print("записано", REPORT)
    elif "--check" in sys.argv:
        h0 = hashlib.sha256(out.read_bytes()).hexdigest() if out.exists() else ""
        b = check()
        b += ["--check изменил отчёт"] * (out.exists() and hashlib.sha256(out.read_bytes()).hexdigest() != h0)
        print("S-T doc --check: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write или --check")
