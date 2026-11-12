"""S-B10-EVAL-2 (Ж-260, Ж-261; `S_B10_SPEC.md`, разд. 10.6): отчёт `S_B10_REPORT.md` — собирается ТОЛЬКО из таблиц `S_B10_*.csv` (EVAL-1 и EVAL-2), ключей CHECKPOINT и файлов гейтов; ни одного вписанного вручную числа результата (№ 151).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD; исследовательский, на раскрытой истории, не OOS. Пометка — первой строкой; раскрытие красного M.G4 IMPL-1 — первым разделом; отчёт называется «передача».
Порядок: 1 раскрытия; 2 (а) качество итогового прогноза (первая таблица, S-B10 против семи баз, добавочный эффект к S-RCK и S-RCD); 3 ответ A-B10; 4 B10-DEC и защита; 5 статистика; 6 годы и срезы; 7 (б) устойчивость параметров;
8 (в) вклад π и C — контрасты, разложение, COMP, нуль; 9 параметры (описательно); 10 воспроизводимость и стоимость; 11 ограничения этого эксперимента; 12 следующий шаг.
Если A-B10 / B10-DEC в `S_B10_DEC.csv` с пометкой «COMP — после EVAL-2» — окончательные значения выводятся здесь из `S_B10_COMP.csv` кодом EVAL-1 (`b10_eval_gd`).
Запуск: `python3 -W ignore -m models_v2.s18.b10_doc [--write | --check]` (`--check` — только чтение: пересборка и сверка, sha256 отчёта до и после)."""
from __future__ import annotations

import json
import re
import sys

import pandas as pd

from models_v2.s18 import b10_eval as E
from models_v2.s18 import b10_eval_gd as GD
from models_v2.s18.b10_doc_s1 import ORDER, disclosures, section_ab10, section_dec, section_quality
from models_v2.s18.b10_doc_s2 import contrast_lines, params_lines, slices_lines, stability_lines, stats_lines, years_lines
from models_v2.s18.b10_doc_s3 import limits_lines, next_lines, repro_lines
from models_v2.s18.z_doc_fmt import cap

REPORT, FIRST = "S_B10_REPORT.md", E.MARK
HEADS = ("1. Раскрытия", "2. (а) Качество итогового прогноза", "3. Ответ на вопрос владельца (A-B10)", "4. Решение B10-DEC и защита", "5. Статистика", "6. Годы и срезы", "7. (б) Устойчивость параметров π (b) и C (θ)",
         "8. (в) Можно ли отдельно интерпретировать вклад π и C", "9. Параметры (описательно)", "10. Воспроизводимость и стоимость", "11. Ограничения этого эксперимента", "12. Следующий шаг")
BAD = (("восстановлен", "параметры названы «восстановленными»"), ("надёжно оцен", "параметры названы «надёжно оценёнными»"), ("идентифицирован", "параметры названы «идентифицированными»"), ("эквивалент", "слово «эквивалент»"))


def tabs(rep=E.REP) -> dict:
    t = {k: pd.read_csv(rep / n, comment="#") for k, n in zip(E.KEYS, E.OUTS)}
    t.update(decomp=_csv(rep / "S_B10_DECOMP.csv"), comp=_csv(rep / "S_B10_COMP.csv"), stab=_csv(rep / "S_B10_STAB.csv"), null=pd.read_csv(rep / "S_B10_NULL.csv", comment="#"))
    return t


def _csv(p) -> pd.DataFrame:
    return pd.read_csv(p, comment="#", dtype={"key": str, "text": str, "first": str, "last": str})


def final_dec(t: dict) -> tuple:
    """A-B10 и B10-DEC: из `S_B10_DEC.csv`; если там пометка «COMP — после EVAL-2» — пересчёт кодом EVAL-1 по COMP из таблицы."""
    dec = t["dec"]
    if "COMP — после EVAL-2" not in " ".join(dec["value"].astype(str)) + " ".join(dec["text"].fillna("")):
        return dec, False
    comp = t["comp"][(t["comp"]["kind"] == "verdict") & (t["comp"]["item"] == "COMP")]["text"].iloc[0]
    return GD.dec_rows(t["table"], t["guard"], t["stats"], str(comp)), True


def build(t: dict, cp: dict, root=E.ROOT) -> str:
    dec, fixed = final_dec(t)
    tb = t["table"]
    c = cap(tb["first_tplus"].iloc[0], tb["last_tplus"].iloc[0], tb["n"].iloc[0])
    L = ["# " + FIRST, "", "Отчёт S-B10 (совместное обучение доверия π и поправки C под R; Ж-260, Ж-261): выведен из таблиц `S_B10_*.csv` (`b10_doc`); D_M: %s. Δ в %% QLIKE базы, минус — лучше." % c, ""]
    secs = [disclosures(root), section_quality(t), section_ab10(t, dec, fixed), section_dec(t, dec), stats_lines(t, t["stats"]), years_lines(t) + slices_lines(t, tb), stability_lines(t["stab"]),
            contrast_lines(t, t["decomp"], t["comp"], t["null"]), params_lines(t), repro_lines(root, cp), limits_lines(t, t["decomp"], t["comp"], t["stab"], t["null"], "", root), next_lines(dec)]
    for h, s in zip(HEADS, secs):
        L += ["## " + h, ""] + s + [""]
    return "\n".join(L).rstrip("\n") + "\n"


def current(rep=E.REP, ckpt=E.CKPT) -> str:
    return build(tabs(rep), json.loads(ckpt.read_text(encoding="utf-8")))


def words(txt: str, t: dict) -> list:
    """«подтверждено» / «лучше» — только внутри формулировок разд. 8.6 (столбец verdict) и текстов решений; запрещённые названия параметров и «эквивалент» — нигде."""
    rest = txt
    for s in sorted(list(t["stats"]["verdict"].dropna()) + list(t["dec"]["text"].dropna()) + [str(x) for x in t["dec"]["value"]], key=len, reverse=True):
        rest = rest.replace(s, "")
    rest = rest.replace("минус — лучше", "")
    return ["слово «подтверждено» / «лучше» вне формулировок разд. 8.6"] * bool(re.search(r"(?<![а-яё])(подтверждено|лучше)(?![а-яё])", rest)) + [m for w, m in BAD if w in txt.lower()]


def check(rep=E.REP, ckpt=E.CKPT) -> list:
    p = rep / REPORT
    txt = p.read_text(encoding="utf-8") if p.exists() else ""
    t, bad = tabs(rep), []
    bad += [] if p.exists() and txt == current(rep, ckpt) else ["отчёт ≠ пересборке из таблиц"]
    bad += ["первая строка не пометка разд. 8"] * (not txt.startswith("# " + FIRST + "\n"))
    bad += ["нет границ дат и n"] * ("t⁺ 2018-01-04…2026-11-10, n = 2198" not in txt)
    heads = [txt.find("## " + h) for h in HEADS]
    bad += ["порядок разделов ≠ 10.6 / Ж-261"] * (min(heads) < 0 or heads != sorted(heads))
    pos = [txt.find("| %s |" % s) for s in ORDER]
    bad += ["первая таблица: порядок рядов ≠ заданию"] * (min(pos) < 0 or pos != sorted(pos))
    bad += ["первая таблица не раньше остальных"] * (not (txt.find("### 2.1") < txt.find("| X1 |") < txt.find("### 2.2")))
    bad += ["нет раскрытия красного M.G4 / слова «передача»"] * ("КРАСНЫЙ" not in txt or "передача" not in txt)
    bad += ["M.G4 раскрыт не первым разделом"] * (txt.find("M.G4") > txt.find("## 2."))
    bad += ["нет пометки о параметрах"] * (txt.count("M.G4 красный: идентифицируемость не подтверждена") < 3)
    d = t["dec"].set_index("id")
    bad += ["A-B10 / B10-DEC отчёта ≠ DEC.csv (кроме пометки COMP)"] * (not final_dec(t)[1] and ("**A-B10 (код пункта %s)" % d.loc["A-B10", "value"] not in txt or "**B10-DEC (код %s)" % d.loc["B10-DEC", "value"] not in txt))
    return bad + words(txt, t)


if __name__ == "__main__":
    if "--write" in sys.argv:
        (E.REP / REPORT).write_text(current(), encoding="utf-8")
        print("записано", REPORT)
    elif "--check" in sys.argv:
        h0 = (E.REP / REPORT).read_bytes() if (E.REP / REPORT).exists() else b""
        b = check()
        b += ["--check изменил отчёт"] * ((E.REP / REPORT).exists() and (E.REP / REPORT).read_bytes() != h0)
        print("b10_doc --check: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write или --check")
