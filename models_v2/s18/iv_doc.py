"""S-IV-DOC (Ж-266/Ж-267; `S_IV_SPEC.md` разд. 7.4–7.6, 11; гейты O.G1–O.G2): отчёт `S_IV_REPORT.md` — собирается ТОЛЬКО из таблиц `S_IV_*.csv`, ключей CHECKPOINT (`S.IV.SYN`, `S.IV.registered`, `S.IV.eval`) и `R_OPTIMALITY.md` (ссылка). Ни одно число не вписано вручную.
Порядок (Ж-267 п. 6): первая строка — пометка разд. 7.4 → 1 раскрытия → 2 таблица абсолютных QLIKE → 3 добавочный эффект и IV-DEC → 4 годы, срезы → 5 неопределённость и статистика → 6 защита А и Б → 7 синтетика (калибровка, регуляризация, правило, нулевой сигнал — раздельно) → 8 связь со статусом R → 9 параметры → 10 ограничения → 11 следующий шаг.
Слова «лучше» и «подтверждено» рождает одна функция `iv_doc_s1.verdict` (Δ < 0; «подтверждено» — только p Холма N < 0,05 и p SPA < 0,05). При IV-DEC-0 (допуск не пройден, ключ `S.IV.eval.decision`) — только пометка и раздел допуска.
Публичное API: `tabs`, `build(t, cp)`, `current()`, `check() -> list` (только чтение), `problems(txt, t, cp)`. Запуск: `python3 -W ignore -m models_v2.s18.iv_doc [--write | --check]`."""
from __future__ import annotations

import hashlib
import json
import re
import sys

import pandas as pd

from models_v2.s18 import iv_doc_chk as K
from models_v2.s18 import iv_eval as E
from models_v2.s18.iv_doc_s1 import dec_lines, first_table, guard_lines, hyp_lines, slices_lines, verdict, years_lines
from models_v2.s18.iv_doc_s2 import dec0_lines, link_lines, params_lines, stats_lines, syn_lines
from models_v2.s18.z_doc_fmt import cap

FIRST, R_OPT = E.MARK, E.ROOT / "docs/otchety/harj_struct/R_OPTIMALITY.md"
HEADS = ("Раскрытия", "Таблица абсолютных QLIKE", "Добавочный эффект и решение IV-DEC", "Годы и срезы", "Неопределённость и статистика", "Защита А и Б", "Синтетика допуска и абляции", "Связь со статусом R", "Параметры (описательно)", "Ограничения", "Следующий шаг")
PREFIX = {"1": "IV численно улучшила", "2": "IV численно лучше", "3": "выигрыш над S-RCK", "4": "условный эффект не связан", "5": "IV не улучшила S-RCK"}


def tabs(rep=E.REP) -> dict:
    return {k: pd.read_csv(rep / n, comment="#") for k, n in zip(E.KEYS, E.OUTS) if (rep / n).exists()}


def cpoint(ckpt=E.CKPT) -> dict:
    return json.loads(ckpt.read_text(encoding="utf-8"))


def is_dec0(cp: dict) -> bool:
    return cp.get(E.KEY, {}).get("decision") == "IV-DEC-0"


def disclosures(sy: dict, y: pd.DataFrame) -> list:
    return ["- T8 листа IV-MODEL закрыт **частично**: мутант IV-M9 модели не прогонялся.",
            "- Параметры на синтетике не восстанавливаются: покрытие 90 %% сэндвич-интервала на сильном сценарии %.2f (`S.strong.IV.cover90`), ошибка %.2f (`S.strong.IV.param_relerr`); вклад признаков измеряется только контрастами рядов." % (sy["S.strong.IV.cover90"], sy["S.strong.IV.param_relerr"]),
            "- Срезы (без 2022-02-24, без влиятельного дня, Δ_trim) — строки `kind = slice` в `S_IV_YEARS.csv`: %d строк." % int((y["kind"] == "slice").sum()),
            "- Шум синтетического допуска — «калиброванный», не шум W.G6 (↺ в `S_IV_SPEC.md`, откат — заменить на «stress»); шум W.G6 показан диагностикой.",
            "- Конструкция предложена после просмотра результатов; критерии и пороги разд. 7 объявлены и зарегистрированы до счёта; N программы вырос на число рядов IV."]


def syn(rep) -> dict:
    p = rep / "S_IV_SYN.csv"
    return dict(pd.read_csv(p if p.exists() else E.REP / "S_IV_SYN.csv").set_index("key")["value"])


def build(t: dict, cp: dict, rep=E.REP) -> str:
    head = ["# " + FIRST, ""]
    if is_dec0(cp):
        return "\n".join(head + ["## Допуск IV-SYN (IV-DEC-0)"] + dec0_lines(cp, str(t["dec"].iloc[-1]["text"]))) + "\n"
    tb, k = t["table"], cp["S.IV.registered"]
    cp_ = cap(tb["first_tplus"].iloc[0], tb["last_tplus"].iloc[0], tb["n"].iloc[0])
    sy = syn(rep)
    d = lambda i: "## %d. %s" % (i + 1, HEADS[i])
    L = head + ["Выведено из таблиц `S_IV_*.csv` (`iv_doc`); D_M: %s. Обычная QLIKE (среднее дневных потерь, без обрезки); Δ в %% QLIKE базы, минус — ниже потеря; N программы %d / %d. DEVELOPMENT / HISTORICAL WALK-FORWARD." % (cp_, k["n"], k["n_wide"]), ""]
    L += [d(0)] + disclosures(sy, t["years"]) + ["", d(1) + " (%s)" % cp_] + first_table(tb) + [d(2)] + hyp_lines(t) + dec_lines(t) + [d(3)] + years_lines(t["years"]) + slices_lines(t["years"])
    L += [d(4)] + stats_lines(t, cp) + [d(5)] + guard_lines(t["guard"]) + [d(6)] + syn_lines(sy, cp) + [d(7)] + link_lines(t) + [d(8)] + params_lines(t["params"])
    L += [d(9), "- Разработка на раскрытой истории (2018–2026), не OOS; отсутствие значимой разницы не доказывает отсутствия эффекта.", "- Признаки φ фиксированы и не новые (Ж-266 п. 2): проверяются параметризация и процедура, не информация; синтетика — на реальных φ и F0.", "- S-IV включается с 2020-08-03; до этого S-IV ≡ S-RCK ≡ W5-G (Δ = 0 точно).", "- Выбор по минимуму QLIKE и по победам по годам не производился.", ""]
    code = t["dec"].set_index("id").loc["IV-DEC", "value"]
    return "\n".join(L + [d(10), "Направление не закрыто; следующий шаг — решение владельца (класс A) по %s. S-RCK не заменяется без решения владельца." % code, ""]) + "\n"


def current(rep=E.REP, ckpt=E.CKPT) -> str:
    return build(tabs(rep), cpoint(ckpt), rep)


def dec_code(d: pd.DataFrame) -> str:
    p = d.set_index("id")["passed"].map(lambda x: str(x) == "True")      # столбец смешанный («—» у справочных строк): bool("False") был бы True
    if not p["H-IV1"]:
        return "5"
    if not p["H-IV2"]:
        return "3"
    return "4" if not p["H-IV3"] else "1" if (p["У к W5-G"] and p["У к S-RCK"] and p["S-IV против S-IVL"]) else "2"


def problems(txt: str, t: dict, cp: dict, rep=E.REP) -> list:
    bad = ["первая строка не пометка разд. 7.4"] * (not txt.startswith("# " + FIRST + "\n"))
    if is_dec0(cp):
        return bad + ["при IV-DEC-0 в отчёте не только раздел допуска"] * ("## 2." in txt)
    st, tb = t["stats"], t["table"]
    bad += ["нет границ дат и n первой таблицы"] * (cap(tb["first_tplus"].iloc[0], tb["last_tplus"].iloc[0], tb["n"].iloc[0]) not in txt)
    pos = [txt.find("## %d. " % (i + 1)) for i in range(len(HEADS))]
    bad += ["порядок разделов ≠ Ж-267 п. 6"] * (min(pos) < 0 or pos != sorted(pos))
    rows = [txt.find("| %s |" % s, pos[1]) for s in tb["series"]]
    bad += ["первая таблица: порядок рядов или не раньше добавочного эффекта"] * (min(rows) < 0 or rows != sorted(rows) or rows[-1] > pos[2])
    for _, r in st[st["kind"] == "main"].iterrows():
        v = verdict(r["delta_pct"], r["p_holm_N"], r["p_spa_c"], r["base"])
        bad += ["вердикт %s в таблице ≠ выводу из Δ и p (№ 182 б)" % r["base"]] * (r["verdict"] != v)
        bad += ["вердикта %s нет в отчёте" % r["base"]] * (v not in txt)
    bad += K.words(txt, t)
    d = t["dec"].set_index("id").loc["IV-DEC"]
    c = dec_code(t["dec"])
    bad += ["IV-DEC %s ≠ выведенному IV-DEC-%s (№ 182 б)" % (d["value"], c)] * (str(d["value"]) != "IV-DEC-" + c or not str(d["text"]).startswith(PREFIX[c]))
    bad += ["IV-DEC %s не в отчёте" % d["value"]] * (str(d["text"]) not in txt)
    bad += K.sha_key(rep, cp, E.OUTS)
    return bad + ["нет ссылки на R_OPTIMALITY.md"] * (not R_OPT.exists() or "R_OPTIMALITY.md" not in txt)


def check(rep=E.REP, ckpt=E.CKPT) -> list:
    p = rep / E.REPORT
    h0 = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""
    cp, t = cpoint(ckpt), tabs(rep)
    txt = p.read_text(encoding="utf-8") if p.exists() else ""
    bad = [] if p.exists() and txt == current(rep, ckpt) else ["отчёт ≠ пересборке из таблиц"]
    bad += problems(txt, t, cp, rep)
    if not is_dec0(cp):
        bad += K.recompute(t, E.load_inputs(ckpt))
    return bad + ["--check изменил отчёт"] * (h0 != (hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""))


if __name__ == "__main__":
    if "--write" in sys.argv:
        (E.REP / E.REPORT).write_text(current(), encoding="utf-8")
        print("записано", E.REPORT)
    elif "--check" in sys.argv:
        b = check()
        print("S-IV doc --check: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write или --check")
