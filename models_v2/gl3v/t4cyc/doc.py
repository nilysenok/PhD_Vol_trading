"""CYC.md: документ из таблиц `build.gather`. Числа не вписаны в текст генератора: все — из файлов-источников (путь — в каждой строке)."""
from __future__ import annotations

from . import build
from .lgb import MARK
from .src import DASH, fmt


def esc(s) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def table(cols: list, rows: list) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _pct(x) -> str:
    return DASH if x is None else fmt(x, 2)


def render(d: dict) -> str:
    tot = build.totals(d)
    ch = d["channels"]
    L = ["# CYC — полная таблица циклов гибрида C0–C13 с абляциями и причинами отказа (лист Р11-CYC)", ""]
    L.append(f"Статус: исследовательский результат; dev 2017–2021 — выбор, full 2017–2025 — справочно; все числа SBER — потолок. Выпуск FIX R{ch[0]['release']}, "
             f"commit `{ch[0]['commit']}`. Каналы гибрида выпуска: " + "; ".join(f"h{c['h']} — цикл {c['cycle']} ({c['stage']}, `{c['id']}`)" for c in ch)
             + ". Таблица построена кодом `models_v2/gl3v/t4cyc/` из CSV и MD отчётов циклов; `--check` пересобирает и сверяет. Шкалы О и С не сопоставимы между строками; "
               "метрика цикла 1 — D1, остальных — М17; проценты, не bps.")
    L += ["", "Причина отказа — дословный текст столбца `reason` файла `C*_R1.csv` (и слова записанного решения для циклов без R1). Своих формулировок нет. "
          "Цикл C0 — ворота и карточка (правила R1 нет); C13 — диагностика и проект без регистрации ступеней; C14, C15 — LightGBM, в итог гибрида не входят.", ""]
    L += ["## 1. Принято ступеней по горизонтам (гибрид, циклы C1–C12; C0, C13, ревизия C1 r2, C14, C15 в счёт не входят)", ""]
    L.append(table(["h", "Циклов со строками R1", "Принято «как в (в)» (все строки R1 с accepted)", "Строк правила R1", "Ступеней (роль cand/step): принято", "Ступеней (cand/step)"],
                   [[t["h"], t["cycles"], t["acc_rows"], t["r1_rows"], t["acc_steps"], t["steps"]] for t in tot]))
    ctl = sorted({f"{s['cycle']} h{s['h']} {s['step']} ({s['role']})" for s in d["steps"] if s.get("in_total") and s["decision"] == "принята" and s["role"] not in build.PLAIN})
    L += ["", "Принято по строкам R1: " + ", ".join(f"h{t['h']} — {t['acc_rows']} из {t['r1_rows']}" for t in tot) + ". Принято по ступеням (без контролей и диагностик): "
          + ", ".join(f"h{t['h']} — {t['acc_steps']} из {t['steps']}" for t in tot) + ". Не ступени, но принятые цепочкой и учтённые в (в): " + (", ".join(ctl) or "нет") + ".", ""]
    L += ["## 2. Циклы гибрида C0–C13 по горизонтам", ""]
    rows = [[r["cycle"], r["h"], r["scale"], r["metric"], r["kind"], r["checked"], r["accepted"], f"{r['n_acc']} из {r['n_r1']}", r["f_before"], r["f_after"], r["m17_full"],
             f"{r['reg_n']} / {r['res_n']}", r["verification"], r["note"], r["source"]] for r in build.table_rows(d)]
    L.append(table(["Цикл", "h", "Шкала", "Метрика dev", "Вид", "Что проверялось", "Что принято", "Принято / строк R1", "F dev до", "F dev после", "М17 full (если считался)",
                    "Реестр reg / res (по id цикла)", "Независимая проверка (реестр вердиктов)", "Итог и примечание (слова записанного итога)", "Источник"], rows))
    L += ["", "«F dev до / после»: до — база первой строки правила (в цикле 7 и далее — B0), после — результат принятой ступени. Строки «C1r2» — ревизия цикла 1 для шкалы С без сессий выходного дня, "
          "в счёт не входят. «М17 full» — только там, где full считался (источник — `*_FULL_STATS.csv` и манифест выпуска).", ""]
    L += ["## 3. Причины отказа по ступеням (дословно из записанных решений)", ""]
    sr = [[s["cycle"], s["h"], s["scale"], s["step"], s["role"], s["decision"], _pct(s["adv_pct"]), DASH if s["p_dm"] is None else fmt(s["p_dm"], 3), s["gates"] or DASH,
           s["reason"], s["reason_final"] or DASH, s["source"]] for s in d["steps"]]
    L.append(table(["Цикл", "h", "Шкала", "Ступень", "Роль", "Решение", "Эффект к базе, %", "p DM (dev)", "Ворота а, б, в, г, д, е (1 — выполнено)", "Причина (reason дословно)",
                    "После R1", "Источник"], sr))
    L += ["", "Ворота — по порядку столбцов файла `a, b, c, d, e42, f_ctl` (а — эффект к базе, б — годы, в — бумаги, г — DM, д — зерно 42, е — контроль; пороги — в самих строках причин). "
          "«После R1» — что записано о ступени, прошедшей R1, но не принятой (слова итога цикла или `accepted`/`chain_after` файла).", ""]
    L += ["## 4. Абляция компонент выпуска (T4/ABL, шкала О)", ""]
    ar = [[a["h"], a["variant"], a["off"], f"{a['complexity_before']} → {a['complexity_after']}", f"{a['m17_dev_before']} → {a['m17_dev_after']}",
           f"{a['loss_pct']} / {a['upper90_pct']}", a["pass42"], f"{a['p_holm_full_before']} → {a['p_holm_full_after']}", a["oos_significant"], a["decision"], a["verification"]]
          for a in d["abl"]]
    L.append(table(["h", "Вариант", "Что выключено", "Сложность до → после", "М17 dev до → после", "(42): потеря, % / граница 90 %", "(42) пройден", "p Холма full до → после",
                    "Значимо на 2022–2025", "Решение", "Независимая проверка (реестр)"], ar))
    cnt: dict = {}
    for a in d["abl"]:
        cnt.setdefault((a["h"], a["decision"]), 0)
        cnt[(a["h"], a["decision"])] += 1
    L += ["", "Решения по `ABL.md` разд. 1: " + "; ".join(f"h{h} — {k}: {n}" for (h, k), n in sorted(cnt.items())) + ". Источник — `docs/otchety/gl3v/T4/ABL/ABL_TABLE.csv`.", ""]
    L += ["## 5. Независимая проверка циклов (последняя строка реестра по объекту)", "",
          table(["Цикл", "Статус", "Строк реестра T4: reg / res (по id цикла)"], [[f"C{n}", d["status"][n], f"{d['reg'][n]['reg']} / {d['reg'][n]['res']}"] for n in range(14)]), ""]
    L += [f"## 6. {MARK}", "", "Пометка: C14 — цикл LightGBM h1 (команда T3), C15 — исследование LightGBM h1 и h22; к гибриду не относятся. Они не входят ни в один счёт «принято N из M» раздела 1.", ""]
    L.append(table(["Цикл", "h", "Ступень / кандидат", "Что", "Решение", "Причина (дословно)", "М17 dev ступени", "М17 dev основы", "Эффект, %", "MDE(0,5), %", "Источник", "В итоге гибрида"],
                   [[x["cycle"], x["h"], x["id"], x["what"], x["decision"], x["reason"], x["m17_dev"] or DASH, x["m17_base"] or DASH, x["effect_pct"] or DASH, x["mde"] or DASH, x["source"],
                     x["in_hybrid_total"]] for x in d["c14"] + d["c15"]]))
    return "\n".join(L) + "\n"
