"""Отчёт круга на новой опоре: `STUPENI_K<N>.csv`, `VYBOR_K<N>.csv`, `OTCHET_KRUG_<N>.md` (таблицы не шире 60 знаков). Чистые функции: строки метрик, выбор и справки приходят аргументами.

Разделы: (а) цель / факт / отклонение / статус на НОВОЙ опоре (чтение А; факт — выбранная пара, при отсутствии допущенных — лучшая по dev с пометкой «цель не взята»); (б) то же на СТАРОЙ опоре
(пары из `krug_8/STARAYA_OPORA_DVA_CHTENIYA.csv`, без пересчёта); (в) чтение Б рядом; (г) строки «рядом»: опора + 0,25 поправки, опора без деревьев, HAR-J K14; (д) попытки; (е) dev кандидатов.
Метка времени в файлы не пишется (`--check` сверяет побайтно).
"""
from __future__ import annotations

import csv
from pathlib import Path

from . import st26_metrika as MK, st30_pravilo as R
from .otchet_tablicy import num, to_csv

WIDTH = 60
LABEL = {"vybor": "выбор", "u25": "опора+0,25 попр.", "0": "опора без дер.", "12": "деревья бумаги", "v100": "общие деревья"}
OLD_FINAL = ("П1", "П2", "П3", "П4")  # версия X-025 (h1, h5, h22) и T19u25 · T2a (h22) в файле старой опоры
NOTES = {8: "На h22 ступеней T25ku25 и T25kpu25 нет: ячейки IRAO и MTSS якоря 2017 не построены (`krug_8/ZHURNAL_L3.md`); T12_25x12 на h22 тоже нет.",
         9: "Справка «опора k / g / m без дер.» — в форме exp (у ступеней без деревьев формы G0 нет; числа G0 и exp совпадают). «Деревья бумаги» и «опора+0,25 попр.» — той же группы (опора·связь), что и выбор.",
         10: "Строки «опора … без дер.» — в лучшей по dev форме своей ступени (форма — в разделе (е)); исправление пересборкой 07.12.2026: прежде для всех опор стояла форма выбора. Прочие строки — в форме выбора.",
         11: "Строки «опора … без дер.» и пары на `st` — в лучшей по dev паре (доля, форма) своей ступени-вида (форма — по dev, не по full)."}
STUPENI_HEAD = ["stupen", "forma", "h", "rol", "gruppa", "konstr", "M17_dev", "M17_full_A", "M17_full_B", "M17_2019", "n_A", "n_B", "dopusk", "prichina_otkaza"]
VYBOR_HEAD = ["h", "status", "stupen", "forma", "gruppa", "M17_dev", "dev_k_K14", "M17_full_A", "M17_full_B", "M17_2019"]


def fmt(x, nd: int = 4) -> str:
    return num(float(x), nd)


def goal_rows(h: int, fa: float, t19: float, goals: dict) -> list:
    """[(окно, цель, факт, отклонение %, статус)] по целям горизонта: full, дополнительная full+ (h5, h22), 2019 — факт в чтении А."""
    out = [("full", goals[("full", h)], fa)]
    if ("full_plus", h) in goals:
        out.append(("full+", goals[("full_plus", h)], fa))
    out.append(("2019", goals[("test2019", h)], t19))
    return [(w, g, v, MK.deviation(v, g), "взята" if R.le(v, g) else "нет") for w, g, v in out]


def table(head: list, rows: list) -> str:
    """Таблица markdown; строка шире `WIDTH` — ValueError (правило листа)."""
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
    if any(len(x) > WIDTH for x in lines):
        raise ValueError("таблица шире 60 знаков: " + max(lines, key=len))
    return "\n".join(lines)


def new_support(chosen: dict, goals: dict, dev_k14: dict) -> tuple:
    """(строки таблицы (а), строки-пояснения «h: пара — статус; dev к K14»)."""
    rows, who = [], []
    for h in sorted(chosen):
        c = chosen[h]
        if c["row"] is None:
            who.append(f"h{h}: пары нет")
            continue
        r = c["row"]
        who.append(f"h{h}: {r['stupen']} · {r['forma']} — {c['status']} (dev к K14: {fmt(r['dev'] / dev_k14[h], 3)})")
        rows += [[str(h), w, fmt(g, 3), fmt(v), fmt(d, 1), s] for w, g, v, d, s in goal_rows(h, R.full_of(r), r["t19"], goals)]
    return rows, who


def old_support(path: Path) -> tuple:
    """(строки таблицы (б), строки таблицы (в) для пар версии, легенда) из `STARAYA_OPORA_DVA_CHTENIYA.csv`; числа не пересчитываются."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["kod"] in OLD_FINAL]
    b = [[r["kod"], r["okno"], fmt(float(r["cel"]), 3), fmt(float(r["A"])), fmt(float(r["otkl_A_pct"]), 1), r["status"]] for r in rows]
    v = [[r["kod"], fmt(float(r["A"])), fmt(float(r["B"])), ""] for r in rows if r["okno"] == "full"]
    for r in rows:
        if r["okno"] == "2019":
            next(x for x in v if x[0] == r["kod"])[3] = fmt(float(r["A"]))
    legend = sorted({f"{r['kod']} = h{r['h']} {r['stupen']} · {r['forma']}" for r in rows})
    return b, v, legend


def near_mode(krug: int) -> tuple:
    """(wide, best_form) раздела «рядом»: справки всех опор — с круга 9; справка «опора без деревьев» в лучшей по dev форме своей ступени — с круга 10 (в круге 10 до исправления стояла форма выбора)."""
    return krug >= 9, krug >= 10


def best_dev_rows(rows: list) -> dict:
    """{ступень: строка с наименьшим dev} среди строк `rows` (ничья — по имени формы); строки одного горизонта."""
    out: dict = {}
    for r in sorted(rows, key=lambda x: (x["dev"], x["forma"])):
        out.setdefault(r["stupen"], r)
    return out


def wide_rows(rows: list, h: int, form: str, chosen_group: str, best_form: bool = False) -> list:
    """Строки «рядом» кругов ≥ 9: справка «опора без деревьев» КАЖДОЙ опоры и пары группы `st` (старая опора честно) в форме выбора. Справка — в форме выбора (у G0 — `exp`: числа те же, формы G0 у
    ступеней без деревьев нет); при `best_form` (круги ≥ 10) — в лучшей по dev форме своей ступени (форма — в разделе (е))."""
    out = []
    best = best_dev_rows([r for r in rows if r["h"] == h and r["rol"] == "spravka"]) if best_form else {}
    for r in sorted(rows, key=lambda x: (x["gruppa"], x["konstr"])):
        if r["h"] != h or r["rol"] == "vybor":
            continue
        if r["rol"] == "spravka":
            label, f = f"опора {r['gruppa']} без дер.", "exp" if form == "G0" else form
            ok = best[r["stupen"]] is r if best_form else r["forma"] == f
        elif r["gruppa"] == "st" and r["gruppa"] != chosen_group:
            label, ok = f"st: {LABEL.get(r['konstr'], r['konstr'])}", r["forma"] == form
        else:
            continue
        if ok:
            out.append([str(h), label, fmt(R.full_of(r)), fmt(r["t19"]), fmt(r["dev"])])
    return out


def near_rows(rows: list, chosen: dict, harj: dict, goals: dict, stage_hs: dict, wide: bool = False, best_form: bool = False) -> list:
    """Строки (г): на каждом h — выбор, затем «рядом» и справки той же группы в форме выбора (ступень пакета определена на h, а ячеек нет — «нет ячеек»; на h её нет по построению — строки нет;
    конструкция выбора не повторяется), затем HAR-J K14 и его отдельный прогон 2019. `stage_hs` — {ступень: горизонты пакета}. `wide` (круги ≥ 9): справки всех опор и группа `st` — `wide_rows`."""
    out, kinds = [], sorted({r["konstr"] for r in rows if r["rol"] != "vybor" and not (wide and r["rol"] == "spravka")})
    for h in sorted(chosen):
        c = chosen[h]
        if c["row"] is None:
            continue
        s = c["row"]
        out.append([str(h), LABEL["vybor"], fmt(R.full_of(s)), fmt(s["t19"]), fmt(s["dev"])])
        for k in kinds:
            stages = {r["stupen"] for r in rows if r["konstr"] == k and r["gruppa"] == s["gruppa"]}
            m = [r for r in rows if r["h"] == h and r["konstr"] == k and r["gruppa"] == s["gruppa"] and r["forma"] == s["forma"]]
            if k == s["konstr"] or not stages or (not m and not any(h in stage_hs[x] for x in stages)):
                continue
            out.append([str(h), LABEL.get(k, k), fmt(R.full_of(m[0])), fmt(m[0]["t19"]), fmt(m[0]["dev"])] if m else [str(h), LABEL.get(k, k), "нет ячеек", "", ""])
        if wide:
            out += wide_rows(rows, h, s["forma"], s["gruppa"], best_form)
        k14 = harj[h]
        out.append([str(h), "HAR-J K14", fmt(k14["full_a"]), fmt(k14["t19"]), fmt(k14["dev"])])
        out.append([str(h), "K14, 2019 отдельно", "", fmt(goals[("harj_2019_otdelno", h)]), ""])
    return out


def near_k(krug: int, rows: list, chosen: dict, harj: dict, goals: dict, stage_hs: dict) -> list:
    """Строки раздела (г) круга: круг 11 — `st36_report.near_rows`, прежние — `near_rows` в режиме `near_mode`."""
    if krug >= 11:
        from . import st36_report
        return st36_report.near_rows(rows, chosen, harj, goals)
    return near_rows(rows, chosen, harj, goals, stage_hs, *near_mode(krug))


def umolch_text(text: str) -> str:
    """Текст файла `krug_N/UMOLCHANIYA.md` как есть (без пустых краёв); строка таблицы шире `WIDTH` знаков — ValueError (до записи)."""
    wide = [ln for ln in text.splitlines() if ln.lstrip().startswith("|") and len(ln) > WIDTH]
    if wide:
        raise ValueError("UMOLCHANIYA.md: таблица шире 60 знаков: " + wide[0])
    return text.strip()


def umolch_of(path: Path):
    """Текст файла умолчаний круга или None, если файла нет (блок (ж) тогда в отчёт не входит)."""
    return path.read_text(encoding="utf-8") if path.exists() else None


def build(krug: int, rows: list, chosen: dict, harj: dict, goals: dict, cnt: dict, old_csv: Path, dev_k14: dict, stage_hs: dict, umolch=None) -> dict:
    """{имя файла: текст}: `rows` — метрики всех кандидатов и форм (с полями dop, why — `st30_pravilo.mark`); `chosen` — `st30_pravilo.choose`; `cnt` — `otchet_popytki.counts`;
    `stage_hs` — {ступень: горизонты пакета}; `umolch` — текст `krug_N/UMOLCHANIYA.md` (None — блока (ж) нет)."""
    stup = to_csv(STUPENI_HEAD, [[r["stupen"], r["forma"], r["h"], r["rol"], r["gruppa"], r["konstr"], num(r["dev"], 6), num(r["full_a"], 6), num(r["full_b"], 6), num(r["t19"], 6),
                                  r["n_a"], r["n_b"], "да" if r["dop"] else "нет", r["why"]] for r in rows])
    ch = [(h, chosen[h]) for h in sorted(chosen) if chosen[h]["row"]]
    vyb = to_csv(VYBOR_HEAD, [[h, c["status"], c["row"]["stupen"], c["row"]["forma"], c["row"]["gruppa"], num(c["row"]["dev"], 6), num(c["row"]["dev"] / dev_k14[h], 4),
                               num(c["row"]["full_a"], 6), num(c["row"]["full_b"], 6), num(c["row"]["t19"], 6)] for h, c in ch])
    a_rows, who = new_support(chosen, goals, dev_k14)
    b_rows, v_old, legend = old_support(old_csv)
    v_new = [[f"h{h} нов.", fmt(c["row"]["full_a"]), fmt(c["row"]["full_b"]), fmt(c["row"]["t19"])] for h, c in ch]
    best_dev = {}
    for r in rows:
        k = (r["stupen"], r["h"])
        if k not in best_dev or r["dev"] < best_dev[k]["dev"]:
            best_dev[k] = r
    e_rows = [[r["stupen"], str(h), r["forma"], fmt(r["dev"])] for (_, h), r in sorted(best_dev.items(), key=lambda kv: (kv[0][1], kv[0][0]))]
    e_rows += [["HAR-J K14", str(h), "exp", fmt(dev_k14[h])] for h in sorted(dev_k14)]
    d = cnt
    parts = [
        f"# Круг {krug} XGBoost по тикерам на новой опоре: отчёт\n\nСтатус: разработка и тест 2019–2025 по правилу карточки круга {krug}; числа full и 2019 — потолок: отбор по dev, "
        f"но попыток {d['popytki']} нарастающим итогом, поправка на их число не применена. Чтение А — год даты прогноза (с концом декабря 2025), Б — прежнее.",
        "## (а) Новая опора, чтение А: цель / факт / отклонение\n\n" + "\n".join(who) + "\n\n" + table(["h", "окно", "цель", "факт", "откл,%", "статус"], a_rows),
        "## (б) Старая опора, чтение А (без пересчёта)\n\n```\n" + "\n".join(legend) + "\n```\n\n" + table(["пара", "окно", "цель", "факт", "откл,%", "статус"], b_rows),
        "## (в) Чтение Б рядом (для тех же пар)\n\n" + table(["пара", "full А", "full Б", "2019"], v_new + v_old),
        "## (г) Рядом\n\n" + NOTES.get(krug, "") + "\n\n" + table(["h", "строка", "full А", "2019", "dev"], near_k(krug, rows, chosen, harj, goals, stage_hs)),
        f"## (д) Попытки\n\nПопыток нарастающим итогом: {d['popytki']}; повторных просмотров: {d['povtory']}; запусков открытия: {d['zapuski']}.",
        "## (е) dev кандидатов (лучшая форма ступени)\n\n" + table(["ступень", "h", "форма", "dev"], e_rows)]
    if krug >= 11:  # круг 11: (ж) по шести опорам, умолчания — (з); раздел «рядом» (г) — круга 11 (`st36_report`)
        from . import st36_report
        parts.append(st36_report.six_section(rows, chosen, goals, dev_k14))
    if umolch is not None:
        parts.append(f"## ({'з' if krug >= 11 else 'ж'}) Умолчания, принятые без владельца\n\n" + umolch_text(umolch))
    text = "\n\n".join(parts) + "\n"
    return {f"STUPENI_K{krug}.csv": stup, f"VYBOR_K{krug}.csv": vyb, f"OTCHET_KRUG_{krug}.md": text}
