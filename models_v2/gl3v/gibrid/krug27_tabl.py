"""Таблицы, реестры и отчёт К30."""
from __future__ import annotations

from .krug1 import CELI, GOR
from .krug24_otchet import records, save_frame
from .krug27_vybor import DOC


def report(measures, significance, decision):
    supplied = measures.set_index(["h", "period"])["m17"]
    choices = decision["periods"]
    rules = {"unit": "без коррекции", "r": "Р, общий множитель",
             "b": "Б, по бумаге", "h": "Х, режим ранга"}
    lines = ["# Круг 27 — перенос калибровки с ранних рядов", "",
             f"Выбор 2016 для full — {rules[choices['full']['rule']]}.",
             f"Выбор на валидации 2018 — {rules[choices['T2019']['rule']]}.",
             "Оба правила зафиксированы до открытия оценки.", "", "```",
             "Срез                   h1         h5         h22"]
    for period in ("full", "T2019", "full_bez2022", "po_03_02_2026"):
        values = "  ".join(f"{supplied[h, period]:.8f}" for h in GOR)
        lines.append(f"{period:<20} {values}")
    lines += ["```", "", "Г27 против HAR-J, двусторонний DM–NW.", "", "```",
              "h     full       Холм 3     Холм 9     без 2022"]
    for h in GOR:
        matched = significance[significance["h"] == h]
        full = matched[matched["period"] == "full"].iloc[0]
        ex = matched[matched["period"] == "full_bez2022"].iloc[0]
        lines.append(f"{h:<5} {full.p2:.3g}    {full.p2_holm3:.3g}    {full.p2_holm9:.3g}    {ex.p2:.3g}")
    lines += ["```", "", "Семейство предложено после просмотра full.",
              "Для T2019 доступна часть 2015–2017 и валидация HAR-J.",
              "Полных рядов 2014–2017 и независимого пула 2018 нет.",
              "Числа выбора и число строк по горизонтам — VALIDACIYA.csv.", ""]
    return "\n".join(lines)


def persist(measures, significance, decision, check):
    measures = measures.assign(cel=[CELI.get((p, h)) for h, p in zip(measures["h"], measures["period"])])
    measures["ot_celi"] = measures["m17"] - measures["cel"]
    trials, openings = records(measures)
    trials = trials.assign(krug=27, kartochka="K30",
                           pometka="семейство после просмотра full; выбор на 2016/2018")
    openings = openings.assign(krug=27)
    for name, frame in {"REZ": measures, "ZNACH": significance,
                        "POPYTKI_k27": trials, "OTKRYTIYA_k27": openings}.items():
        save_frame(frame, DOC / f"{name}.csv", check)
    doc = DOC / "OTCHET.md"
    content = report(measures, significance, decision)
    if check:
        assert doc.read_text() == content
    else:
        doc.write_text(content)
    print(content)
    print(f"К30: попыток {len(trials)}, открытий {len(openings)}.")
