"""Таблицы, реестры и отчёт К32."""
from __future__ import annotations

import pandas as pd

from .krug1 import CELI, GOR
from .krug24_otchet import records, save_frame
from .krug29_vybor import DOC, RULES


def report(measures, significance, decision):
    supplied = measures.set_index(["h", "period"])["m17"]
    choices = decision["periods"]
    rules = {"unit": "без слагаемого", "vr": "Вр", "vo": "Во", "gr": "Гр"}
    validation = pd.read_csv(DOC / "VALIDACIYA.csv")
    lines = ["# Круг 29 — ожидаемая цена валютного хвоста", ""]
    for period in ("full", "T2019"):
        rule = choices[period]["rule"]
        estimate = " / ".join(f"{p['A']:.7g}" for p in choices[period]["parameters"].values())
        lines += [f"Выбор для {period} — {rules[rule]}.",
                  f"Фиксированные A по h1, h5, h22 — {estimate}."]
    lines += ["", "Причины нулевых оценок на этапе выбора.", ""]
    for r in validation[validation.rule.ne("unit") & validation.A.eq(0)].itertuples():
        reason = "меньше 170 строк" if r.tail_rows < 170 else "остаток неположителен"
        lines.append(f"- {r.period}, h{r.h}, {rules[r.rule]} — {r.tail_rows} строк, {reason}.")
    lines += ["", "Суммы М17 для выбора, только на 2016 и 2018.", "", "```",
              "Срез         F           Вр          Во          Гр"]
    for period in ("full", "T2019"):
        sums = choices[period]["sums_m17"]
        lines.append(f"{period:<11} " + "  ".join(f"{sums[k]:.7g}" for k in RULES))
    lines += ["```", "", "Оценка единственного выбранного варианта.", "", "```",
              "Срез                   h1         h5         h22"]
    for period in ("full", "T2019", "full_bez2022", "po_03_02_2026"):
        values = "  ".join(f"{supplied[h, period]:.8f}" for h in GOR)
        lines.append(f"{period:<20} {values}")
    lines += ["```", "", "Г29 против HAR-J, двусторонний DM–NW.", "", "```",
              "h     full       Холм 3     Холм 9     без 2022"]
    for h in GOR:
        matched = significance[significance["h"] == h]
        full = matched[matched["period"] == "full"].iloc[0]
        ex = matched[matched["period"] == "full_bez2022"].iloc[0]
        lines.append(f"{h:<5} {full.p2:.3g}    {full.p2_holm3:.3g}    {full.p2_holm9:.3g}    {ex.p2:.3g}")
    lines += ["```", "", "Семейство предложено после просмотра full и теста 2019.",
              "Для T2019 доступна часть 2015–2017 и валидация HAR-J.",
              "Полных рядов 2014–2017 и независимого пула 2018 нет.",
              "Числа выбора и число строк по горизонтам — VALIDACIYA.csv.", ""]
    return "\n".join(lines)


def persist(measures, significance, decision, check):
    measures = measures.assign(cel=[CELI.get((p, h)) for h, p in zip(measures["h"], measures["period"])])
    measures["ot_celi"] = measures["m17"] - measures["cel"]
    trials, openings = records(measures)
    trials = trials.assign(krug=29, kartochka="K32",
                           pometka="семейство после просмотра full и T2019; выбор на 2016/2018")
    openings = openings.assign(krug=29)
    for name, frame in {"REZ": measures, "ZNACH": significance,
                        "POPYTKI_k29": trials, "OTKRYTIYA_k29": openings}.items():
        save_frame(frame, DOC / f"{name}.csv", check)
    doc = DOC / "OTCHET.md"
    content = report(measures, significance, decision)
    if check:
        assert doc.read_text() == content
    else:
        doc.write_text(content)
    print(content)
    print(f"К32: попыток {len(trials)}, открытий {len(openings)}.")
