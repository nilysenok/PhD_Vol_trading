"""Отчёт, реестры и сверка чисел К29."""
from __future__ import annotations

from . import krug24 as shared
from .krug1 import GOR
from .krug24_otchet import records, rows_for, save_frame
from .krug26_istochniki import DOC


def report(score, significance, decisions, winner):
    lines = ["# Круг 26 — внешний валютный и глобальный риск", "",
             f"Цепочка Г26 использует {winner}. {shared.NOTES.capitalize()}.", "",
             "```", "Срез                  h1         h5         h22"]
    for period in shared.PERIODS:
        values = "  ".join(f"{score[h, period, 'G26']:.8f}" for h in GOR)
        lines.append(f"{period:<20} {values}")
    lines += ["```", "", "Изменение М17 на full к Г22.", "", "```",
              "Слой                 h1         h5         h22"]
    for r in decisions.itertuples():
        values = "  ".join(f"{score[h, 'full', r.layer] - score[h, 'full', 'G22']:+.7f}" for h in GOR)
        lines.append(f"{r.layer:<20} {values}")
    lines += ["```", "", "Решения по У-15.", ""]
    for r in decisions.itertuples():
        bad = f"full {r.bad_full or '—'}, T2019 {r.bad_test or '—'}, контроль {r.bad_control or '—'}"
        lines.append(f"- {r.layer} — {'принят' if r.accepted else 'отклонён'} ({bad}).")
    lines += ["", "Г26 против HAR-J, двусторонний DM–NW.", "", "```",
              "h     full       Холм 3     Холм 9     без 2022"]
    for h in GOR:
        matched = significance[(significance["h"] == h) & (significance["pravilo"] == "G26")]
        full = matched[matched["period"] == "full"].iloc[0]
        ex = matched[matched["period"] == "full_bez2022"].iloc[0]
        lines.append(f"{h:<5} {full.p2:.3g}    {full.p2_holm3:.3g}    {full.p2_holm9:.3g}    {ex.p2:.3g}")
    lines += ["```", "",
              "Протокол T2019 с обучением на 2014–2017 и валидацией 2018 этими рядами",
              "не подтверждается. Риск отбора по исходу в LightGBM h22 сохраняется.",
              "Манифест исходных выгрузок и нормализованных рядов — SOURCES.json.", ""]
    return "\n".join(lines)


def persist_tables(score, significance, decisions, winner, check):
    measures = rows_for(score)
    trials, openings = records(measures)
    trials = trials.assign(krug=26, kartochka="K29")
    openings = openings.assign(krug=26)
    tables = {"REZ": measures, "ZNACH": significance, "SLOI": decisions,
              "POPYTKI_k26": trials, "OTKRYTIYA_k26": openings}
    for name, frame in tables.items():
        save_frame(frame, DOC / f"{name}.csv", check)
    doc = DOC / "OTCHET.md"
    content = report(score, significance, decisions, winner)
    if check:
        assert doc.read_text() == content
    else:
        doc.write_text(content)
    print(content)
    print(f"К29: попыток {len(trials)}, открытий {len(openings)}.")
