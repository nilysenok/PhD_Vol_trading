"""Запись и сверка артефактов круга 24."""
from __future__ import annotations

import argparse
from io import StringIO

import pandas as pd

from . import krug24 as k, metr
from .krug1 import CELI


def rows_for(score):
    rows = []
    for (h, period, variant), value in score.items():
        goal = CELI.get((period, h))
        rows.append(dict(h=h, period=period, pravilo=variant, m17=value, cel=goal,
                         ot_celi=value - goal if goal is not None else None,
                         ot_g22=value - score[h, period, k.BASELINE]))
    return pd.DataFrame(rows)


def records(scores):
    sp = scores[scores["pravilo"] != k.BASELINE]
    pop = pd.DataFrame(dict(nomer=range(1, len(sp) + 1), krug=24, kartochka="K27",
                            pravilo=sp["pravilo"], gorizont=sp["h"],
                            period=sp["period"], m17=sp["m17"], pometka=k.NOTES))
    selected = pop[pop["period"].isin(["full", "T2019"])].reset_index(drop=True)
    opened = selected[["krug", "pravilo", "period", "gorizont"]].copy()
    opened.insert(0, "nomer", opened.index + 1)
    opened.insert(3, "vid", selected["pravilo"].str.endswith("_k").map(
        {True: "контроль", False: "основное"}))
    for period in ("full", "T2019"):
        mask = opened["period"].eq(period)
        opened[f"nakop_pary_{period}"] = (mask & ~opened.duplicated(["pravilo", "period"])).cumsum()
        opened[f"nakop_chisla_{period}"] = mask.cumsum()
    ordered = ["nomer", "krug", "pravilo", "vid", "period", "gorizont",
               "nakop_pary_full", "nakop_pary_T2019", "nakop_chisla_full", "nakop_chisla_T2019"]
    return pop, opened[ordered]


def report(score, significance, decisions, winner):
    lines = ["# Круг 24 — синхронное и локальное движение", "",
             f"Цепочка Г24 использует {winner}. {k.NOTES.capitalize()}.",
             "Таблица Г24 по горизонтам (М17, ниже лучше).", "",
             "```", "Срез                  h1         h5         h22"]
    for period in k.PERIODS:
        values = "  ".join(f"{score[h, period, k.FINAL]:.8f}" for h in k.GOR)
        lines.append(f"{period:<20} {values}")
    lines += ["```", "", "Изменение М17 на full к Г22.", "", "```",
              "Слой                 h1         h5         h22"]
    for r in decisions.itertuples():
        values = "  ".join(
            f"{score[h, 'full', r.layer] - score[h, 'full', 'G22']:+.7f}" for h in k.GOR)
        lines.append(f"{r.layer:<20} {values}")
    lines += ["```", "", "Решения по У-15.", ""]
    for r in decisions.itertuples():
        bad = f"full {r.bad_full or '—'}, T2019 {r.bad_test or '—'}, контроль {r.bad_control or '—'}"
        lines.append(f"- {r.layer} — {'принят' if r.accepted else 'отклонён'} ({bad}).")
    lines += ["", "Г24 против HAR-J, двусторонний DM–NW.", "", "```",
              "h     full       Холм 3     Холм 9     без 2022"]
    for h in k.GOR:
        matched = significance[(significance["h"] == h) & (significance["pravilo"] == k.FINAL)]
        full = matched[matched["period"] == "full"].iloc[0]
        ex = matched[matched["period"] == "full_bez2022"].iloc[0]
        lines.append(f"{h:<5} {full.p2:.3g}    {full.p2_holm3:.3g}    {full.p2_holm9:.3g}    {ex.p2:.3g}")
    lines += ["```", "", (
        "Холодный старт калибратора на T2019 использует только зрелые строки "
        "отдельной предоставленной ленты. Протокол с 2014–2017 и 2018 этими "
        "рядами не подтверждается."), ""]
    return "\n".join(lines)


def save_frame(frame, path, check):
    if path.suffix == ".parquet":
        if check:
            pd.testing.assert_frame_equal(pd.read_parquet(path), frame)
        else:
            frame.to_parquet(path, index=False)
    elif check:
        pd.testing.assert_frame_equal(pd.read_csv(path, keep_default_na=False).astype(str),
                                      pd.read_csv(StringIO(frame.to_csv(index=False)),
                                                  keep_default_na=False).astype(str))
    else:
        frame.to_csv(path, index=False)


def save(scored, score, significance, decisions, winner, check):
    if not check:
        k.OUTPUT.mkdir(parents=True, exist_ok=True)
        k.DOC.mkdir(parents=True, exist_ok=True)
    measures = rows_for(score)
    trials, openings = records(measures)
    tables = {"REZ": measures, "ZNACH": significance, "SLOI": decisions,
              "POPYTKI_k24": trials, "OTKRYTIYA_k24": openings}
    for name, frame in tables.items():
        save_frame(frame, k.DOC / f"{name}.csv", check)
    for (h, period), p in scored.items():
        if period == "full_bez2022":
            continue
        for variant in k.VARIANTS + (k.FINAL,):
            df = p[k.KEY + ["tp", "rv"]].assign(f=p[variant],
                                               loss=metr.qlike(p[variant], p["rv"]))
            save_frame(df, k.OUTPUT / f"{variant}_{period}_h{h}.parquet", check)
    doc = k.DOC / "OTCHET.md"
    content = report(score, significance, decisions, winner)
    if check:
        assert doc.read_text() == content
    else:
        doc.write_text(content)
    print(content)
    print(f"К24: попыток {len(trials)}, открытий {len(openings)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    scored = k.prepare_inputs(args.check)
    save(scored, *k.summarize(scored), args.check)
    return 0
