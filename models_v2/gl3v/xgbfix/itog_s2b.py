"""Раздел 2, дополнения круга 2 (лист spec): калибровка уравнена, особенности исходного ряда, окна против HAR-J, отбор и окна,
расхождение с целевым документом. Числа — из csv листа spec (и RAZL_SHAG1 листа razl); формулировки по числам — в itog_text."""
from __future__ import annotations

from . import itog_text as T
from .itog_base import Data, dec, md_table, pct, pval
from .itog_s0 import HS

S6P, S6R, S6K = "spec/S6_KAL_PARA.csv", "spec/S6_KAL_RYADY.csv", "spec/S6_KAL_PRAVILO.csv"
UT, OT, CELI, S7, SH1 = "spec/S_UTECHKI.csv", "spec/S_OTBOR.csv", "spec/S_CELI.csv", "spec/S7_BEZ2022.csv", "razl/RAZL_SHAG1.csv"
RAW = "cur_vs_orig_raw"
CMPS = ((RAW, "текущая (своя КЛ) против исходной без КЛ"), ("cur_vs_orig_kl1", "текущая против исходной + КЛ1"),
        ("cur_vs_orig_rule", "текущая против исходной + КЛ по правилу (24)"), ("curraw_vs_origraw", "текущая без КЛ против исходной без КЛ"))
EQUAL = ("cur_vs_orig_kl1", "cur_vs_orig_rule")
WS7 = (("full", "full (основное)"), ("без 2022", "без 2022 (ряд с дырой)"), ("2022-2025", "2022–2025"), ("2023-2025", "2023–2025"))
SPEC_NAME = {"orig": "исходная (печатный ряд)", "cur": "текущая"}


def para(D: Data, cmp_id: str, h: int):
    return D.one(S6P, cmp_id=cmp_id, h=h, window="full")


def equal_row(D: Data, h: int):
    """Сравнение с одной КЛ у обеих (same_kl = «да»): сначала КЛ1 у обеих, затем КЛ по правилу (у h22 обе без КЛ)."""
    for cid in EQUAL:
        r = D.find(S6P, cmp_id=cid, h=h, window="full")
        if r and r[0].get("same_kl") == "да":
            return r[0]
    D.gap(S6P, f"нет сравнения с одной КЛ у обеих, h={h}")
    return None


def equal_cell(D: Data, h: int) -> str:
    r, raw = equal_row(D, h), para(D, RAW, h)
    rel, base, ph = D.num(r, "rel_pct"), D.num(raw, "rel_pct"), D.num(r, "p_holm")
    if None in (rel, base, ph):
        return f"h{h}: нет числа"
    return (f"h{h} {pct(rel, 2, True)} ({r['a_kl']} у обеих; {T.remain_phrase(rel, base)}; p Холма (m = {len(HS)}) {pval(ph)} — семейство «{family_label(r)}», {T.p_mark(ph)})")


def family_label(r) -> str:
    """Название семейства сравнения (cmp_id строки `S6_KAL_PARA.csv`), по трём горизонтам которого считается p Холма (m = 3)."""
    return dict(CMPS)[r["cmp_id"]]


def equal_line(D: Data) -> str:
    fam = {h: equal_row(D, h)["cmp_id"] for h in HS if equal_row(D, h)}
    note = ""
    if len(set(fam.values())) > 1:  # семейства различаются по горизонтам — сказать явно, p из разных семейств не сопоставляются между горизонтами
        by = {c: [f"h{h}" for h in HS if fam.get(h) == c] for c in dict.fromkeys(fam.values())}
        note = " Семейство, из которого взято p Холма, у горизонтов разное: " + "; ".join(f"{', '.join(v)} — «{dict(CMPS)[c]}»" for c, v in by.items()) + "."
    return ("исходная против текущей при одинаковой калибровке (разница М17 текущей к исходной, full; отрицательная — текущая лучше): "
            + "; ".join(equal_cell(D, h) for h in HS) + "." + note)


def neutral_line(D: Data) -> str:
    parts = []
    for h in HS:
        r = equal_row(D, h)
        rel, ph = D.num(r, "rel_pct"), D.num(r, "p_holm")
        if None not in (rel, ph):
            parts.append(f"h{h} {pct(rel, 2, True)} (различие {T.diff_word(ph)}, p Холма {T.p_mark(ph)})")
    both = [D.num(D.one(S6P, cmp_id="curraw_vs_origraw", h=h, window="full"), "rel_pct") for h in HS]
    raw = ", ".join(f"h{h} {pct(x, 2, True)}" for h, x in zip(HS, both) if x is not None)
    return (f"При одинаковой калибровке разница М17 текущей к исходной: {'; '.join(parts)}. Без калибровки у обеих: {raw}. "
            "Поправка Холма — по трём горизонтам внутри вида сравнения; решений по строке нет.")


def calib_table(D: Data) -> list[str]:
    head = ["h", "сравнение", "КЛ (тек. / исх.)", "строк общих", "М17 тек.", "М17 исх.", "разница, %", "DM (HLN)", "p (тек. лучше)", "p двуст.",
            "p Холма (m = 3)", "что остаётся от разницы без КЛ"]
    rows = []
    for h in HS:
        base = D.num(para(D, RAW, h), "rel_pct")
        for cid, label in CMPS:
            r = para(D, cid, h)
            x = D.num(r, "rel_pct")
            rest = "—" if cid == RAW or x is None or base is None else T.remain_phrase(x, base)
            rows.append([f"h{h}", label, f"{r['a_kl']} / {r['b_kl']}" if r else "?", D.i(r, "n_rows"), D.d(r, "m17_a"), D.d(r, "m17_b"), D.pc(r, "rel_pct", 2, True),
                         D.d(r, "dm_hln", 3), D.p(r, "p_one"), D.p(r, "p_two"), D.p(r, "p_holm"), rest])
    return md_table(head, rows)


def series_table(D: Data) -> list[str]:
    head = ["h", "ряд", "КЛ", "D1 full", "М17 full", "М17 2019", "М17 2022–2025"]
    rows = [[f"h{r['h']}", r["label"], r["kl"], D.d(r, "D1_full"), D.d(r, "M17_full"), D.d(r, "M17_2019"), D.d(r, "M17_2022_2025")] for r in D.table(S6R)]
    return md_table(head, rows)


def rule_line(D: Data) -> str:
    parts = []
    for h in HS:
        rows = D.find(S6K, h=h)
        acc = sum(r["accepted"] == "да" for r in rows)
        kl = D.txt(D.one(S6R, h=h, row_id="orig_rule"), "kl")
        chosen = any(r["selected"] == "да" for r in rows)
        parts.append(f"h{h}: {kl} (принято вариантов {acc} из {len(rows)}" + ("" if chosen else "; калибровка не принята") + ")")
    return "КЛ по правилу (24), выбранная на самом ряду исходной по строгому dev: " + "; ".join(parts) + "."


def leaks_block(D: Data) -> list[str]:
    rows = [[r["id"], r["fact"], r["source"], r["verified"], r["direction"]] for r in D.table(UT)]
    out = md_table(["№", "факт", "источник (путь:строка)", "проверено проектом", "направление влияния на измеренное качество исходного ряда"], rows)
    r = D.one(SH1, **{"ступень": "X1a"})
    x = D.num(r, "изменение к базе, % (отрицательное — потеря снижается)")
    if x is not None:
        out += ["", f"Число dev (h5, D1 dev; `razl/RAZL_SHAG1.csv`): шаг {D.txt(r, 'база сравнения')} → X1a (внешние признаки без заглядывания вперёд) "
                f"{pct(x, 2, True)}: потеря {'растёт' if x > 0 else 'снижается'}; на full не измерялось."]
    return out


def selection_block(D: Data) -> list[str]:
    return [f"- {r['id']}: {r['fact']} ({r['source']}; проверено: {r['verified']})." for r in D.table(OT) if r["id"] != "O5"] + [
        "- Гиперпараметры исходной подобраны по 2018 году (U4 выше); окон, лежащих целиком вне отбора, нет."]


def target_gap_block(D: Data) -> list[str]:
    head = ["ряд", "h", "цель документа", "расчёт full", "p двуст.", "разрыв, п. п.", "расчёт без 2022", "p двуст. без 2022", "расчёт 2022–2025"]
    rows = [[SPEC_NAME.get(r["spec"], r["spec"]), f"h{r['h']}", D.pc(r, "target_pct", 1, True), D.pc(r, "full_rel_pct", 2, True), D.p(r, "full_p_two"),
             D.d(r, "gap_full_pp", 2), D.pc(r, "no2022_rel_pct", 2, True), D.p(r, "no2022_p_two"), D.pc(r, "w2022_2025_rel_pct", 2, True)] for r in D.table(CELI)]
    first = D.table(CELI)[:1]
    out = [f"Цель — число документа «Бустинги против HAR-J» (`{D.txt(first[0], 'target_source') if first else '?'}`); расчёт — М17 против точной HAR-J R14 "
           "на общих строках, разрыв = расчёт минус цель, п. п.", ""] + md_table(head, rows)
    if first:
        out += ["", f"Цитата документа (`{D.txt(first[0], 'claim_source')}`): «{D.txt(first[0], 'claim')}»", ""]
    for r in D.find(CELI, spec="cur"):
        t, x, y = D.num(r, "target_pct"), D.num(r, "full_rel_pct"), D.num(r, "no2022_rel_pct")
        if None not in (t, x, y):
            out.append(f"- h{r['h']}: цель документа {pct(t, 1, True)}, расчёт текущей {pct(x, 2, True)} (от цели к расчёту {T.sign_keep(t, x)}); без 2022 {pct(y, 2, True)}.")
    return out


def harj_windows_s7(D: Data) -> list[str]:
    head = ["ряд", "h", "база", "окно", "строк", "М17 XGBoost", "М17 HAR-J", "разница, %", "DM (HLN)", "p одност. (XGBoost лучше)", "p двуст.", "p Холма (m = 3)", "примечание"]
    rows, notes = [], []
    for spec in ("orig", "cur"):
        for h in HS:
            got = {w: D.one(S7, spec=spec, h=h, window=w) for w, _ in WS7}
            for w, label in WS7:
                r = got[w]
                rows.append([SPEC_NAME[spec], f"h{h}", D.txt(r, "base_id"), label, D.i(r, "n_rows"), D.d(r, "m17_x"), D.d(r, "m17_base"), D.pc(r, "rel_pct", 2, True),
                             D.d(r, "dm_hln", 3), D.p(r, "p_one"), D.p(r, "p_two"), D.p(r, "p_holm"), r.get("note", "") if r else ""])
            a, b, c = (D.num(got[w], "rel_pct") for w in ("full", "без 2022", "2022-2025"))
            if None not in (a, b, c):
                notes.append(f"- {SPEC_NAME[spec]}, h{h}: full {pct(a, 2, True)} → без 2022 {pct(b, 2, True)} ({T.sign_keep(a, b)}); 2022–2025 {pct(c, 2, True)}.")
    return md_table(head, rows) + ["", "Разница = М17 XGBoost / М17 HAR-J − 1 (отрицательная — XGBoost лучше); «без 2022» — годы 2017–2021 и 2023–2025, DM приближённый; Холм — по трём горизонтам внутри (ряд, окно).", ""] + notes


def calibration_section(D: Data) -> list[str]:
    out = ["### 2.6. При одинаковой калибровке (лист spec, круг 2)", "", "Текущая версия против исходной: исходная без КЛ, с КЛ1 и с КЛ, выбранной правилом (24) на её собственном ряду; новых обучений нет. "
           "Окно full; разница = М17 текущей / М17 исходной − 1.", ""] + calib_table(D) + ["", neutral_line(D), "", rule_line(D), "", "Ряды сравнения:", ""] + series_table(D)
    return out
