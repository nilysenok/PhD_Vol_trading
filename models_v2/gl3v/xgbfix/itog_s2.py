"""Раздел 2: исходная спецификация (печатный ряд диссертации) против текущей; всё из csv листа spec и TSELI.csv."""
from __future__ import annotations

import re

from . import itog_s2b as S2B
from . import itog_text as T
from .itog_base import Data, dec, md_table, pct
from .itog_s0 import HS, SPEC_2019, SPEC_ITOG, version_id

SPECS = (("orig", "исходная (печатный ряд)"), ("cur", "текущая"), ("cur_i5", "действующая в R14"))
S1P, S1H, S1D = "spec/S1_PROISHOZHDENIE.csv", "spec/S1_GIPERPARAMETRY.csv", "spec/S1_D1_PECHAT.csv"
S2Y, S3, S4, S5 = "spec/S2_GODY.csv", "spec/S3_DM.csv", "spec/S4_PARA.csv", "spec/S5_PROTIV_HARJ.csv"
NUM_RANGE = re.compile(r"^[\d.]+-[\d.]+$")
WIN = {"full": "full (основное)", "2022-2025": "2022–2025 (справочно)", "2019": "2019 (справочно)"}
SPEC_LABEL = dict(SPECS)
SPEC_LABEL["print_t19"] = "печатный «тест 2019» (обучение один раз; справочно)"


def origin(D: Data) -> list[str]:
    rows = D.table(S1P)
    c = {r["id"]: r for r in rows}
    verd: dict[str, int] = {}
    for r in rows:
        verd[r["verdict"]] = verd.get(r["verdict"], 0) + 1
    cells = [r for r in D.table(S1H) if NUM_RANGE.match(r.get("docx_range", "")) and r.get("in_docx") in ("да", "нет")]
    out = [f"- Процедура: {D.txt(c.get('C03'), 'check')} — {D.txt(c.get('C03'), 'verdict')}.",
           f"- Файл гиперпараметров прогона: {D.txt(c.get('C02'), 'observed')} — {D.txt(c.get('C02'), 'verdict')}.",
           f"- Ячеек `params_h*.json` вне диапазонов таблицы 2.6: {sum(r['in_docx'] == 'нет' for r in cells)} из {len(cells)}.",
           "- Проверки происхождения: " + "; ".join(f"{k} — {v}" for k, v in verd.items()) + f" (всего {len(rows)}).", ""]
    out += md_table(["проверка", "что проверялось", "вердикт"], [[r["id"], r["check"], r["verdict"]] for r in rows])
    out += ["", "D1 печатного ряда против печати (допуск — из csv):", ""]
    d1 = [r for r in D.table(S1D) if r["kind"].startswith("D1")]
    out += md_table(["h", "D1 пересчёт", "печать", "|Δ|", "допуск", "совпало"],
                    [[f"h{r['h']}", D.d(r, "computed"), D.d(r, "print", 3), D.d(r, "abs_diff"), D.d(r, "tol", 3), r["ok"]] for r in d1])
    return out


def summary(D: Data) -> list[str]:
    head = ["h", "ряд", "id", "строк (основное окно)", "D1", "М17 full", "строгое: строк", "М17 строгое", "М17 2019"]
    rows = []
    for h in HS:
        for spec, label in SPECS:
            if spec == "cur_i5" and h != 5:
                continue
            it, r19 = D.one(SPEC_ITOG, spec=spec, h=h), D.one(SPEC_2019, spec=spec, h=h)
            rows.append([f"h{h}", label, version_id(D, {"it": it}), D.i(it, "n_rows"), D.d(it, "D1"), D.d(it, "M17"), D.i(it, "n_rows_strict"),
                         D.d(it, "M17_strict"), D.d(r19, "M17_2019")])
    return md_table(head, rows)


def pair_table(D: Data) -> list[str]:
    head = ["h", "текущая", "окно", "общих строк", "М17 исходной", "М17 текущей", "разница, %", "DM (HLN)", "p одност. (текущая лучше)", "p двуст.", "p Холма (m = 3)"]
    rows = []
    for r in D.find(S4, scope="общие строки"):
        rows.append([f"h{r['h']}", r["cur_id"], WIN.get(r["window"], r["window"]), D.i(r, "n_rows"), D.d(r, "m17_orig"), D.d(r, "m17_cur"),
                     D.pc(r, "rel_pct", 2, True), D.d(r, "dm_hln", 3), D.p(r, "p_one"), D.p(r, "p_two"),
                     D.p(r, "p_holm") if (r.get("p_holm") or "").strip() else "—"])
    return md_table(head, rows)


def years_table(D: Data, h: int) -> list[str]:
    """Годы 2017–2025: пулом и М17 года для обеих спецификаций; итог — D1 и М17 из S2_ITOG."""
    o = {r["year"]: r for r in D.find(S2Y, spec="orig", h=h)}
    c = {r["year"]: r for r in D.find(S2Y, spec="cur", h=h)}
    head = ["год", "исходная: пулом", "исходная: М17 года", "текущая: пулом", "текущая: М17 года"]
    rows = [[y, D.d(o[y], "pool"), D.d(o[y], "m17_year"), D.d(c.get(y), "pool"), D.d(c.get(y), "m17_year")] for y in sorted(o)]
    io, ic = D.one(SPEC_ITOG, spec="orig", h=h), D.one(SPEC_ITOG, spec="cur", h=h)
    rows.append(["итог D1 (среднее годовых)", D.d(io, "D1"), "", D.d(ic, "D1"), ""])
    rows.append(["итог М17 full (среднее по бумагам)", "", D.d(io, "M17"), "", D.d(ic, "M17")])
    return md_table(head, rows)


def test2019_table(D: Data) -> list[str]:
    head = ["ряд", "id", "h", "пулом 2019", "М17 2019", "цель теста 2019", "отклонение, %", "цель"]
    rows = []
    for r in D.table(SPEC_2019):
        g, x = D.goal("test2019", r["h"]), D.num(r, "M17_2019")
        ok = g is not None and x is not None
        rows.append([SPEC_LABEL.get(r["spec"], r["spec"]), r["spec_id"], f"h{r['h']}", D.d(r, "pool_2019"), D.d(r, "M17_2019"), dec(g, 3) if g is not None else "?",
                     pct(T.dev_pct(x, g), 2, True) if ok else "?", T.reach(x, g) if ok else "?"])
    return md_table(head, rows)


def harj_main(D: Data) -> list[str]:
    head = ["ряд", "h", "HAR-J (точная R14)", "строк", "разница, %", "DM (HLN; положительная — XGBoost лучше)", "p одност. (XGBoost лучше)", "p двуст.", "p Холма", "XGBoost"]
    rows, nm = [], 0
    for spec, label in SPECS:
        for h in HS:
            r = D.find(S3, spec=spec, h=h, base="exact", window="full")
            if not r:
                continue
            r = r[0]
            holm = D.p(r, "p_holm") if T.truthy(r["main"]) and r.get("p_holm") else "—"
            nm += holm != "—"
            x = D.num(r, "rel_pct")
            rows.append([label, f"h{h}", r["base_id"], D.i(r, "n_rows"), D.pc(r, "rel_pct", 2, True), D.d(r, "dm_hln", 3), D.p(r, "p_one"), D.p(r, "p_two"), holm,
                         T.vs_word(x) if x is not None else "?"])
    return md_table(head, rows) + ["", f"Поправка Холма — по {nm} основным строкам (две спецификации × горизонты; справочные строки без поправки). Разница = М17 XGBoost / М17 HAR-J − 1."]


def harj_ref(D: Data) -> tuple[list[str], list[str]]:
    head = ["ряд", "h", "точная R14: разница, p одност.", "простая / рекомендованная R14: разница, p одност.", "печатная HAR-J: разница, p одност.",
            "по целям документа, %"]
    rows, signs = [], []
    for spec, label in SPECS:
        for h in HS:
            r = D.find(S5, spec=spec, h=h)
            if not r:
                continue
            r = r[0]

            def cell(k):
                if not r.get(f"{k}_rel_pct"):
                    return r.get(f"{k}_status") or D.gap(S5, f"{k} h={h}")
                return f"{D.pc(r, f'{k}_rel_pct', 2, True)}, {D.p(r, f'{k}_p_one')}"
            rows.append([label, f"h{h}", cell("exact"), cell("simple"), cell("print"), D.pc(r, "target_pct", 1, True)])
            items = [(n, D.num(r, f"{k}_rel_pct")) for n, k in (("точной R14", "exact"), ("простой R14", "simple"), ("печатной HAR-J", "print")) if r.get(f"{k}_rel_pct")]
            signs.append(f"- {label}, h{h}: {T.sign_dependence([(n, v) for n, v in items if v is not None])}.")
    return md_table(head, rows), signs


def harj_windows(D: Data) -> list[str]:
    head = ["ряд", "h", "окно", "строк", "разница, %", "p одност.", "p двуст.", "примечание"]
    rows = []
    for spec, label in SPECS:
        for h in HS:
            for w in ("2019",):
                r = D.find(S3, spec=spec, h=h, base="exact", window=w)
                if r:
                    r = r[0]
                    rows.append([label, f"h{h}", WIN[w], D.i(r, "n_rows"), D.pc(r, "rel_pct", 2, True), D.p(r, "p_one"), D.p(r, "p_two"), r.get("note", "")])
    return md_table(head, rows)


def section2(D: Data) -> list[str]:
    out = ["## 2. Исходная спецификация против текущей", "", "### 2.1. Происхождение исходной спецификации (вывод листа С1)", ""] + origin(D)
    out += ["", "### 2.2. Сводка по трём горизонтам", ""] + summary(D)
    out += ["", "Текущая против исходной на общих строках (дата × бумага); разница = М17 текущей / М17 исходной − 1, отрицательная — текущая лучше:", ""] + pair_table(D)
    out += ["", "### 2.3. QLIKE по годам в двух усреднениях (пулом по годам — слагаемое D1; М17 года — по бумагам)"]
    for h in HS:
        out += ["", f"h{h}:", ""] + years_table(D, h)
    out += ["", "### 2.4. Значения 2019 года рядом с целями теста 2019", ""] + test2019_table(D)
    ref, signs = harj_ref(D)
    out += ["", "### 2.5. Против HAR-J на каждом горизонте", "", "Основная строка — точная HAR-J выпуска R14:", ""] + harj_main(D)
    out += ["", "Справочно: простая R14, печатная HAR-J диссертации и число документа «по целям» (не измерение):", ""] + ref + [""] + signs
    out += ["", "Справочно, 2019 год против точной HAR-J (без поправки; мало наблюдений):", ""] + harj_windows(D)
    out += ["", "p Холма в таблице «текущая против исходной» — Холм по трём горизонтам внутри окна, строки основной текущей версии; «—» — строка в семейство не входит."]
    out += [""] + S2B.calibration_section(D)
    out += ["", "### 2.7. Особенности исходного ряда, установленные проектом", ""] + S2B.leaks_block(D)
    out += ["", "### 2.8. Против HAR-J: окна «без 2022», «2022–2025», «2023–2025» (точная HAR-J R14)", ""] + S2B.harj_windows_s7(D)
    out += ["", "### 2.9. Отбор, окна и расхождение с целевым документом", "", "Отбор и окна:", ""] + S2B.selection_block(D)
    out += ["", "Расхождение с целевым документом:", ""] + S2B.target_gap_block(D)
    return out
