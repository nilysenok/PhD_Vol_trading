"""S-B10-EVAL-2: разделы 0–4 отчёта `S_B10_REPORT.md` (раскрытия; качество итогового прогноза; ответ A-B10; B10-DEC и защита) — строки, собранные из таблиц `S_B10_*.csv` и файлов гейтов; чисел результата, вписанных вручную, нет.
Публичное API: `gate_block(path, mark)`, `disclosures(root)`, `first_table(tb)`, `stat_table(st, items)`, `section_quality(t)`, `section_ab10(t, dec)`, `section_dec(t, dec)`; `ORDER`, `PARAM_NOTE`."""
from __future__ import annotations

import pandas as pd

from models_v2.s18 import a_eval_stat as AS
from models_v2.s18 import b10_eval_gd as GD
from models_v2.s18.z_doc_fmt import cap, ci, md, pick, pv, sgn

ORDER = ("X1", "W5-G", "S-RCK", "S-RCD", "S-B10", "S-B10P", "S-B10F", "S-B10C", "S-B10S", "K2", "K3")
PARAM_NOTE = "M.G4 красный: идентифицируемость не подтверждена"
B = "S-B10"
ITEMS_END = ((B + " к S-RCK", "main", "S-B10|S-RCK"), (B + " к S-B10C", "main", "S-B10|S-B10C"), (B + " к S-B10P", "main", "S-B10|S-B10P"), (B + " к S-B10S", "main", "S-B10|S-B10S"),
             (B + " к S-B10F", "main", "S-B10|S-B10F"), (B + " к K2 (XGBoost)", "main", "S-B10|K2"), (B + " к K3 (LightGBM)", "main", "S-B10|K3"))
ITEMS_ADD = (("S-B10 к S-RCK", "main", "S-B10|S-RCK", "M"), ("S-B10 к S-RCK, h1", "window", "S-B10|S-RCK", "h1_2018-2021"), ("S-B10 к S-RCK, h2", "window", "S-B10|S-RCK", "h2_2022-2026"),
             ("S-B10 к S-RCD", "main", "S-B10|S-RCD", "M"), ("S-B10 к S-RCD, h1", "window", "S-B10|S-RCD", "h1_2018-2021"), ("S-B10 к S-RCD, h2", "window", "S-B10|S-RCD", "h2_2022-2026"),
             ("слой X1_B(S-B10) к X1", "main", "X1_B(S-B10)|X1", "M"), ("слой X1_B(S-B10) к X1_R(S-RCK)", "reference", "X1_B(S-B10)|X1_R(S-RCK)", "M"))
CONTRASTS = (("согласование истории доверия", "decomp", "S-B10C|S-RCK"), ("совместное обучение сверх согласования", "main", "S-B10|S-B10C"), ("одновременность против последовательности", "main", "S-B10|S-B10S"),
             ("только π", "decomp", "S-B10P|W5-G"), ("эффект R", "main", "S-B10|S-B10F"))


def gate_block(p, mark: str) -> dict:
    lines, out = p.read_text(encoding="utf-8").splitlines(), {}
    i = next((k for k, l in enumerate(lines) if l.startswith("## " + mark)), None)
    if i is None:
        raise SystemExit("в %s нет раздела «%s»" % (p.name, mark))
    for l in lines[i + 1:]:
        if l.startswith("## "):
            break
        out.update({k: l[len(k) + 1:].strip() for k in ("CHECK", "EXPECT", "EVIDENCE") if l.startswith(k + ":")})
    return out


def disclosures(root) -> list:
    rep = root / "docs/otchety/harj_struct"
    g, spec = gate_block(rep / "GATES_B10_IMPL1.md", "M.G4"), (rep / "S_B10_SPEC.md").read_text(encoding="utf-8")
    t = (rep / "GATES_B10_IMPL1_T.md").read_text(encoding="utf-8").splitlines()
    if not g["EVIDENCE"].startswith("КРАСНЫЙ"):
        raise SystemExit("M.G4 больше не красный в GATES_B10_IMPL1.md: раскрытие нужно пересмотреть")
    note = next(l for l in t if l.startswith("Тесты:"))
    reg = t[[i for i, l in enumerate(t) if l.startswith("## Реестр")][0] + 1]
    sub = "явного статуса «допуск к расчёту» в замороженной спецификации нет" if "допуск к расчёту" not in spec else "в спецификации есть слова «допуск к расчёту»: статус нужно перечитать"
    return ["**Это «передача», а не «готово»: красный гейт M.G4 листа IMPL-1 не закрыт.**", "",
            "1. **M.G4 (IMPL-1, `GATES_B10_IMPL1.md`) — КРАСНЫЙ.** Проверка синтетикой на реальных B, cfg8, s, π^base; порог не менялся, гейт не переписан.",
            "   - EXPECT (из файла гейтов): %s" % g["EXPECT"], "   - EVIDENCE (из файла гейтов, дословно): %s" % g["EVIDENCE"],
            "2. Статус гейта: в замороженной спецификации (`S_B10_SPEC.md`, разд. 10.2) M.G4 — гейт приёмки листа IMPL-1; %s. Дирижёр продолжил расчёты как диагностику, красный статус сохранён (блок владельца Ж-261, `docs/zadaniya/2026-11-12_harj_b10_mg4_blok.md`)." % sub,
            "3. Замечания тестировщика IMPL-1 (`GATES_B10_IMPL1_T.md`): %s Реестр тестировщика: %s Строк «M.G4» в файле тестировщика: %d — красный гейт его проверками не закрыт и не заменён." % (note, reg, sum("M.G4" in l for l in t)),
            "4. Параметры b (π) и θ (C) в этом отчёте показаны только описательно, с пометкой «%s»; ни одно значение параметра не используется как доказательство вклада. Вклад π и C оценивается только через контрасты рядов (раздел 8)." % PARAM_NOTE,
            "5. Прохождение прочих проверок (вложения, PIT, тождество разложения, устойчивость перезапусков) красный M.G4 не заменяет.", ""]


def first_table(tb: pd.DataFrame) -> str:
    rows = []
    for s in ORDER:
        r = pick(tb, series=s, role="main")
        d = {"ряд": s, "QLIKE": "%.6f" % r["qlike"], "первая t⁺": r["first_tplus"], "последняя t⁺": r["last_tplus"], "n": str(int(r["n"]))}
        for b in ("S-RCK", "S-RCD"):
            d["Δ к %s, %% [90 %%]" % b] = "—" if s == b else ci(r["d_%s_pct" % b], r["lo90_" + b], r["hi90_" + b])
        rows.append(d)
    return md(pd.DataFrame(rows), {c: "%s" for c in rows[0]})


def stat_table(st: pd.DataFrame, items) -> str:
    rows = []
    for it in items:
        lab, kind, hyp = it[:3]
        r = pick(st, kind=kind, hypothesis=hyp, window=it[3] if len(it) > 3 else "M")
        rows.append({"контраст": lab, "окно": r["window"], "первая t⁺": r["first"], "последняя t⁺": r["last"], "n": "%d" % r["n"], "Q ряда": "%.6f" % r["qlike_h"], "Q базы": "%.6f" % r["qlike_b"],
                     "Δ, % базы [90 %]": ci(r["delta_pct"], r["lo90"], r["hi90"]), "p DM NW-8": pv(r["p_dm"]), "p Холма N": pv(r["p_holm_N"]), "p SPA": pv(r["p_spa_c"]), "формулировка": r["verdict"]})
    return md(pd.DataFrame(rows), {c: "%s" for c in rows[0]})


def section_quality(t: dict) -> list:
    tb, st = t["table"], t["stats"]
    c = cap(tb["first_tplus"].iloc[0], tb["last_tplus"].iloc[0], tb["n"].iloc[0])
    k = st[st["kind"] == "main"].iloc[0]
    return ["Обычная QLIKE (среднее дневных потерь на всех датах, без обрезки); Δ в %% QLIKE базы, минус — лучше; 90 %% интервал — стационарный бутстрап (блок %d, B = %d); p DM — односторонний, NW-8; Холм N = %d (m = %d), SPA — студентизированный. D_M: %s." % (AS.MEAN_BLOCK, int(k["B"]), int(k["n_holm"]), int(k["m_family"]), c), "",
            "### 2.1. Абсолютная QLIKE рядов и Δ к S-RCK и S-RCD (%s)" % c, first_table(tb), "",
            "### 2.2. S-B10 против S-B10C, S-B10P, S-B10S, S-B10F, S-RCK и архивных бустингов K2 (XGBoost), K3 (LightGBM) на всех общих датах (%s)" % c, stat_table(st, ITEMS_END), "",
            "### 2.3. Добавочный эффект S-B10 к S-RCK и S-RCD, интервалы; половины периода; слой доверия X1", stat_table(st, ITEMS_ADD), "",
            "Слои X1 (Δ к X1; %s):" % c, md(tb[tb["role"] == "layer X1"].rename(columns={"series": "слой", "first_tplus": "первая t⁺", "last_tplus": "последняя t⁺", "d_X1_pct": "Δ к X1, %", "lo90_X1": "90 % снизу", "hi90_X1": "90 % сверху"}),
                                       {"слой": "%s", "qlike": "%.6f", "первая t⁺": "%s", "последняя t⁺": "%s", "n": "%d", "Δ к X1, %": "%+.4f", "90 % снизу": "%+.4f", "90 % сверху": "%+.4f"}), ""]


def comp_line(t: dict, value) -> str:
    """Вердикт COMP с оговоркой (S_B10_VERIFY, дефект 3); числа — из таблиц NULL и COMP (`b10_eval_gd.caveat`)."""
    cav = GD.caveat(t["null"], t["comp"])
    return "%s %s" % (value, cav) if cav else str(value)


def section_ab10(t: dict, dec: pd.DataFrame, fixed: bool) -> list:
    d = dec.set_index("id")
    a, comp = d.loc["A-B10"], d.loc["COMP"]
    out = ["**Вопрос владельца: улучшило ли прогноз именно совместное обучение π и C?** (разд. 8.3 спецификации; выведено кодом по порядку, первый сработавший пункт.)", "",
           "**A-B10 (код пункта %s):** %s" % (a["value"], a["text"]), "",
           "- H-B10a (S-B10 против S-RCK): Δ %s %%; %s." % (sgn(float(d.loc["H-B10a", "value"])), "выполнено численно" if str(d.loc["H-B10a", "passed"]) == "True" else "не выполнено"),
           "- H-B10b (S-B10 против S-B10P): Δ %s %%; %s." % (sgn(float(d.loc["H-B10b", "value"])), "выполнено численно" if str(d.loc["H-B10b", "passed"]) == "True" else "не выполнено"),
           "- H-B10R (S-B10 против S-B10F, эффект R; показ, не условие): Δ %s %%." % sgn(float(d.loc["H-B10R", "value"])),
           "- COMP (разд. 6.3; часть вопроса (в)): %s." % comp_line(t, comp["value"])]
    out += ["- %s: %s (%s)." % (i, d.loc[i, "value"], "подтверждение выполнено" if str(d.loc[i, "passed"]) == "True" else "подтверждение не выполнено") for i in ("подтверждение H-B10a", "подтверждение H-B10b")]
    out += ["", "Пункты 2–5 — условие ответа на вопрос, не замена основного критерия; при любом пункте печатаются подтверждённость по разд. 8.6 (строки выше) и COMP."]
    return out + (["", "Примечание: A-B10 и B10-DEC в `S_B10_DEC.csv` содержали пометку «COMP — после EVAL-2»; окончательные значения выведены здесь кодом из `S_B10_COMP.csv`."] if fixed else []) + [""]


def section_dec(t: dict, dec: pd.DataFrame) -> list:
    d, g = dec.set_index("id"), t["guard"]
    rows = dec[~dec["id"].isin(["A-B10", "B10-DEC"])]
    f = lambda x: "%+.4f" % x if isinstance(x, float) else str(x)
    return ["**B10-DEC (код %s):** %s" % (d.loc["B10-DEC", "value"], d.loc["B10-DEC", "text"]), "", "Вердикт COMP: %s." % comp_line(t, d.loc["COMP", "value"]), "",
            md(rows.assign(value=rows["value"].map(f)), {"id": "%s", "condition": "%s", "value": "%s", "passed": "%s"}), "",
            "Защита — пороги этапа S без изменений, два набора (к W5-G и к S-RCK); h1 — t⁺ 2018–2021, h2 — 2022–2026:", "",
            md(g.assign(value=g["value"].map(f), threshold=g["threshold"].map(f)), {"series": "%s", "set": "%s", "id": "%s", "condition": "%s", "value": "%s", "threshold": "%s", "passed": "%s"}), "",
            "S-RCK не заменяется без решения владельца (класс A) при любом исходе."]
