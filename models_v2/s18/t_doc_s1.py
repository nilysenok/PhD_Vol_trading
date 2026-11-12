"""S-T-DOC: разделы 0–3 отчёта `S_TL_REPORT.md`: раскрытия до выводов, таблица рядов, C0, H-T1/H-T2/T-DEC. Числа — только из таблиц, ключей CHECKPOINT и файлов гейтов."""
from __future__ import annotations

import re

from models_v2.s18.t_doc_fmt import REP, c6, cap, f6, g, pct, table, tm, v6

BASES = (("S-RCK", "S-RCK"), ("S-RCKTp", "А1 (S-RCKTp)"), ("W5-G", "W5-G"), ("X1", "X1"), ("S-RCD", "S-RCD"), ("K2", "K2"), ("K3", "K3"))


def gate_row(name: str, rep=REP) -> str:
    rows = [l for l in (rep / name).read_text(encoding="utf-8").splitlines() if l.startswith("| W.G6")]
    if not rows:
        raise SystemExit("в %s нет строки W.G6" % name)
    return rows[0]


def wg6(rep=REP) -> dict:
    """Числа красного гейта W.G6 (б) — из `GATES_T_WALK.md` и пробы тестировщика из `GATES_T_WALK_T.md`, не вписанные."""
    row = gate_row("GATES_T_WALK.md", rep)
    tester = (rep / "GATES_T_WALK_T.md").read_text(encoding="utf-8")
    m = [re.search(p, row) for p in (r"медиана δ̂0 = ([0-9,]+) \(λ\* ≠ 0 в (\d+) из (\d+)\)", r"\(а\) ([+\-][0-9,]+) %", r"δ\* = ([0-9,]+)", r"в \[([0-9,]+); ([0-9,]+)\]")]
    pr = re.search(r"проба: ([^)]+)\)", tester)
    if not all(m) or not pr:
        raise SystemExit("W.G6 (б): строка гейтов или проба тестировщика в неожиданном виде")
    return dict(med=m[0].group(1), lam=m[0].group(2), of=m[0].group(3), a=m[1].group(1), star=m[2].group(1), lo=m[3].group(1), hi=m[3].group(2), probe=pr.group(1))


def verify() -> dict:
    """Числа находки 2 независимой проверки — из `S_TL_VERIFY.md` (читаются, не вписаны)."""
    txt = (REP / "S_TL_VERIFY.md").read_text(encoding="utf-8")
    m = [re.search(p, txt) for p in (r"λ=0 без шума оценка ([0-9,]+)", r"Сетка λ ≥ 1e-3 даёт ещё ([0-9,]+) \(m\) / ([0-9,]+) \(m=1\) без шума", r"δ=([0-9,]+) точно")]
    if not all(m):
        raise SystemExit("S_TL_VERIFY.md: числа находки 2 в неожиданном виде")
    return dict(m0=m[0].group(1), g_m=m[1].group(1), g_1=m[1].group(2), d1=m[2].group(1))


def max_ln(d) -> str:
    """max |ln(C_T/C_R)| по квантилям q01 и q99 строки `ln(C_T/C_R)` T-DEC-таблицы."""
    row = str(d[d["id"] == "ln(C_T/C_R)"]["value"].iloc[0])
    q = {k: float(v) for k, v in re.findall(r"q(01|50|99) (-?[0-9.]+(?:e-?\d+)?)", row)}
    return ("%.8f" % max(abs(q["01"]), abs(q["99"]))).replace(".", ",")


def section0(cp: dict, rep=REP) -> list:
    w, am, vf = wg6(rep), cp["S.T.eval"]["amended"], verify()
    return ["## 0. Раскрытия до выводов",
            "1. **W.G6 (б) красный — непройденная диагностическая проверка** (классификация дирижёра до регистрации, журнал 22:13; гейт — `GATES_T_WALK.md`). Нулевой сигнал (а): QLIKE вне выборки S-RCKT − S-RCK = %s %% — в допуске. Заложенный сдвиг δ* = %s (б): медиана δ̂0 по 20 переоценкам = %s (λ* ≠ 0 в %s из %s), ожидалось [%s; %s]. Порог не менялся." % (w["a"], w["star"], w["med"], w["lam"], w["of"], w["lo"], w["hi"]),
            "   Причина воспроизведена тестировщиком (`GATES_T_WALK_T.md`): калибровка уровня m процедуры R поглощает постоянный сдвиг; проба: %s. По тому же выводу тестировщика наклон δ1 под R оценивается; в листе T-DOC эта проба не повторялась." % w["probe"],
            "   Причин две (независимая проверка, `S_TL_VERIFY.md`, находка 2): (1) калибровка m процедуры R — без шума при λ = 0 оценка %s вместо заложенного; (2) сжатие сеткой λ ≥ 10⁻³ — без шума оценка %s при калибровке m и %s при m = 1. Код при λ = 0, m = 1 без шума даёт δ = %s точно, то есть дефекта кода проверка не нашла; при шуме δ неидентифицируем и при λ = 0." % (vf["m0"], vf["g_m"], vf["g_1"], vf["d1"]),
            "   Следствие: δ̂0, δ̂1 **не называются восстановленными**; параметры в разделе 8 — только описание; вклад механизма читается контрастами F (разделы 1, 3, 7).",
            "2. Переименование выходов S_T_* → S_TL_*: поле `amended` ключа `S.T.eval` (%s; причина: %s; sha таблиц сверены с ключом). Имена S_T_* принадлежат прежнему этапу (Ж-256)." % (am["at"], am["reason"]), ""]


def first_table(tb) -> str:
    m = tb[tb["role"] == "main"]
    head = ["ряд", "QLIKE", "первая t⁺", "последняя t⁺", "n"] + ["Δ к %s, %% [90 %%]" % lab for _, lab in BASES]
    rows = [[r["series"] + (" — " + r["label"] if isinstance(r["label"], str) else ""), "%.6f" % r["qlike"], r["first_tplus"], r["last_tplus"], int(r["n"])]
            + [c6(r["d_%s_pct" % b], r["lo90_%s" % b], r["hi90_%s" % b]) for b, _ in BASES] for _, r in m.iterrows()]
    return table(head, rows)


def layer_table(tb) -> str:
    m = tb[tb["role"] == "layer X1"]
    rows = [[r["series"], "%.6f" % r["qlike"], r["first_tplus"], r["last_tplus"], int(r["n"]), c6(r["d_X1_pct"], r["lo90_X1"], r["hi90_X1"])] for _, r in m.iterrows()]
    return table(["слой X1", "QLIKE", "первая t⁺", "последняя t⁺", "n", "Δ к X1, % [90 %]"], rows)


def section1(t: dict, cp: dict) -> list:
    tb = t["table"]
    c = cap(tb["first_tplus"].iloc[0], tb["last_tplus"].iloc[0], tb["n"].iloc[0])
    e = cp["S.T.eval"]
    return ["## 1. Таблица рядов (%s)" % c, "QLIKE — среднее дневных потерь l = RV/F − ln(RV/F) − 1 на всех датах, без обрезки; Δ в %% QLIKE базы, знак минус — улучшение формально, не является содержательным улучшением при нулевом сдвиге прогноза (разд. 3); 90 %% интервал — стационарный бутстрап (средний блок %s, B = %s, seed %s). Строка базы к себе — нуль." % (e["boot_block"], e["boot"], e["boot_seed"]), first_table(tb), "",
            "Слои доверия X1 над C рядов (Δ к X1; те же даты и n):", layer_table(tb), ""]


def c0_years(c0) -> str:
    v = c0.set_index("item")["value"]
    rows = [[y, pct(v["year_%d_ell_over_rv" % y]), pct(v["year_%d_ellp_over_rv" % y]), pct(v["year_%d_rev_over_f2" % y])] for y in range(2015, 2027)]
    return table(["год", "Σℓ/ΣRV", "Σℓ^p/ΣRV", "Σℓ^rev/Σf²"], rows)


def section2(t: dict, cp: dict, data_md: str) -> list:
    v = t["c0"].set_index("item")
    x = lambda k: float(v.loc[k, "value"])
    thr = lambda k: float(v.loc[k, "threshold"])
    k0 = cp["S.T.C0"]
    return ["## 2. Условие запуска C0 (разд. 6; до регистрации прогнозов, без цели t⁺)",
            "Выборка S0: сессии сетки 2015-01-05…2017-12-29 с n_cov ≥ 10, |S0| = %d (метки разложения; прогнозы и пары D_M не читались). Таблица — `S_T_C0.csv`; ключ `S.T.C0` записан %s." % (x("n_S0"), k0["written_at"]),
            "- C0-a: ā = (ℓ − ℓ^p)/RV = %s, 90 %% интервал [%s; %s] (стационарный бутстрап, блок %d, B = %d, seed %d), порог %s → %s." % (pct(x("a_bar")), pct(x("a_lo90")), pct(x("a_hi90")), x("const_block"), x("const_B"), x("const_seed"), g(thr("a_bar")), bool(x("C0a"))),
            "- C0-b: corr(ln q, ln q^p) = %s (n = %d); corr(ln q, ln(c/RV)) = %s (n = %d); порог |corr| < %s → %s." % (g(x("corr_q_qp")), x("n_corr_qp"), g(x("corr_q_cshare")), x("n_corr_cshare"), g(thr("corr_q_qp")), bool(x("C0b"))),
            "- **C0 = %s**." % bool(x("C0")),
            "- Диагностика без условия: А1b (сдвиг 252) ā = %s [%s; %s], n = %d, corr(ln q, ln q^s) = %s; А4 (обратное направление): доля ℓ^rev/Σf² = %s против ℓ/(c + p) = %s." % (pct(x("diag_a1b_bar")), pct(x("diag_a1b_lo90")), pct(x("diag_a1b_hi90")), x("diag_a1b_n"), g(x("diag_corr_q_qs")), pct(x("diag_a4_share_rev_f2")), pct(x("diag_ell_share_of_cp"))),
            "- Метки (`S_T_DATA.md`): %s" % data_md, "", "Доли по годам 2015–2026 (метки разложения, не прогнозы):", c0_years(t["c0"]), ""]


def data_line(rep=REP) -> str:
    txt = (rep / "S_T_DATA.md").read_text(encoding="utf-8")
    m = re.search(r"Сессий (\d+); тождество [^:]*: max отн\. ([0-9.e\-]+); лаговых нулей \(ячеек\) (\d+); z_L-границ (\d+)", txt)
    if not m:
        raise SystemExit("S_T_DATA.md: строка тождества в неожиданном виде")
    return "сессий %s; тождество c + ℓ + p′ + u = RV, max относительная невязка %s; лаговых нулей (ячеек) %s; z_L-границ %s." % m.groups()


def dec_table(d) -> str:
    rows = [[r["id"], r["condition"], v6(r["value"]), g(r["threshold"]), r["passed"]] for _, r in d.iterrows() if r["id"] != "T-DEC"]
    return table(["id", "условие", "значение", "порог", "выполнено"], rows)


def section3(t: dict, cp: dict) -> list:
    d, s = t["dec"], t["stats"]
    mains = s[s["kind"] == "main"]
    out = ["## 3. H-T1, H-T2, T-DEC (разд. 9.1, 9.5)", "Основное сравнение (D_M, %s; N Холма = %d, N_wide = %d из ключа `S.T.registered`; семейство m = %d):" % (cap(mains["first"].iloc[0], mains["last"].iloc[0], mains["n"].iloc[0]), cp["S.T.registered"]["n"], cp["S.T.registered"]["n_wide"], int(mains["m_family"].iloc[0]))]
    out += ["- S-RCKT против %s: Δ = %s %%; p Холма %s; p SPA %s; %s" % (r["base"], f6(r["delta_pct"]), g(r["p_holm_N"]), g(r["p_spa_c"]), r["verdict"]) for _, r in mains.iterrows()]
    out += ["", dec_table(d), "", "**T-DEC-%s:** %s" % (g(d[d["id"] == "T-DEC"]["value"].iloc[0]), d[d["id"] == "T-DEC"]["text"].iloc[0]), ""]
    out += ["Вывод по существу: компонент практически не сдвигает прогноз: |ln(C_T/C_R)| по квантилям 1–99 %% ≤ %s." % max_ln(d), "Отрицательный Δ (H-T1: %s %%) формальный, не является содержательным улучшением; H-T1 и набор Б выполнены тривиально (независимая проверка, находка 3)." % f6(float(d[d["id"] == "H-T1"]["value"].iloc[0])), ""]
    return out
