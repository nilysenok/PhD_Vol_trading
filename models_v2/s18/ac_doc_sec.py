"""S-AC-DOC (`S_AC_SPEC.md` разд. 8.3–8.4; `S_AC_SPEC_ADD.md` разд. 3–4): разделы отчёта `S_AC_REPORT.md`. Ни одно число не вписано (№ 151): все — из таблиц оценки, ключей `S.AC.OR` / `S.AC.SYN` / `S.AC.eval` / `S.AC.registered`,
`S_AL_SYN.csv`, `AC_DX.csv`, `S_AC_SYN.csv`. Формулировки «лучше / не лучше / подтверждено» — кодом `ac_eval_tab.verdict` по Δ и p (№ 182 б).
Публичное API: `fmt`, `tab`, `limits_text(al, dx)`, `LIMIT_KEYS`, `sec_dec`, `sec_2x2`, `sec_hyp`, `sec_guard`, `sec_or`, `sec_syn`, `sec_limits`, `sec_not`, `sec_reg`, `phrase_block(st)`."""
from __future__ import annotations

from models_v2.s18 import ac_eval_cfg as C
from models_v2.s18 import ac_eval_gd as GD
from models_v2.s18 import ac_eval_tab as T
from models_v2.s18.ac_eval_cfg import num

LIMIT_KEYS = (("S_AL_SYN.csv", "Y.weak.new.share_e.mean"), ("S_AL_SYN.csv", "Y.weak.new.share_e.lo"), ("S_AL_SYN.csv", "Y.weak.new.share_e.hi"), ("AC_DX.csv", "AC.weak.F.d_AM.mean"), ("AC_DX.csv", "AC.weak.F.d_AMT.mean"),
              ("AC_DX.csv", "AC.weak.F.a_new.mean"), ("AC_DX.csv", "AC.weak.F.a_new.ci90_lo"), ("AC_DX.csv", "AC.weak.F.a_new.ci90_hi"))


def fmt(x: float) -> str:
    """Ровно 6 значащих цифр (с хвостовыми нулями) без экспоненты, с запятой и «−» (как числа ADD разд. 3)."""
    x = float(x)
    mant, ex = ("%.5e" % abs(x)).split("e")
    dg, e = mant.replace(".", ""), int(ex)
    s = "0." + "0" * (-e - 1) + dg if e < 0 else (dg + "0" * (e - 5) if e >= 5 else dg[:e + 1] + "." + dg[e + 1:])
    return ("−" if x < 0 else "") + s.replace(".", ",")


def tab(head, rows) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def limits_text(al: dict, dx: dict) -> str:
    f = lambda t, k: fmt(t[k])  # noqa: E731
    return ("Слабый сигнал (θ* = (0,3; 0,3; 0; 0; 0; 0)) в постановке AL не восстанавливался: share_e,new на F %s [%s; %s]; по сохранённым повторам AL новое обучение на S-weak ухудшает оба ряда (d(AM) %s, d(AMT) %s), "
            "преимущество часов ≈ 0 (a(new) %s [%s; %s]). Результат AL сохранён без изменений (AL-DEC-0д); в AC слабый сигнал — диагностика S-weak′, в допуск не входит." % tuple(
                f(al if s == "S_AL_SYN.csv" else dx, k) for s, k in LIMIT_KEYS))


def sec_dec(d: dict) -> list:
    r = d["dec"].loc["AC-DEC"]
    return ["Код: **%s**. %s" % (r["value"], str(r["text"])[:1].upper() + str(r["text"])[1:]), "", "Ответ на вопрос Ж-271: **%s**." % d["dec"].loc["ответ Ж-271", "value"], ""]


def _iverdict(r) -> str:
    if r["delta_pct"] >= 0:
        return "I ≥ 0: взаимодействие не в пользу новой процедуры с часами; не подтверждено"
    return "I < 0: взаимодействие в пользу новой процедуры с часами; %s" % ("подтверждено (p Холма N < 0,05)" if r["p_holm_N"] < 0.05 else "не подтверждено (p Холма N ≥ 0,05)")


def _row(r, lab: str = "") -> list:
    sp = "—" if not T.need_spa(r["series"], r["base"]) else num(r["p_spa_c"], "%.4g")
    isI = r["base"] == T.I
    return [lab or r["series"], "Q(S-ACT) (база процентов)" if isI else r["base"], num(r["delta_pct"], "%+.4f"), "[%s; %s]" % (num(r["lo90"], "%+.4f"), num(r["hi90"], "%+.4f")), num(r["p_dm"], "%.4g"), num(r["p_holm_N"], "%.4g"), sp,
            _iverdict(r) if isI else T.verdict(r["delta_pct"], r["p_holm_N"], None if not T.need_spa(r["series"], r["base"]) else r["p_spa_c"], r["base"])]


LBL = {"K1": "HAR-J (K1)", "K2": "XGBoost (K2)", "K3": "LightGBM (K3)"}


def sec_qlike(d: dict) -> list:
    tb, st = d["tb"].set_index("series"), d["st"]
    rows = []
    for k in C.SHOWN:
        if k == T.AC:
            rows.append((k, num(tb.at[k, "qlike"], "%.6f"), "—", "—", "—"))
            continue
        r = GD._r(st, T.AC, k)
        rows.append((LBL.get(k, k), num(tb.at[k, "qlike"], "%.6f"), num(r["delta_pct"], "%+.4f"), "[%s; %s]" % (num(r["lo90"], "%+.4f"), num(r["hi90"], "%+.4f")), num(r["p_holm_N"], "%.4g")))
    n = int(tb.at[T.AC, "n"])
    return ["QLIKE = среднее дневных потерь на %d общих датах D_M (%s…%s), без обрезки. Δ(S-AC к ряду) в %% QLIKE ряда, минус — S-AC лучше; p Холма — с N = %d (семейство m = %d)." % (
        n, tb.at[T.AC, "first_tplus"], tb.at[T.AC, "last_tplus"], d["cp"]["S.AC.eval"]["n_holm"], d["cp"]["S.AC.eval"]["m_family"]), ""] + tab(("ряд", "QLIKE", "Δ(S-AC к ряду), %", "90 % интервал", "p Холма (N)"), rows)


def conclusion(st) -> str:
    """Вывод по 2 × 2 кодом из знаков Δ и подтверждений (`ac_eval_gd.better`)."""
    parts = []
    for lab, h, b, what in GD.TWO:
        r = GD._r(st, h, b)
        side = ("в пользу " + ("нового обучения" if lab in ("(i)", "(ii)") else "часов")) if r["delta_pct"] < 0 else ("не в пользу " + ("нового обучения" if lab in ("(i)", "(ii)") else "часов"))
        parts.append("%s (%s): Δ = %s %%, %s, %s" % (what, lab, num(r["delta_pct"], "%+.4f"), side, "подтверждено" if GD.better(st, h, b) else "не подтверждено"))
    return "Вывод по знакам и подтверждениям: " + "; ".join(parts) + "."


HEAD = ("строка", "база", "Δ, % базы (минус — лучше)", "90 % интервал", "p DM NW-8", "p Холма (N)", "p SPA", "формулировка")


def sec_2x2(d: dict) -> list:
    st, k = d["st"], d["cp"]["S.AC.eval"]
    rows = [_row(GD._r(st, h, b), "%s: %s" % (lab, what)) for lab, h, b, what in GD.TWO]
    return ["Разложение эффекта (Ж-272): способ обучения и добавочная польза часов — раздельно. Δ — разность QLIKE в %% QLIKE базы; p — DM NW-8, односторонний; «подтверждено» для (i), (ii), (iii-о) — p Холма (N = %d) < 0,05; для (iii-н) — и p SPA < 0,05." % k["n_holm"], ""] + tab(HEAD, rows) + [conclusion(st), "",
        "Взаимодействие I = [Q(S-AC) − Q(S-ACT)] − [Q(S-ACO) − Q(S-RCK)] (H-AC3), в % Q(S-ACT):", ""] + tab(HEAD, [_row(GD._r(st, T.AC, T.I), "I (H-AC3)")])


def sec_hyp(d: dict) -> list:
    st = d["st"]
    rows = [_row(GD._r(st, T.AC, b), lab) for b, lab in (("S-ACT", "H-AC1"), ("S-ACP", "H-AC2"), ("S-RCK", "H-AC4"))]
    lv = d["dec"].loc["LVL"]
    return tab(HEAD, rows) + ["DX-LVL (диагностика, не прогноз): Δ(S-AC к DX-LVL) = %s %%; LVL = %s." % (num(float(lv["value"]), "%+.4f"), "выполнено" if str(lv["passed"]) == "True" else "не выполнено"), ""]


def _v(x) -> str:
    try:
        return num(float(x), "%+.4f")
    except ValueError:
        return str(x)


def sec_guard(d: dict) -> list:
    g = d["gd"]
    rows = [(r["set"], r["id"], r["condition"], _v(r["value"]), "да" if r["passed"] else "нет") for _, r in g.iterrows()]
    return ["Защитные наборы А (к W5-G) и Б (к S-RCK) печатаются при любом коде и в решение не входят:", ""] + tab(("набор", "условие", "описание", "значение", "выполнено"), rows)


def sec_or(d: dict) -> list:
    o = d["cp"]["S.AC.OR"]
    rows = [(sc, num(o["g_full"][sc], "%.5f"), num(o.get("g_full_lo90", {}).get(sc, float("nan")), "%.5f"), num(o["g_A"][sc], "%.5f"), "да" if o["o2"][sc] else "нет") for sc in ("mem", "int", "rob")]
    return ["Предпроверка AC-OR (настроечный набор, %d повторов; ключ `S.AC.OR`, verdict = %s): доступное преимущество часов на конечном F уровня Б." % (o["reps"], o["verdict"]), ""] + tab(("сценарий", "ḡ_full", "нижняя граница 90 %", "ḡ_A", "О.2 (ḡ_full > 0 и граница > 0)"), rows)


def sec_syn(d: dict) -> list:
    s, a = d["cp"]["S.AC.SYN"], d["syn_a"]
    m, i, v = s["a"], s["a1"], s["v"]
    rows = [("(а) S-mem′", "share_e,new %s [%s; %s]; Δe(AC−ACP) %s, верх %s" % (num(m["Y.mem.B.new.share_e.mean"], "%.4f"), num(m["Y.mem.B.new.share_e.lo"], "%.4f"), num(m["Y.mem.B.new.share_e.hi"], "%.4f"), num(m["Y.mem.B.new.d_AM_AMP_e.mean"], "%.5f"), num(m["Y.mem.B.new.d_AM_AMP_e.hi"], "%.5f")), "пройдена" if m["passed"] else "не пройдена"),
            ("(а′) S-int′", "share_e,new %s [%s; %s]" % (num(i["Y.int.B.new.share_e.mean"], "%.4f"), num(i["Y.int.B.new.share_e.lo"], "%.4f"), num(i["Y.int.B.new.share_e.hi"], "%.4f")), "пройдена" if i["passed"] else "не пройдена"),
            ("(в) S-null′", "ΔQ(AC−ACT) %s %%, ΔQ(ACP−ACT) %s %%" % (num(v["Y.null.B.dq_new_AM_AMT_pct"], "%+.4f"), num(v["Y.null.B.dq_new_AMP_AMT_pct"], "%+.4f")), "пройдена" if v["passed"] else "не пройдена"),
            ("(г) уровень А (диагностика)", "share_A S-mem′ %s [нижняя %s]; S-int′ %s [нижняя %s]" % (num(a["mem"][0], "%.3f"), num(a["mem"][1], "%.3f"), num(a["int"][0], "%.3f"), num(a["int"][1], "%.3f")), "нижние границы ≥ порога" if a["ok"] else "нижние границы < порога")]
    return ["Допуск AC-SYN (проверочный набор, R = %d повторов; ключ `S.AC.SYN`): admitted = %s (= (а) ∧ (а′) ∧ (в), только уровень Б; пороги: share ≥ %s, (в) ≥ %s %%)." % (s["R"], s["admitted"], num(s["thresholds"]["share_min"], "%g"), num(s["thresholds"]["null_min_pct"], "%g")), ""] + tab(("часть", "числа", "статус"), rows)


def sec_limits(d: dict) -> list:
    L = [limits_text(d["al"], d["dx"]), ""]
    w = (d["cp"].get("S.AC.SYN") or {}).get("weak")
    if w:
        L += ["S-weak′ в AC (диагностика Ж-272, в допуск не входит): share_e,new на Б %s [%s; %s], на А %s [%s; %s]." % tuple(num(w[lv]["Y.weak.%s.new.share_e.%s" % (lv, q)], "%.4f") for lv in ("B", "A") for q in ("mean", "lo", "hi")), ""]
    rb = d.get("rob")
    if rb:
        L += ["S-rob′ — проверка устойчивости к шуму «stress» при θ* S-int′, не слабый сигнал: share_e,new на Б %s [%s; %s]; критерий (а′) при шуме: %s." % (num(rb[0], "%.4f"), num(rb[1], "%.4f"), num(rb[2], "%.4f"), "выполнен" if rb[3] else "не выполнен"), ""]
    return L + ["Эксперимент предложен после результатов AL (Ж-270, AL-DEC-0д) и AC-DX; реальные данные — та же D_M изученной истории. Слабая позиция реальных данных (`AM_AUDIT.md` разд. 1.1, 3.2) не меняется: допуск проверяет способность, а не наличие эффекта на SBER.", ""]


def sec_not(d: dict) -> list:
    L = ["Результат исследовательский, на изученной истории; перенос на новый период не утверждается; S-RCK не заменяется без решения владельца (класс A); параметры обучения не называются восстановленными."]
    if not d["pilot"]:
        L += ["Пилот не запускался: реальная QLIKE на D_M, сравнения с S-RCK, S-RCD, X1, W5-G, K1–K3, годы, интервалы и разложение 2 × 2 не считались; реальная RV t⁺ не читалась."]
    return L + [""]


def sec_reg(d: dict) -> list:
    k, t = d["cp"]["S.AC.registered"], d["tr"]
    rows = [(r["id"], r["status"], r["registered_at"]) for _, r in t.iterrows()]
    return tab(("id", "статус", "registered_at"), rows) + ["Ключ `S.AC.registered`: rows = %d, registered_at %s, N = %d (до регистрации %d), N_wide = %d (до %d)%s." % (
        k["rows"], k["registered_at"], k["n"], k["n_base"], k["n_wide"], k["n_wide_base"], "" if d["pilot"] else " — N не вырос")]


def phrase_block(st) -> list:
    """Строка после второй строки отчёта: фраза Ж-272 ⇔ better(i) ∧ better(ii) ∧ ¬better(iii-н) (`ac_eval_gd.phrase`)."""
    return ["Разложение (Ж-272): %s." % GD.PHRASE] if GD.phrase(st) else []
