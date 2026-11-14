"""S-TA-DOC (Ж-269 п. 6; `S_TA_SPEC.md` разд. 5.3, 6.2, 6.3, 6.4, 11.3): разделы 7–11 отчёта `S_TA_REPORT.md` — синтетический допуск, защита, статистика, что не утверждается, отступления.
Чистые функции по таблицам `S_TA_*.csv` и ключам CHECKPOINT; числа — только из них; продолжение `ta_doc_sec`.
Публичное API: `sec_syn`, `sec_guard`, `sec_stat`, `sec_not`, `sec_dev`, `ok`."""
from __future__ import annotations

import math

from scipy.stats import norm

from models_v2.s18.ta_doc_sec import num, tab

SC = (("speed", "«скорость» (k по правилу)"), ("zero", "«нулевой»"), ("mean", "«средняя скорость»"), ("real_speed", "(г) «скорость», k = 1 (реальные эксперты)"), ("real_zero", "(г) «нулевой», k = 1"))
PAIRS = ("TA_TA1", "TA_TAC", "TA_TAP", "TAC_TA1", "TAX_TA1")
DEVS = ("Отчёт строится только для исходов TA-DEC-1…5; при TA-DEC-0 (допуск не пройден) генератор отказывает: его текст — другой лист.",
        "Ответ 1 — цитата первой строки `AMD_REPORT.md`; отчёт AMD — диагностика синтетики К2, проходит независимую проверку, на момент записи её итог не учтён.",
        "Две оценки «≈ … % против ≈ … %» (ожидаемый эффект и порог обнаружения) берутся регулярным выражением из S_TA_SPEC.md разд. 11.3 (оценка до счёта, не замер); рядом — расчёт этого листа z(1 − α)·σ_LR/√n по `S_TA_POWER.csv` без поправки на число испытаний: оценщик другой, порог выше с поправкой.",
        "Формулировки вердиктов — собственный код `ta_doc_sec.verdict`; в `--check` сверяются со столбцом `verdict` S_TA_STATS.csv и текстом `ta_eval_tab.verdict`, код TA-DEC пересчитывается независимо от `ta_eval_gd.decide`.",
        "Сумма вкладов лет сверяется по CSV с допуском 1e-10·max(1; |Δ|) вместо 1e-12: файл хранит 12 значащих цифр (у K1 разность 3e-11 при |Δ| > 11); сборка таблиц `ta_eval` проверяет 1e-12 на полной точности.",
        "Константы протокола в тексте (сиды допуска, порог k 0,5 % Q_or, лаги, формула порога мощности) — тексты правил из спецификации, не результаты; проверяются в `--check` против ключей.",
        "Файлы модулей отчёта разделены на три (ta_doc, ta_doc_sec, ta_doc_sec2) ради ограничения 200 строк.")


def ok(b) -> str:
    return "пройден" if b else "не пройден"


def sec_syn(d: dict) -> list:
    s, y, k = d["sk"], d["syn"], d["sk"]["k"]
    q, R, thr, nm = s["Q_or"], s["R"], s["share_min"], s["null_min_pct"]
    gc = {i: y["A.g_C_pct.k%d" % i] for i in (1, 2, 3, 4)}
    L = ["Допуск считан до регистрации (`S.TA.SYN`, записан %s): Q_or = %s, R = %d повторов, сиды SeedSequence([20261114, 269, r]). Правило k: наименьший из {1; 2; 3; 4} с mean g_C ≥ 0,5 %% Q_or; такого нет — k = 4 и пометка «максимум в границах»." % (s["written_at"], num(q, "%.6f"), R), ""]
    L += tab(("k", "g_1, % Q_or", "g_C, % Q_or"), [(i, num(y["A.g_1_pct.k%d" % i], "%.4f"), num(gc[i], "%.4f")) for i in gc])
    L += ["Выбран k = %d; «максимум в границах»: %s (наибольший g_C = %s %% Q_or%s). Эксперты синтетики разведены в k раз сильнее реальных." % (k, "да" if s["k_bound"] else "нет", num(max(gc.values()), "%.4f"), " < 0,5" if max(gc.values()) < 0.5 else ""), ""]
    a, b, c = s["a_vals"], s["b_vals"], s["c_vals"]
    pa, pb, pc = a["share_1"] >= thr and a["share_C"] >= thr and a["de_TA_TAP"] < 0, all(v >= nm for v in b.values()), all(v >= nm for v in c.values())
    L += tab(("часть", "правило (разд. 5.3)", "значения", "статус"), [
        ("(а) «скорость»", "share_1 ≥ %s, share_C ≥ %s, Δe(S-TA − S-TAP) < 0" % (num(thr, "%g"), num(thr, "%g")), "share_1 = %s; share_C = %s; Δe(TA − TAP) = %s %%" % (num(a["share_1"], "%.4f"), num(a["share_C"], "%.4f"), num(a["de_TA_TAP"], "%+.4f")), ok(pa)),
        ("(б) «средняя скорость»", "Δe(S-TA − S-TAC) ≥ %s %%, Δe(S-TAX − S-TA1) ≥ %s %%" % (num(nm, "%g"), num(nm, "%g")), "Δe(TA − TAC) = %s %%; Δe(TAX − TA1) = %s %%" % (num(b["de_TA_TAC"], "%+.4f"), num(b["de_TAX_TA1"], "%+.4f")), ok(pb)),
        ("(в) «нулевой»", "Δe(X − S-TA1) ≥ %s %%, X ∈ {TA, TAC, TAX, TAP}" % num(nm, "%g"), "; ".join("%s %s %%" % (x, num(v, "%+.4f")) for x, v in c.items()), ok(pc))])
    L += ["`admitted` = %s (= (а) ∧ (б) ∧ (в) по правилу выше: %s)." % (s["admitted"], pa and pb and pc), ""]
    sd1, sdc, m1, mc = y["S.speed.share_1.sd"], y["S.speed.share_C.sd"], y["S.speed.share_1.mean"], y["S.speed.share_C.mean"]
    L += ["Разброс допуска: с. о. по повторам share_1 = %s, share_C = %s; с. о. среднего (÷ √%d) = %s и %s; порог %s ниже среднего на %s и %s с. о. среднего. Реализованная QLIKE (часть (е)) при R = %d неинформативна." % (
        num(sd1, "%.4f"), num(sdc, "%.4f"), R, num(sd1 / math.sqrt(R), "%.4f"), num(sdc / math.sqrt(R), "%.4f"), num(thr, "%g"), num((m1 - thr) / (sd1 / math.sqrt(R)), "%.1f"), num((mc - thr) / (sdc / math.sqrt(R)), "%.1f"), R), ""]
    L += tab(("сценарий", "share_1", "share_C") + tuple("Δe(%s), %%" % p.replace("_", " − ") for p in PAIRS), [(n, num(y["S.%s.share_1.mean" % sc], "%.4f"), num(y["S.%s.share_C.mean" % sc], "%.4f")) + tuple(num(y["S.%s.de.%s.mean" % (sc, p)], "%+.4f") for p in PAIRS) for sc, n in SC])
    L += ["(д) Выбор: S-TA в «скорости», доли α по сетке (состояние N: %s / %s / %s; E: %s / %s / %s для 0,01 / 0,02 / 0,05), среднее α_eff = %s. Параметры не называются восстановленными." % (
        *(num(y["S.speed.sel.TA.%s.a0.%s" % (st, a_)], "%.3f") for st in ("N", "E") for a_ in ("01", "02", "05")), num(y["S.speed.sel.TA.alpha_eff"], "%.4f")), ""]
    pw = d["t"]["power"]
    pw = pw[(pw["base"] == "S-RCK") & (pw["window"] == "D_M")].iloc[0]
    qb = float(d["t"]["table"].set_index("series").loc["S-RCK", "qlike"])
    mde = 100 * norm.ppf(1 - 0.05) * float(pw["sigma_lr"]) / math.sqrt(float(pw["n"])) / qb
    L += ["Ожидаемая мощность. На реальных экспертах (k = 1) цена календарной скорости g_1 = %s %% Q_or; если истина — S-TA, ожидаемый выигрыш над S-RCK Δe(TA − TA1) = %s %% Q_or. Оценка спецификации до счёта (разд. 11.3): ≈ %s %% QLIKE против порога обнаружения ≈ %s %%. Расчёт этого листа: σ_LR = %s, n = %d, наименьшая Δ с мощностью 0,5 при p = 0,05 (z(1 − α)·σ_LR/√n при α = 0,05, в %% QLIKE S-RCK, без поправки Холма) = %s %%; наблюдённая Δ = %s %%. Недостаточная мощность — не «улучшение невозможно»." % (
        num(y["A.g_1_pct.k1"], "%.4f"), num(y["S.real_speed.de.TA_TA1.mean"], "%+.4f"), d["est"][0], d["est"][1], num(float(pw["sigma_lr"]), "%.5f"), int(pw["n"]), num(mde, "%.3f"), num(float(pw["effect_pct"]), "%+.4f")), ""]
    return L


def sec_guard(d: dict) -> list:
    g = d["t"]["guard"]
    L = ["Пороги этапа S без изменений (`S_RCD_SPEC.md` разд. 7.3), к S-TA; набор А — к W5-G, набор Б — к S-RCK.", ""]
    L += tab(("набор", "id", "условие", "значение", "порог", "статус"), [(r["set"], r["id"], r["condition"], r["value"] if r["id"] in ("набор", "У6-R") else num(float(r["value"]), "%+.4f"), r["threshold"], "выполнено" if str(r["passed"]) == "True" else "не выполнено") for _, r in g.iterrows()])
    bad = g[(g["id"] != "набор") & (g["passed"].astype(str) != "True")]
    return L + ["Не выполнено: " + ("; ".join("%s %s (%s)" % (r["set"], r["id"], num(float(r["value"]), "%+.4f")) for _, r in bad.iterrows()) if len(bad) else "ничего") + ".", ""]


def sec_stat(d: dict) -> list:
    st, ev, rg = d["t"]["stats"], d["ev"], d["rg"]
    m = st[st["kind"] == "main"]
    L = ["Холм: N = %d (ключ `S.TA.registered`: %d + %d строк, registered_at %s), N_wide = %d, m = %d; N из своего ключа, не максимум по `S.*.registered` (класс № 178). DM Ньюи–Уэста NW-%d (NW-5 справочно), бутстрап: B = %d, блок %d, seed %d." % (
        ev["n_holm"], rg["n_base"], rg["n"] - rg["n_base"], rg["registered_at"], ev["n_holm_wide"], ev["m_family"], ev["lag_main"], ev["boot"], ev["boot_block"], ev["boot_seed"]), ""]
    L += tab(("база", "p бутстрап", "p DM NW-%d" % ev["lag_main"], "p DM NW-5", "p Холма m", "p Холма N", "p Холма N_wide", "p SPA (c)", "p StepM"), [(r["base"],) + tuple(num(r[c], "%.4g") for c in ("p_boot", "p_dm", "p_dm_lag5", "p_holm_m", "p_holm_N", "p_holm_Nwide", "p_spa_c", "p_stepm")) for _, r in m.iterrows()])
    sp = d["t"]["spa"]
    L += ["SPA и StepM (бенчмарк — база блока, кандидат S-TA; основной p — p_c Хансена):", ""] + tab(("блок", "бенчмарк", "t", "p_l", "p_c", "p_u", "p StepM"), [(f["block"], f["benchmark"], num(f["T"], "%.4f"), num(f["p_l"], "%.4g"), num(f["p_c"], "%.4g"), num(f["p_u"], "%.4g"), num(c["p_stepm"], "%.4g")) for _, f in sp[sp["kind"] == "family"].iterrows() for c in [sp[(sp["kind"] == "candidate") & (sp["block"] == f["block"])].iloc[0]]])
    mc = d["t"]["mcs"]
    L += ["MCS 90 %% по %d рядам:" % len(mc), ""] + tab(("ряд", "QLIKE", "p", "в MCS"), [(r["series"], num(r["mean_qlike"], "%.6f"), num(r["p"], "%.4g"), "да" if str(r["in_mcs"]) == "True" else "нет") for _, r in mc.iterrows()])
    pw = d["t"]["power"]
    L += ["Мощность (оценка, статус «разработочный результат»; σ_LR — долгосрочное с. о., лаг NW):", ""] + tab(("ряд", "база", "окно", "n", "σ_LR", "эффект, %", "n для p 0,05 / мощн. 0,5", "n для p 0,05 / мощн. 0,8"), [(r["series"], r["base"], r["window"], int(r["n"]), num(r["sigma_lr"], "%.5f"), num(r["effect_pct"], "%+.4f"), num(r["n_p05"], "%.0f"), num(r["n_p08"], "%.0f")) for _, r in pw.iterrows()])
    return L + ["Прочерк в колонках n: расчёт n не определён (наблюдённый эффект не в пользу S-TA или таблица оставила ячейку пустой).", ""]


def sec_not(d: dict) -> list:
    return ["Исследовательский результат на изученной истории: конструкция предложена после просмотра X1, NTP, W3, Б10, К2, N3.4, N3.6, S-RCK, S-RCD; результат — разработочный, не независимая проверка.",
            "Недостаточная мощность не означает «улучшение невозможно»: при p Холма ≥ 0,05 вывод — «не подтверждено», а не отсутствие эффекта; равенство качества не утверждается.",
            "Результат не вывод о бесполезности часов активности вообще: проверена одна конструкция (скорость обновления доверия S-RCK по обороту) при замороженных C, β, m, M, s.",
            "S-RCK не заменяется без решения владельца (класс A). Победы по годам и минимум QLIKE среди рядов не заменяют общую цель; изменение α, π или прогноза само по себе не доказывает пользу.",
            "Синтетическая истина — сама рекурсия S-TA: допуск показывает, что процедура восстанавливает такую истину и не даёт ложного выигрыша, но не проверяет другие формы связи доверия с активностью. Прецедент W3: онлайн-схемы доверия по закрытым парам до сих пор не превосходили X1.", ""]


def sec_dev(d: dict) -> list:
    return ["- " + x for x in DEVS] + [""]
