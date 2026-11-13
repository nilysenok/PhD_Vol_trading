"""S-IV-DOC, разделы 5–11 отчёта: статистика (DM, Холм, SPA, MCS, мощность), синтетика допуска и абляций (раздельно), связь со статусом R, параметры (описательно), ограничения, следующий шаг, раздел допуска (IV-DEC-0).
Числа — из `S_IV_*.csv` и ключей CHECKPOINT; здесь ни одного вписанного результата. Только чтение."""
from __future__ import annotations

import pandas as pd

from models_v2.s18.iv_doc_s1 import verdict
from models_v2.s18.z_doc_fmt import ci, md, pv, sgn

SC = (("strong", "сильный (0,10)"), ("real", "реальный (0,05)"), ("null", "нулевой"), ("strong_stress", "сильный, шум W.G6"), ("null_stress", "нулевой, шум W.G6"))
R_OPT = "R_OPTIMALITY.md"


def stats_lines(t: dict, cp: dict) -> list:
    st, k = t["stats"], cp["S.IV.registered"]
    m = st[st["kind"] == "main"]
    L = ["Холм с N своей регистрации (`S.IV.registered`): N = %d, N_wide = %d, m = 10; DM Ньюи–Уэста NW-8 (NW-5 справочно); бутстрап — блок 20, B = 10 000, seed 0." % (k["n"], k["n_wide"]), "",
         "| база | Δ, % [90 %] | p DM NW-8 | p DM NW-5 | p Холма (m) | p Холма (N) | p Холма (N_wide) | p SPA | вывод кодом |", "|---|---|---|---|---|---|---|---|---|"]
    L += ["| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (r["base"], ci(r["delta_pct"], r["lo90"], r["hi90"]), pv(r["p_dm"]), pv(r["p_dm_lag5"]), pv(r["p_holm_m"]), pv(r["p_holm_N"]), pv(r["p_holm_Nwide"]), pv(r["p_spa_c"]), verdict(r["delta_pct"], r["p_holm_N"], r["p_spa_c"], r["base"])) for _, r in m.iterrows()]
    a = st[st["kind"] == "active"]
    L += ["", "Общее активное окно (с 2020-08-04; справочно): " + "; ".join("%s: n = %d, Δ %s %%" % (r["hypothesis"], r["n"], sgn(r["delta_pct"])) for _, r in a.iterrows()), ""]
    return L + spa_lines(t["spa"]) + mcs_lines(t["mcs"]) + power_lines(t["power"])


def spa_lines(s: pd.DataFrame) -> list:
    L = ["SPA и StepM (основной p — p_c Hansen):", "", "| блок | бенчмарк | кандидат(ы) | p SPA (p_c) | t | p StepM | отвергнут StepM |", "|---|---|---|---|---|---|---|"]
    fam = s[s["kind"] == "family"].set_index("block")
    for _, r in s[s["kind"] == "candidate"].iterrows():
        L.append("| (%s) | %s | %s | %s | %s | %s | %s |" % (r["block"], r["benchmark"], r["candidates"], pv(fam.loc[r["block"], "p_c"]), sgn(r["t_stat"]), pv(r["p_stepm"]), "да" if bool(r["stepm_reject"]) else "нет"))
    return L + [""]


def mcs_lines(m: pd.DataFrame) -> list:
    return ["MCS 90 % (12 рядов):", "", md(m.assign(in_mcs=["да" if b else "нет" for b in m["in_mcs"]]), {"series": "%s", "mean_qlike": "%.6f", "p": "%.4f", "in_mcs": "%s", "n_used": "%d"}), ""]


def power_lines(p: pd.DataFrame) -> list:
    L = ["Мощность — **разработочный результат**, оценка (σ_LR разности, наблюдаемый эффект, число пар для мощности 0,5 и 0,8; при эффекте −1 % — столбцы «гип. 1 %»):", "", "| ряд | база | окно | n | σ_LR | эффект, % | n p<0,05 | n p<0,08 | n гип. 1 % (0,5) | n гип. 1 % (0,8) |", "|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: "—" if pd.isna(x) else "%.0f" % x
    L += ["| %s | %s | %s | %d | %.5f | %s | %s | %s | %s | %s |" % (r["series"], r["base"], r["window"], r["n"], r["sigma_lr"], sgn(r["effect_pct"]), f(r["n_p05"]), f(r["n_p08"]), f(r["n_p05_hyp1pct"]), f(r["n_p08_hyp1pct"])) for _, r in p.iterrows()]
    return L + [""]


def syn_table(sy: dict, vs: tuple, cols: tuple) -> str:
    h = ["| сценарий |"] + [" %s %s |" % (v, c) for v in vs for c in cols]
    rows = []
    for s, nm in SC:
        cells = [sy.get("S.%s.%s.%s" % (s, v, c)) for v in vs for c in cols]
        if any(x is not None for x in cells):
            rows.append("| %s | %s |" % (nm, " | ".join("—" if x is None else "%+.4f" % x for x in cells)))
    return "\n".join(["".join(h), "|" + "---|" * (1 + len(vs) * len(cols))] + rows)


def syn_lines(sy: dict, cp: dict) -> list:
    k = cp["S.IV.SYN"]
    a, v = k["a_vals"], k["v_vals"]
    L = ["Допуск IV-SYN (разд. 6; пороги объявлены до счёта, не менялись): (а) доля выигрыша оракула %.4f при пороге %.2f, Δ(S-IV − S-IVC) %s %%, Δ(S-IV − S-IVP) %s %% — %s; (в) нулевой сигнал: Δ(S-IV − S-IVC) %s %%, Δ(S-IVP − S-IVC) %s %% при пороге %s %% — %s. Допуск к расчёту: %s." % (
        a["share"], k["share_min"], sgn(a["d_ivc"]), sgn(a["d_ivp"]), "пройден" if k["a"] else "не пройден", sgn(v["d_ivc"]), sgn(v["d_ivp"]), sgn(k["null_min_pct"]), "пройден" if k["v"] else "не пройден", "да" if k["admitted"] else "нет"),
        "Шум допуска — «калиброванный» (↺ в `S_IV_SPEC.md`); шум W.G6 — диагностика «стресс». Δ — к S-IVC, %%; share — доля выигрыша оракула; adm — доля активных месяцев с θ ≠ 0; min u* — реальный %.4f, сильный %.4f." % (k["umin_real"], k["umin_strong"]), ""]
    L += ["**Калибровка (уровень a)** — S-IV против S-IV без калибровки (IVnoA):", "", syn_table(sy, ("IV", "IVnoA"), ("dq_pct", "share")), "",
          "**Регуляризация** — λ = 0 без правила выбора (IVl0):", "", syn_table(sy, ("IV", "IVl0"), ("dq_pct", "adm")), "",
          "**Правило выбора** — λ = 0,3 без правила (IVfix) и «среднее по блокам» (IVmean):", "", syn_table(sy, ("IV", "IVfix", "IVmean"), ("dq_pct", "share")), "",
          "**Нулевой сигнал** (θ* = 0) — ложный выигрыш S-IV, S-IVP, S-IVL:", "", syn_table(sy, ("IV", "IVP", "IVL"), ("dq_pct", "adm")), "",
          "**Параметры на синтетике** (диагностика (б); как оценка параметров не используется): ‖θ̂ − θ*‖/‖θ*‖, покрытие 90 % и число повторов n_param:", "", syn_table(sy, ("IV", "IVl0"), ("param_relerr", "cover90", "n_param")), ""]
    return L


def link_lines(t: dict) -> list:
    sh = t["dec"][t["dec"]["id"] == "показ"].set_index("condition")["value"]
    c = float(sh["Δ(S-IVC к S-RCK), % — цена закрепления уровня в R"])
    return ["Что оценивает R — `%s`, разд. 3 (относительная форма при закреплённом уровне; в C-K — π-взвешенно); это не пересказывается здесь." % R_OPT,
            "Что показал IV на D_M: Δ(S-IVC к S-RCK) = %s %% (S-IVC — IV без условной части, уровень свободен); доля месяцев с θ ≠ 0 и Δ к S-IVC, S-IVP — в разд. 3 и 5. Выводы о R сверх этих чисел не делаются." % sgn(c), ""]


def params_lines(pr: pd.DataFrame) -> list:
    L = ["Описательно, без интерпретации (разд. 6 (б)); S-IV, квантили по активным месяцам:", "", "| параметр | q05 | q50 | q95 |", "|---|---|---|---|"]
    q = pr[(pr["variant"] == "S-IV") & (pr["kind"] == "param_q")].pivot(index="item", columns="key", values="value")
    L += ["| %s | %s | %s | %s |" % (i, sgn(r["q05"]), sgn(r["q50"]), sgn(r["q95"])) for i, r in q.iterrows()]
    o = pr[(pr["variant"] == "S-IV") & (pr["kind"] != "param_q")]
    return L + ["", "Прочее (S-IV): " + "; ".join("%s %s = %.6g" % (r["kind"], r["item"], r["value"]) for _, r in o.iterrows()), ""]


def dec0_lines(cp: dict, text: str) -> list:
    k = cp.get("S.IV.SYN", {})
    return ["Допуск IV-SYN не пройден — реальный счёт не запускался (IV-DEC-0). %s" % text, "(а): %s; (в): %s; допуск: %s." % (k.get("a_vals"), k.get("v_vals"), k.get("admitted")), "Решение — владелец (класс A); пороги не менялись.", ""]
