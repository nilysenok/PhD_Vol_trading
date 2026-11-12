"""S-T-DOC: разделы 8–11 отчёта `S_TL_REPORT.md`: параметры (описательно, W.G6), стоимость, ограничения, следующий шаг. Числа — из таблиц, ключей CHECKPOINT и времён файлов."""
from __future__ import annotations

import datetime as dt
import json

from models_v2.s18.t_doc_fmt import REP, ROOT, f6, g, pct, table, tm
from models_v2.s18.t_doc_s2 import TS, dm_cap

FMT = "%d.%m.%Y %H:%M:%S"


def val(s, kind: str, item: str, key=None):
    r = s[(s["kind"] == kind) & (s["item"] == item)]
    if key is not None:
        r = r[r["key"] == key]
    return r["value"].iloc[0]


def param_cells(s) -> tuple:
    lam = "; ".join("λ* = %s: %d" % (r["item"], float(r["value"])) for _, r in s[s["kind"] == "lam"].iterrows())
    bound = "; ".join("%s %s: %d" % (r["item"], r["key"], float(r["value"])) for _, r in s[s["kind"] == "at_bound"].iterrows())
    pq = s[s["kind"] == "param_q"]
    est = "; ".join("%s: %s / %s / %s" % (n, *(g(pq[(pq["item"] == n) & (pq["key"] == q)]["value"].iloc[0]) for q in ("q05", "q50", "q95"))) for n in dict.fromkeys(pq["item"]))
    return lam, bound, est


def params_table(p) -> str:
    rows = []
    for v in TS:
        s = p[p["variant"] == v]
        lam, bound, est = param_cells(s)
        rows.append([v, int(float(val(s, "months", "active"))), int(float(val(s, "months", "theta_zero"))), g(val(s, "months", "share_theta_nonzero")), lam,
                     "%s [%s; %s]" % (g(val(s, "clip", "c_median")), g(val(s, "clip", "c_min")), g(val(s, "clip", "c_max"))), g(val(s, "clip", "m_median")), g(val(s, "clip", "kappa_median")),
                     int(float(val(s, "l0", "median"))), bound, est])
    return table(["ряд", "активных мес.", "мес. с δ = 0 (θ = 0)", "доля мес. с δ ≠ 0", "λ* по месяцам", "c: медиана [min; max]", "m (медиана)", "κ (медиана)", "параметров", "на границе", "оценки q05 / q50 / q95"], rows)


def sel_table(sel) -> str:
    rows = []
    for v in TS:
        s = sel[sel["variant"] == v]
        rows.append([v, len(s), s["refit_R"].min(), s["refit_R"].max(), int(s["n_train"].min()), int(s["n_train"].max())])
    return table(["ряд", "переоценок", "первая", "последняя", "пул min", "пул max"], rows)


def section8(t: dict) -> list:
    p, f = t["params"], t["params"][t["params"]["variant"] == "feat"]
    note = p[p["kind"] == "note"]["key"].iloc[0]
    return ["## 8. Параметры (только описание; пометка W.G6 (б) красный — δ̂ не называются восстановленными)",
            "Параметры S-RCK заморожены; обучались только δ (S-RCKT, S-RCKTp, S-RCKTs: 2; S-RCKT0: 1) и θ (S-RCDT: 2) по процедуре R. Строки месяцев — `S_TL_SEL.csv` (%d строк, `refit_R` = первый торговый день месяца, включение с |P| ≥ 630)." % len(t["sel"]),
            "Признак z_L на D_M (%s): дат %s, лаговых нулей (ячеек) %s, нижних границ z_L %s." % (dm_cap(t), g(val(f, "zL", "n_dates_D_M")), g(val(f, "zL", "n_lag0_D_M")), g(val(f, "zL", "n_floor_D_M"))),
            "Пометка из `S_TL_PARAMS.csv`: %s." % note, params_table(p), "", "Месячные переоценки:", sel_table(t["sel"]), ""]


def secs(a: str, b: str) -> float:
    return (dt.datetime.strptime(b, FMT) - dt.datetime.strptime(a, FMT)).total_seconds()


def section9(cp: dict) -> list:
    d = ROOT / "data/regen/harj_struct/T"
    ps = sorted((d / n).stat().st_mtime for n in ("rckt.parquet", "rcktp.parquet", "rckts.parquet", "rckt0.parquet", "rcdt.parquet"))
    reg, ev = cp["S.T.registered"]["registered_at"], cp["S.T.eval"]
    cost = json.loads((ROOT / "data/regen/harj_struct/R/cost.json").read_text(encoding="utf-8"))
    return ["## 9. Стоимость",
            "Времена — по часам машины (время записи файлов и ключей), не замер CPU:",
            "- C0: ключ `S.T.C0` — %s; регистрация (5 строк, одна метка) — %s; ключ `S.T.eval` — %s; переименование выходов — %s." % (cp["S.T.C0"]["written_at"], reg, ev["written_at"], ev["amended"]["at"]),
            "- Пять рядов записаны %s…%s; от регистрации до последнего ряда — %.0f с (оценка спецификации: ≤ 1 мин на ряд); от последнего ряда до ключа оценки — %.0f с." % (tm(ps[0]), tm(ps[-1]), ps[-1] - dt.datetime.strptime(reg, FMT).timestamp(), dt.datetime.strptime(ev["written_at"], FMT).timestamp() - ps[-1]),
            "- Ориентир спецификации: проход S-RCK — %s с (`R/cost.json`). Новых данных, сети и ключей бирж не использовано." % cost["rck"], ""]


def lt(passed) -> str:
    return "ниже" if str(passed) == "True" else "не ниже"


def best_period(y, base: str) -> str:
    r = y[(y["series"] == "S-RCKT") & (y["base"] == base) & (y["kind"] == "period")]
    return str(r.loc[r["contrib_pct"].idxmin(), "period"])


def conc_summary(c, y, base: str) -> str:
    s = c[(c["series"] == "S-RCKT") & (c["base"] == base) & (c["item"] == "summary")].set_index("key")["value"]
    return "лет с улучшением %s из %s; доля лучшего периода (%s) в сумме улучшений %s" % (g(s["years_with_gain"]), g(s["periods"]), best_period(y, base), pct(s["share_best_year"]))


def section10(t: dict, cp: dict) -> list:
    d, s, pw = t["dec"].set_index("id"), t["stats"], t["power"]
    m = s[(s["kind"] == "main") & (s["base"] == "S-RCK")].iloc[0]
    n05 = pw[(pw["series"] == "S-RCKT") & (pw["base"] == "S-RCK") & (pw["window"] == "D_M")]["n_p05"].iloc[0]
    return ["## 10. Ограничения",
            "- Исследовательский результат на раскрытой истории, не OOS; гипотеза выбрана после просмотра S-C, S-R, S-RCD, Б10; цифры — разработочные (потолок), не итоговые.",
            "- Основной Δ к S-RCK = %s %% (90 %% [%s; %s]), p Холма %s, p SPA (а) %s; наблюдаемый эффект при σ_LR таблицы мощности требует около %s пар для мощности 0,5, доступно %d. Отсутствие значимой разницы не доказывает отсутствия эффекта." % (f6(m["delta_pct"]), f6(m["lo90"]), f6(m["hi90"]), g(m["p_holm_N"]), g(m["p_spa_c"]), g(n05), int(m["n"])),
            "- Контроли: S-RCKT %s по QLIKE, чем А1b (Δ %s %%), и %s, чем А2 (Δ %s %%); связь выигрыша с порядком баров этими контролями не показана." % (lt(d.loc["T против А1b", "passed"]), v6x(d.loc["T против А1b", "value"]), lt(d.loc["T против А2", "passed"]), v6x(d.loc["T против А2", "value"])),
            "- Концентрация: к S-RCK — %s; к А1 — %s." % (conc_summary(t["conc"], t["years"], "S-RCK"), conc_summary(t["conc"], t["years"], "S-RCKTp")),
            "- W.G6 (б) красный (раздел 0): δ̂ — диагностика; слой доверия и приближение «заморожен π» (разд. 12.3 спецификации): реакция слоя показана в разделе 7.",
            "- Механическая подгонка двух лаговых регрессоров около 2/n_cov доли p; перестановка А1 сохраняет её лишь в среднем.",
            "- Выбор по минимуму QLIKE и замена общей цели победами по годам не производились; S-RCK не заменяется без решения владельца (Ж-259).", ""]


def v6x(x) -> str:
    return f6(float(x))


def section11(t: dict) -> list:
    d = t["dec"]
    return ["## 11. Следующий шаг",
            "- Направление **не закрыто** (Ж-262: отсутствие улучшения в отдельном эксперименте не означает закрытия направления).",
            "- T-DEC-%s: решение по S-RCKT и по замене S-RCK — за владельцем (класс A); до решения S-RCK остаётся кандидатом." % g(d[d["id"] == "T-DEC"]["value"].iloc[0]),
            "- Любое продолжение (иная форма лаговой передачи, иное окно лага, другой источник фактора) — отдельная предрегистрация и регистрация до счёта; параметры этого пилота после просмотра результата не меняются."]
