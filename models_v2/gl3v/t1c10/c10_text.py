"""T1 цикл 10: тексты отчётов C10_DEV.md и C10_FULL.md из таблиц снимка (`docs/otchety/gl3v/T1/C10/*.csv`, `decision.json`, `inputs.json`); живой реестр и живой FIX не читаются (№ 178/215).
Все числа — из таблиц; в тексте генератора чисел нет (№ 172)."""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.kal import render
from . import c10_spec as S

f4, f2 = render._f, (lambda x: render._f(x, 2))
yn = lambda b: "да" if bool(b) else "нет"  # noqa: E731
NAMES = {"RS1": "HAR-J + знаковая доля полувариаций s_d", "Q1": "HAR-J + ln RV_d·√rkurt_d (HARQ)", "RSQ": "HAR-J + s_d и ln RV_d·√rkurt_d", "CL": "контроль: только уровень (КЛ3)",
         "J1a": "блок скачков: один столбец ln J_t", "J1b": "блок скачков: доля скачка за месяц ΣJ/ΣRV (22 дня)", "K1": "h5: ln F = ln ŷ + σ̂²/2 внутри модели", "E1": "h5: общий коэффициент при ln RV_w + ln RV_m",
         "Z.K1E1": "h5: K1 вместе с E1"}
NOTE = ("Статус: **исследовательский результат, {w}**, после аудита; окно 2022–2025 в циклах 1–9 просмотрено (толкование (70)). Карточка `CARD.md` sha {c}, код sha {k}. "
        "База h = 22 — B0 = FINAL (КЛ0), база h = 5 — точная (FINAL + КЛ1). Снижение положительное, если вариант лучше базы. Отложенная выборка (≥ 2026-03-02) не читалась.")


def _t(name: str) -> pd.DataFrame:
    return pd.read_csv(S.DOCS / name)


def _fails(r) -> str:
    bad = [n for n, ok in (("(24) снижение", r["rel_pct"] >= 0.5), ("(24) лет лучше", r["years_better"] >= 3), ("(24) p DM", r["dm_p1"] < 0.10), ("лучше CL", r["beats_CL"]), ("лучше CM", r["beats_CM"]),
                           ("p перестановок", r["perm_ok"]), ("лучше частей", r["abl_ok"])) if not ok]
    return "; ".join(bad) or "—"


def _input_table(i: pd.DataFrame) -> list:
    r = i.iloc[0]
    keys = [k for k in i.columns if not k.startswith("nest_")]
    return ["| показатель | значение |", "|---|---|"] + [f"| {k} | {r[k]} |" for k in keys]


def _decision() -> dict:
    return json.loads((S.DOCS / "decision.json").read_text(encoding="utf-8"))


def dev_text() -> str:
    inp, v, st, kl, yr, rg = (_t(n) for n in ("dev_inputs.csv", "dev_variants.csv", "dev_simp.csv", "dev_kl.csv", "dev_simp_years.csv", "dev_reg.csv"))
    co, dec = _t("dev_coef.csv"), _decision()
    L = ["# C10_DEV — T1 цикл 10, HAR-J h = 22 и h = 5 (dev)", "", "## 1. Проверка входа (первая строка журнала)", "",
         NOTE.format(w="разработка (dev, t⁺ ≤ 31.12.2021, шкала О, М17)", c=dec["card_sha"][:12], k=dec["code_sha"][:12]), ""] + _input_table(inp)
    nest = {c[5:]: inp.iloc[0][c] for c in inp.columns if c.startswith("nest_")}
    L += ["", "Вложение в FINAL (RS⁺ = RS⁻ = RV/2, rkurt = 0): максимум |ln F − ln F_B0| по вариантам: " + "; ".join(f"{k} {x}" for k, x in nest.items()) + ".", "",
          f"## 2. Что считалось", "", f"Зарегистрировано пар dev до счёта: {len(rg)} (по горизонтам: " + ", ".join(f"h = {h}: {n}" for h, n in rg.groupby('h').size().items()) + "); "
          f"сочетание Z.K1E1 {'считалось' if dec['h5']['z_run'] else 'не считалось (условие — оба одиночных принятых; K1 или E1 не принят)'}. Seed контроля CU {dec['select']['seed']}, дат на сетке лагов {dec['select']['n_dates_grid']}, "
          "комиссий в расчёте нет (прогноз волатильности).", "", "## 3. Улучшение h = 22: RS1, Q1, RSQ против B0 и контроли", "",
          "| вариант | что делает | М17 dev | М17 B0 | снижение % | лет лучше | p DM | М17 CL | М17 CM | CU мин/мед/макс | p перест. | принят | не выполнено |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in v.iterrows():
        if r["variant"] in S.SELECT:
            L.append(f"| {r['variant']} | {NAMES[r['variant']]} | {f4(r['M17'])} | {f4(r['M17_KL0'])} | {f2(r['rel_pct'])} | {r['years_better']} | {f4(r['dm_p1'])} | {f4(r['M17_CL'])} | {f4(r['M17_CM'])} | "
                     f"{f4(r['ctrl_min'])}/{f4(r['ctrl_median'])}/{f4(r['ctrl_max'])} | {f4(r['p_perm'])} | {yn(r['accepted'])} | {_fails(r)} |")
        else:
            L.append(f"| {r['variant']} | {NAMES.get(r['variant'], 'контроль цикла 9: механизм разрушен, уровень варианта сохранён')} | {f4(r['M17'])} | {f4(r['M17_KL0'])} | {f2(r['rel_pct'])} | {r['years_better']} | {f4(r['dm_p1'])} | — | — | — | — | — | — |")
    acc = [r["variant"] for _, r in v.iterrows() if r["variant"] in S.SELECT and str(r["accepted"]) == "True"]
    L += ["", f"Принятые варианты улучшения: {', '.join(acc) or 'нет'}.", "", "Коэффициенты добавок на последнем шаге (b8 — s_d или ln RV_d·√rkurt_d; b9 — второй столбец RSQ):", "", "| вариант | шаг | пар в обучении | b8 | b9 |", "|---|---|---|---|---|"]
    last = co.sort_values("step").groupby("variant").tail(1)
    L += [f"| {r['variant']} | {r['step']} | {r['n_train']} | {f4(r['b8'])} | {f4(r['b9']) if 'b9' in co.columns else '—'} |" for _, r in last.iterrows()]
    L += ["", "## 4. Упрощение по (42): блок скачков 5 → 1 (h = 22) и h = 5", "", "| кандидат | что делает | h | КЛ | параметров | компонентов | М17 кандидат | М17 база | потеря % | верхняя 90 % | (а) | (б) | прошёл | лет не хуже | бумаг не хуже |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['cand']} | {NAMES[r['cand']]} | {r['h']} | {r['selected_kl']} | {r['params']} | {r['components']} | {f4(r['m17_simple'])} | {f4(r['m17_exact'])} | {f2(r['loss_pct'])} | {f2(r['upper90_pct'])} | "
          f"{yn(r['cond_a'])} | {yn(r['cond_b'])} | {yn(r['passed'])} | {r['years_ok']}/{r['n_years']} | {r['tickers_ok']}/{r['n_tickers']} |" for _, r in st.iterrows()]
    rec = dec["j1"]["recommended"]
    L += ["", f"Рекомендация h = 22 по (43) (параметры → компоненты → М17 dev): {rec['cand'] if rec else 'нет прошедших'}; рекомендация h = 5 (среди прошедших и Cjfe + КЛ1): {dec['h5']['recommended']['cand']}.",
          "", "Выбор КЛ (правило (24)/(37) на собственном ряде, только dev): принятые строки —", ""]
    ks = kl[kl["accepted"].astype(str) == "True"]
    L += [f"- {r['cand']}: {r['variant']} (снижение {f2(r['rel_pct'])} %, лет лучше {r['years_better']}, p DM {f4(r['dm_p1'])})" for _, r in ks.iterrows()] or ["- ни одна КЛ не принята ни у одного кандидата (КЛ0)"]
    L += ["", "М17 dev по годам даты прогноза (кандидат / база):", "", "| кандидат | год | кандидат | база |", "|---|---|---|---|"]
    L += [f"| {r['cand']} | {r['year']} | {f4(r['m17'])} | {f4(r['m17_base'])} |" for _, r in yr.iterrows()]
    L += ["", "## 5. Оговорки и отступления", "",
          "- ↺ Поле `select.accepted` в `decision.json` содержит имена контролей (в таблице у них нет флага принятия, пустое значение прочитано как «истина»); потребитель (`c10_full.todo`) принимает только варианты RS1, Q1, RSQ — тест `test_todo_takes_only_accepted_variants_and_keeps_kl_from_decision`. "
          "Код после регистрации не правился (sha кода в реестре совпадает с запуском); исправление — в следующем цикле. Принятые варианты улучшения см. раздел 3.",
          "- ↺ Перед регистрацией выполнен пробный прогон `run_dev` на копии реестра и во временных каталогах, чтобы поймать падения кода; результаты не печатались и не просматривались, каталог удалён.",
          "- Устойчивость (годы, бумаги) — графа рядом, порога нет (толкование (42)); E1 по годам и бумагам лишь не хуже базы в пределах правила, не лучше.",
          "- Цель по М17 (h = 22: " + f"{S.GOAL[22]:.3f}" + ", h = 5: " + f"{S.GOAL[5]:.3f}" + ") относится к full; на dev не сверяется.", "",
          "## 6. Файлы", "", "`dev_inputs.csv`, `dev_variants.csv`, `dev_draws.csv`, `dev_years.csv`, `dev_tick.csv`, `dev_coef.csv`, `dev_simp.csv`, `dev_kl.csv`, `dev_simp_years.csv`, `dev_simp_tick.csv`, `dev_reg.csv` (снимок реестра), "
          "`decision.json`, `inputs.json`; ряды — `data/regen/gl3v/T1/T1c10.*.dev.h*.parquet`.", ""]
    return "\n".join(L)


def full_text() -> str:
    r, y, rg, inp = (_t(n) for n in ("full_simp_rows.csv", "full_simp_years.csv", "full_reg.csv", "full_inputs.csv"))
    dec = _decision()
    L = ["# C10_FULL — T1 цикл 10 (full, принятые на dev)", "", NOTE.format(w="оценка принятых на dev на full 2017–2025 (потолок, в диссертацию не идёт; решение принято на dev)", c=dec["card_sha"][:12], k=dec["code_sha"][:12]), "",
         f"Зарегистрировано пар full до счёта: {len(rg)}; КЛ взята из `decision.json`, на full не выбиралась.", "",
         "| кандидат | что делает | h | КЛ | М17 full | М17 база | снижение % | цель | цель достигнута | p DM | лет не хуже | бумаг не хуже |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {a['cand']} | {NAMES[a['cand']]} | {a['h']} | {a['kl']} | {f4(a['m17_full'])} | {f4(a['m17_base_full'])} | {f2(a['rel_pct'])} | {f4(a['goal'])} | {yn(a['goal_met'])} | {f4(a['dm_p1'])} | "
          f"{a['years_ok']}/{a['n_years']} | {a['tickers_ok']}/{a['n_tickers']} |" for _, a in r.iterrows()]
    L += ["", "М17 full по годам даты прогноза (кандидат / база):", "", "| кандидат | год | кандидат | база |", "|---|---|---|---|"]
    L += [f"| {a['cand']} | {a['year']} | {f4(a['m17'])} | {f4(a['m17_base'])} |" for _, a in y.iterrows()]
    L += ["", "Вход full (rv ≤ 0 заменён последним положительным, Д4):", ""] + _input_table(inp)
    L += ["", "Оговорки: 2022 год даёт основную долю М17 full у всех строк (см. таблицу по годам); эффект на full — оценка принятого на dev, число не выбирает вариант.", ""]
    return "\n".join(L)
