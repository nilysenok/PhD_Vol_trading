"""T1 цикл 11: тексты отчётов C11_DEV.md и C11_FULL.md из таблиц снимка (`docs/otchety/gl3v/T1/C11/*.csv`, `decision.json`); живой реестр, живой FIX и sha живого кода не читаются (№ 178/215/230 а).
Все числа результатов — из таблиц; в тексте генератора чисел результатов нет (№ 172)."""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.kal import render
from . import c11_spec as S

f4, f2 = render._f, (lambda x: render._f(x, 2))
yn = lambda b: "да" if str(b) in ("True", "1", "1.0") else "нет"  # noqa: E731
FORM = {"D1": ("J1b + обучение на закрытых парах + уровень c_Y", "ln F = α_i + x′β, МНК, пул diss", "ln F = α_i + x′β + ln c_Y, МНК, пул closed (t⁺ ≤ 31.12.(Y−1))"),
        "P3": ("двухскоростная панель: свободный член бумаги по последним парам", "α_i из МНК пула (diss)", "β — МНК-FE пула closed; α_i = среднее ln y − x′β по последним N_I парам бумаги"),
        "Q1": ("оценка по QLIKE (гамма-GLM, обрезка отношений)", "МНК по ln(y + 1e-10)", "IRLS: z = m + min(y/μ, Q_q) − 1, θ ← lstsq(Z, z)"),
        "L1": ("RQC: устойчивая калибровка B0", "F = F_B0", "F = F_B0·a_d, ln a — EWMA обрезанных y/F, шаг ≤ ρ за сессию"),
        "G3": ("свободный член групп бумаг (упрощение)", "α_i (17 свободных членов)", "α_{g(i)}, три группы по терцилям среднего ln y"),
        "D0": ("диагностика: только момент обучения (closed)", "пул diss", "пул closed"), "JL": ("диагностика: только уровень c_Y (diss)", "ln F", "ln F + ln c_Y"),
        "J1b": ("справочно: рекомендованная простая C10", "блок скачков из 5 столбцов", "доля скачка за месяц ΣJ/ΣRV")}
NAMES = {k: v[0] for k, v in FORM.items()} | {"CL": "контроль: только уровень (КЛ3)", "REF.KL6b": "опорный ряд: B0 × КЛ6b"}
CLOSED = [("скользящие окна 1–5 лет (K4-R1…R5), взвешивание по возрасту (EW2, EW4) — П23", "`T1/C1/C1_DEV.md`, `T1/C2/C2_DEV.md`, `T1/S7/S7_CARD.md`", "хуже расширяющегося окна, не принято"),
          ("окно 4 года вместе с долгими компонентами (G1)", "`T1/C8/C8_DEV.md`", "не принято"), ("слой калибровки КЛ1–КЛ6b (на h = 22 КЛ6b ухудшает М17 dev), K3a–f, R1–R3, A1, A2, CL", "`KAL/KAL_DEV.csv`, `T1/C8/ANALIZ.md`", "не приняты"),
          ("оценка по QLIKE без обрезки (K7a) — отличие от Q1 этого цикла: обрезка отношений на Q₀,₉₉", "`T1/C2/C2_DEV.md`", "хуже на h = 22, не принято"), ("год Y−1 в обучении (K2)", "`T1/C1/C1_DEV.md`", "не принято"),
          ("скользящее окно «не проще» (число гиперпараметров растёт)", "`T1/S2/S2_CARD.md`, `T1/S3/S3_CARD.md`, `T1/S4/S4_CARD.md`", "не считалось по карточкам")]
SRC_ROOT = "docs/otchety/gl3v/"  # пути источников — относительно этого каталога
NOTE = ("Статус: **исследовательский результат, {w}**, после аудита; выбор только на dev (толкование (70)), full — просмотр принятого. Карточка `CARD.md` sha {c}, код sha {k} (из записи расчёта `decision.json`). "
        "База — B0 = FINAL h = 22 (КЛ0); опорная простая — J1b. Снижение положительное, если ряд лучше базы. Отложенная выборка (≥ 2026-03-02) не читалась.")


def _t(name: str) -> pd.DataFrame:
    return pd.read_csv(S.DOCS / name)


def _decision() -> dict:
    return json.loads((S.DOCS / "decision.json").read_text(encoding="utf-8"))


def _fails(r) -> str:
    bad = [n for n, ok in (("(24) снижение", r["rel_pct"] >= 0.5), ("(24) лет лучше", r["years_better"] >= 3), ("(24) p DM", r["dm_p1"] < 0.10), ("лучше CL", yn(r["beats_CL"]) == "да"),
                           ("лучше CM", yn(r["beats_CM"]) == "да"), ("p перестановок", yn(r["perm_ok"]) == "да"), ("абляция", yn(r["abl_ok"]) == "да")) if not ok]
    return "; ".join(bad) or "—"


def _row(r, ctrl: bool) -> str:
    base = f"| {r['variant']} | {NAMES.get(r['variant'], 'контроль: механизм разрушен, средний сдвиг уровня сохранён' if r['variant'].startswith('CM') else '')} | {f4(r['M17'])} | {f4(r['M17_KL0'])} | {f2(r['rel_pct'])} | {r['years_better']} | {f4(r['dm_p1'])} |"
    if ctrl or pd.isna(r.get("p_perm")):
        return base + " — | — | — | — | — | — | — |"
    return (base + f" {f4(r['M17_CL'])} | {f4(r['M17_CM'])} | {f4(r['ctrl_min'])}/{f4(r['ctrl_median'])}/{f4(r['ctrl_max'])} | {f4(r['p_perm'])} | {r['abl_vs']} | {yn(r['accepted'])} | {_fails(r)} |")


def dev_text() -> str:
    inp, v, st, kl, yr, rg, ye = (_t(n) for n in ("dev_inputs.csv", "dev_variants.csv", "dev_simp.csv", "dev_kl.csv", "dev_simp_years.csv", "dev_reg.csv", "dev_years.csv"))
    dec, i0 = _decision(), inp.iloc[0]
    L = ["# C11_DEV — T1 цикл 11, HAR-J h = 22 (dev): альтернативная параметризация, калибровка, функция потерь", "", NOTE.format(w="разработка (dev, t⁺ ≤ 31.12.2021, шкала О, М17)", c=dec["card_sha"][:12], k=dec["code_sha"][:12]), "",
         "## 1. Вход и вложения (первая строка журнала шага)", "", "| показатель | значение |", "|---|---|"] + [f"| {k} | {i0[k]} |" for k in inp.columns if not k.startswith("nest_")]
    L += ["", "Вложения: выключенный механизм даёт ряд основы (максимум |ln F − ln F_основы|; допуск в скобках):", "", "| проверка | максимум | допуск |", "|---|---|---|"]
    L += [f"| {k} | {i0['nest_' + k]} | {t} |" for k, t in S.NEST_TOL.items()]
    L += ["", "## 2. Что считалось", "", f"Зарегистрировано пар dev до счёта: {len(rg)}. Seed контроля CU {dec['select']['seed']}, дат на сетке лагов {dec['select']['n_dates_grid']}, лагов {S.N_DRAWS}. Комиссий в расчёте нет (прогноз волатильности). "
          "Блок скачков присутствует во всех кандидатах (Ж-317 п. 2).", "", "| id | что | формула до | формула после | параметров | гиперпараметров |", "|---|---|---|---|---|---|"]
    L += [f"| {k} | {a} | {b} | {c} | {S.PARAMS[k][0]} | {S.PARAMS[k][1]} |" for k, (a, b, c) in FORM.items()]
    L += ["", "## 3. Кандидаты D1, P3, Q1, L1 и диагностики против B0 (правило принятия карточки, разд. 3)", "",
          "| ряд | что делает | М17 dev | М17 B0 | снижение % | лет лучше | p DM | М17 CL | М17 CM | CU мин/мед/макс | p перест. | абляция против | принят | не выполнено |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = list(S.SELECT) + list(S.DIAG) + ["J1b", "CL", "REF.KL6b"] + [f"CM-{x}" for x in S.SELECT]
    vv = v.set_index("variant")
    L += [_row(dict(vv.loc[x], variant=x), x not in S.SELECT) for x in order]
    acc = [x for x in S.SELECT if str(vv.loc[x, "accepted"]) == "True"]
    L += ["", f"Принятые кандидаты: {', '.join(acc) or 'нет'}.", "", "Разложение DIR22 (диагностики, к рекомендованной простой J1b, % снижения М17 dev):", "", "| ряд | М17 dev | к J1b, % | смысл |", "|---|---|---|---|"]
    L += [f"| {x} | {f4(vv.loc[x, 'M17'])} | {f2(100 * (1 - vv.loc[x, 'M17'] / vv.loc['J1b', 'M17']))} | {m} |" for x, m in (("D0", "момент обучения (closed)"), ("JL", "уровень c_Y"), ("D1", "оба вместе"))]
    L += ["", "М17 dev по годам даты прогноза (ряд / B0):", "", "| ряд | " + " | ".join(str(y) for y in sorted(ye["year"].unique())) + " |", "|---|" + "---|" * ye["year"].nunique()]
    for x in list(S.SELECT) + list(S.DIAG) + ["J1b"]:
        s = ye[ye["variant"] == x].sort_values("year")
        L.append(f"| {x} | " + " | ".join(f"{f4(a)} / {f4(b)}" for a, b in zip(s["M17"], s["M17_B0"])) + " |")
    L += ["", f"Итог: принятых кандидатов {len(acc)}; " + ("full и плато соседей считаются только для принятых (`c11_run --full`, `--plateau`)." if acc else "full и плато соседей не считаются (условие не наступило; `--full` и `--plateau` отказывают без записи)."),
          "", "## 4. Упрощение G3 по (42)", "", "(а) потеря М17 не больше 0,5 %; (б) верхняя граница 90 % блочного бутстрапа потери не больше 1,0 % (толкование (42)).", "", "| против | КЛ | параметров | М17 кандидат | М17 база | потеря % | верхняя 90 % | (а) | (б) | прошёл |", "|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['vs'] if pd.notna(r.get('vs')) else ''} | {r['selected_kl']} | {'—' if pd.isna(r.get('params')) else int(r['params'])} | {f4(r['m17_simple'])} | {f4(r['m17_exact'])} | {f2(r['loss_pct'])} | {f2(r['upper90_pct'])} | {yn(r['cond_a'])} | {yn(r['cond_b'])} | {yn(r['passed'])} |" for _, r in st.iterrows()]
    L += ["", f"G3 прошла (42) против FINAL: {yn(dec['g3']['step']['passed'])}; против J1b: {yn(dec['g3']['vs_j1b']['passed'])}; заменяет J1b как рекомендованная простая: {yn(dec['g3']['replaces_j1b'])}.", "",
          "Выбор КЛ для G3 (правило (24)/(37) на собственном ряде, только dev): принятые строки —", ""]
    ks = kl[kl["accepted"].astype(str) == "True"]
    L += [f"- {r['cand']}: {r['variant']} (снижение {f2(r['rel_pct'])} %, лет лучше {r['years_better']}, p DM {f4(r['dm_p1'])})" for _, r in ks.iterrows()] or ["- ни одна КЛ не принята (КЛ0)"]
    L += ["", "М17 dev G3 по годам (кандидат / FINAL):", "", "| год | G3 | FINAL |", "|---|---|---|"] + [f"| {r['year']} | {f4(r['m17'])} | {f4(r['m17_base'])} |" for _, r in yr.iterrows()]
    L += ["", "## 5. Закрытые направления (новых расчётов нет)", "", "| направление | источник | итог |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in CLOSED]
    L += ["", "## 6. Оговорки и отступления", "",
          "- ↺ До регистрации архитектор (ARH10, Е5) и я (читал строку КЛ6b в `KAL/KAL_DEV.csv`) просмотрели числа DIR22 и КЛ6b на dev; кандидаты цикла выбраны после этого просмотра — первая цифра потолок (`otchety.md` п. 4).",
          "- Сквозные прогоны `run_dev` и `run_full` до регистрации шли только на синтетической панели во временных каталогах и изолированном реестре (тесты `test_gl3v_t1c11_smoke.py`, `test_gl3v_t1c11_full.py`); М17 реальных кандидатов до регистрации не считался (карточка, разд. 0).",
          "- ↺ L1 без заморозки после скачка (в V4 она привязана к детектору, которого в HAR-J h = 22 нет).",
          "- Устойчивость (годы, бумаги) — графа рядом, порога нет (толкование (42)). Цель по М17 (" + f"{S.GOAL:.3f}" + ") относится к full; на dev не сверяется.", "",
          "## 7. Файлы", "", "`dev_inputs.csv`, `dev_variants.csv`, `dev_draws.csv`, `dev_years.csv`, `dev_tick.csv`, `dev_coef.csv`, `dev_simp.csv`, `dev_kl.csv`, `dev_simp_years.csv`, `dev_simp_tick.csv`, `dev_reg.csv`, `decision.json`; "
          "ряды — `data/regen/gl3v/T1/T1c11.*.dev.h22.parquet`.", ""]
    return "\n".join(L)


def full_text() -> str:
    r, y, rg, inp = (_t(n) for n in ("full_rows.csv", "full_years.csv", "full_reg.csv", "full_inputs.csv"))
    dec = _decision()
    L = ["# C11_FULL — T1 цикл 11 (full, принятые на dev)", "", NOTE.format(w="оценка принятых на dev на full 2017–2025 (потолок, в диссертацию не идёт; решение принято на dev)", c=dec["card_sha"][:12], k=dec["code_sha"][:12]), "",
         f"Зарегистрировано пар full до счёта: {len(rg)}; КЛ взята из `decision.json`, на full не выбиралась. Строка J1b — опорная (цикл 10), не новое испытание.", "",
         "| ряд | КЛ | М17 full | М17 FINAL | снижение % | к J1b, % | цель | цель достигнута | p DM | лет не хуже | бумаг не хуже |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {a['cand']} | {a['kl']} | {f4(a['m17_full'])} | {f4(a['m17_base_full'])} | {f2(a['rel_pct'])} | {f2(a['vs_j1b_pct'])} | {f4(a['goal'])} | {yn(a['goal_met'])} | {f4(a['dm_p1'])} | {a['years_ok']}/{a['n_years']} | {a['tickers_ok']}/{a['n_tickers']} |" for _, a in r.iterrows()]
    L += ["", "М17 full по годам даты прогноза (ряд / FINAL):", "", "| ряд | год | ряд | FINAL |", "|---|---|---|---|"] + [f"| {a['cand']} | {a['year']} | {f4(a['m17'])} | {f4(a['m17_base'])} |" for _, a in y.iterrows()]
    L += ["", "Вход full (rv ≤ 0 заменён последним положительным, Д4):", "", "| показатель | значение |", "|---|---|"] + [f"| {k} | {inp.iloc[0][k]} |" for k in inp.columns]
    L += ["", "Оговорки: 2022 год даёт основную долю М17 full у всех строк (см. таблицу по годам); эффект на full — оценка принятого на dev, число не выбирает ряд; цель достигнута — только по (29).", ""]
    return "\n".join(L)
