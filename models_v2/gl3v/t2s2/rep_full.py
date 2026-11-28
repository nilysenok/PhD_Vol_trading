"""Р5-SIMPXGB: блок full отчёта `S2_FULL.md` и итог по версиям (Ж-316 п. 5): М17 full принятых против цели, сложность и время (43), (88), HYDR, «почему не проще и не сложнее»."""
from __future__ import annotations

from models_v2.gl3v.common import m17
from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t2s2 import chain, cplx, rep_dev as D, sel, spec as S

FULL_YEARS = list(S.YEARS)


def row_of(k: str, h: int) -> dict:
    return chain.base_row(h) if k == "B" else chain.one(k, h, None)


def complexities(h: int) -> dict:
    return {k: cplx.complexity(k, h) for k in ["B"] + chain.all_done(h)}


def by_year(k: str, h: int, kl: str) -> dict:
    yr, _ = m17.m17_by_year(evalu.pair_L(sel.raw_frames(k, h), sel.final_frames(k, h, kl)), ["a", "b"], FULL_YEARS)
    return {int(y): float(yr.loc[y, "a"]) for y in yr.index}


def pareto(h: int, ids: list, cx: dict) -> set:
    pt = {k: (row_of(k, h)["dev"]["M17"], cx[k]["leaves_model"]) for k in ids}
    return {k for k in ids if not any(p[0] <= pt[k][0] and p[1] <= pt[k][1] and p != pt[k] for j, p in pt.items() if j != k)}


def full_table(h: int, ids: list) -> list:
    g = S.GOAL[h]
    head = ["версия", "КЛ", "М17 full", "цель", "S = 100·(цель − факт)/цель, %", "цель достигнута", "М17 dev"] + [str(y) for y in FULL_YEARS]
    rows = []
    for k in ids:
        r = row_of(k, h)
        v, yr = r["full"]["M17"], by_year(k, h, r["pick"])
        rows.append([S.series_id(k, h), r["pick"], D.f(v), f"{g:.3f}", f"{100 * (g - v) / g:+.1f}", "да" if v <= g else "нет", D.f(r["dev"]["M17"])] + [D.f(yr[y], 3) for y in FULL_YEARS])
    return D.tab(head, rows)


def cplx_table(h: int, cx: dict, pare: set) -> list:
    tm, ok = cplx.times(h), set(chain.accepted_ids(h)) | {"B"}
    head = ["версия", "статус", "входы", "глубина", "деревья ср. (мин–макс)", "параметры = листья на модель (мин–макс)", "моделей за 2017–2025", "компонентов", "отличий от базы (число HP/спецификации)",
            "зёрна", "время обучения одной модели, с", "время прогноза бумаги за год, с", "М17 dev", "граница Парето"]
    rows = []
    for k, c in cx.items():
        t = tm.get(k, {})
        rows.append([S.series_id(k, h), "база" if k == "B" else ("принята" if k in ok else "не принята"), c["features"], c["depth"],
                     f"{c['trees_mean']:.1f} ({c['trees_min']}–{c['trees_max']})", f"{c['leaves_model']:.0f} ({c['leaves_min']}–{c['leaves_max']})", c["n_models"], c["components"],
                     c["n_diff"], c["seeds"], t.get("fit_sec", "не измерено"), t.get("predict_sec", "не измерено"), D.f(row_of(k, h)["dev"]["M17"]), "да" if k in pare else "нет"])
    return D.tab(head, rows)


def hydr_table(h: int, ids: list) -> list:
    g, rows = S.GOAL[h], []
    for k in ids:
        r = row_of(k, h)
        a, w = sel.m17_without(k, h, r["pick"], None), sel.m17_without(k, h, r["pick"], "HYDR")
        rows.append([S.series_id(k, h), D.f(a), D.f(w), f"{g:.3f}", "да" if a <= g else "нет", "да" if w <= g else "нет", "зависит от HYDR" if (a <= g) != (w <= g) else "не зависит"])
    return D.tab(["версия", "М17 full (17 бумаг)", "М17 full без HYDR (16)", "цель", "цель достигнута (17)", "цель достигнута без HYDR", "вывод"], rows)


def why(h: int, rec: str, cx: dict) -> list:
    """Строка «почему не проще и не сложнее» для рекомендованной версии: числа — из рядов."""
    if rec == "B":
        return ["Ни одна считанная ступень не прошла (42): остаётся база."]
    r, b = row_of(rec, h), chain.base_row(h)
    simpler = lambda x: cx[x["id"]]["leaves_model"] < cx[rec]["leaves_model"] or cx[x["id"]]["features"] < cx[rec]["features"]  # noqa: E731
    rej = [x for _, x in D.all_rows(h) if "ni" in x and x["state"] != "принята" and simpler(x)]
    ends = [f"{d}: `{st[-1]['id']}`" for d in S.DIMS for st in [chain.ladder_status(h, d)] if st[-1]["state"] == "принята"]
    out = [f"**Почему не проще: `{S.series_id(rec, h)}`.** Проще (меньше листьев или входов) только не принятые ступени: " +
           ("; ".join(f"`T2S2.{x['id']}` ({chain.desc_of(x['id'], h)}) — потеря {x['ni']['loss_pct']:+.3f} %, верхняя граница {x['ni']['upper90_pct']:+.3f} % ({D.verdict(x)})" for x in rej) or "таких нет") +
           ". Лестницы, закончившиеся принятой ступенью, дошли до конца объявленного списка по смыслу измерения: " + (", ".join(ends) or "таких нет") + ".",
           f"**Почему не сложнее.** База {S.series_id('B', h)}: М17 dev {D.f(b['dev']['M17'])}, листьев {cx['B']['leaves_model']:.0f}, входов {cx['B']['features']}; рекомендованная: М17 dev {D.f(r['dev']['M17'])} "
           f"({100 * (r['dev']['M17'] / b['dev']['M17'] - 1):+.2f} %), листьев {cx[rec]['leaves_model']:.0f} ({cx[rec]['leaves_model'] / cx['B']['leaves_model']:.2f} от базы), входов {cx[rec]['features']}. "
           f"Потеря рекомендованной против базы на dev (42): {r['ni']['loss_pct']:+.3f} %, верхняя граница {r['ni']['upper90_pct']:+.3f} % (пороги 0,5 % и 1,0 %); возврат к базе добавляет "
           f"{cx['B']['leaves_model'] - cx[rec]['leaves_model']:.0f} листьев на модель и {cx['B']['features'] - cx[rec]['features']} входов."]
    return out


PIN_EXACT = {5: "B"}  # (92) п. 3, Р5-FIXV: точная h5 — прежняя база; принятая D1 ниже по dev (↺ к (92) п. 1). Откат: убрать запись и метку в `FIX_R4_SPEC.csv`


def exact_ids(h: int, ids_ok: list) -> tuple:
    """(92): (наиболее точная среди принятых по (42), точная по решению). Не прошедшие (42) кандидаты точной не становятся, даже если их М17 dev ниже."""
    best = min(ids_ok, key=lambda k: row_of(k, h)["dev"]["M17"])
    return best, PIN_EXACT.get(h, best)


def exact_notes(h: int, ids_ok: list) -> list:
    """Строки под таблицей «три версии»: не прошедшие (42) версии с М17 dev ниже точной ((92) п. 2) и, если точная назначена не по минимуму dev, ↺."""
    best, ex = exact_ids(h, ids_ok)
    lo = row_of(ex, h)["dev"]["M17"]
    rej = [(x["dev"]["M17"], x["id"]) for _, x in D.all_rows(h) if "ni" in x and x["state"] != "принята" and x["dev"]["M17"] < lo]
    out = ["Не прошли (42) и по (92) точной не становятся, хотя М17 dev ниже: " + ("; ".join(f"`T2S2.{i}` ({v:.4f})" for v, i in sorted(rej)) + "." if rej else "таких нет.")]
    if best != ex:
        out.append(f"↺ (92) п. 3 и Р5-FIXV: точной остаётся прежняя `{S.series_id(ex, h)}` (М17 dev {D.f(lo)}), хотя принятая по (42) `{S.series_id(best, h)}` ниже по dev "
                   f"({D.f(row_of(best, h)['dev']['M17'])}); по (92) п. 1 точной была бы она. Чтобы назначить точной `{S.series_id(best, h)}`: убрать запись `PIN_EXACT` (`t2s2/rep_full.py`) "
                   "и метку «(92) п. 3» у строки точной в `FIX_R4_SPEC.csv`, затем переиздать FIX.")
    return out


def three(h: int, rec: str, cx: dict, ids_ok: list) -> list:
    best = exact_ids(h, ids_ok)[1]
    lab = ("наиболее точная корректная (92): наименьший М17 dev среди принятых по (42), не прошедшие точной не становятся" if best == exact_ids(h, ids_ok)[0]
           else "точная прежняя по (92) п. 3 (↺ ниже таблицы); не прошедшие (42) точной не становятся")
    goal_ok = [k for k in ids_ok if row_of(k, h)["full"]["M17"] <= S.GOAL[h]]
    simple = min(goal_ok, key=lambda k: (cx[k]["leaves_model"], cx[k]["features"], cx[k]["n_models"]))
    fl = (lambda k: D.f(row_of(k, h)["full"]["M17"]) if "full" in row_of(k, h) else "full не считался (70)")
    return D.tab(["версия по Ж-316 п. 5", "ряд", "М17 dev", "М17 full", "листьев на модель"],
                 [[lab, S.series_id(best, h), D.f(row_of(best, h)["dev"]["M17"]), fl(best), f"{cx[best]['leaves_model']:.0f}"],
                  ["наиболее простая, достигающая цели (принятая по (42), М17 full ≤ цели)", S.series_id(simple, h), D.f(row_of(simple, h)["dev"]["M17"]), fl(simple), f"{cx[simple]['leaves_model']:.0f}"],
                  ["рекомендованная для диссертации (по (42), простейшая принятая)", S.series_id(rec, h), D.f(row_of(rec, h)["dev"]["M17"]), fl(rec), f"{cx[rec]['leaves_model']:.0f}"]])


def full_block(h: int, rec: str) -> list:
    cx = complexities(h)
    ids_ok = ["B"] + chain.accepted_ids(h)
    pare = pareto(h, ids_ok, cx)
    v = row_of(rec, h)["full"]["M17"]
    g = S.GOAL[h]
    out = [f"## {D.LABEL[h]}", "", "М17 full 2017–2025 (КЛ каждой версии выбрана на её собственном ряде по dev; full — результат принятых, не выбор (70), (71)):", ""] + full_table(h, ids_ok) + [""]
    out += ["Сложность (43), (88): параметры = число листьев всех деревьев модели (из обученных моделей; среднее по моделям года-якоря и зёрен); время — медиана трёх повторов, "
            "`n_jobs = 1`, год 2025, зерно 42, одна модель на все бумаги; прогноз — на строках SBER за год. Граница Парето — (М17 dev, параметры) среди базы и принятых:", ""]
    out += cplx_table(h, cx, pare) + [""] + three(h, rec, cx, ids_ok) + [""] + exact_notes(h, ids_ok) + [""]
    out += [f"**Рекомендованная `{S.series_id(rec, h)}`: М17 full {v:.4f} при цели {g:.3f}** — " + (f"цель превзойдена на {100 * (g - v) / g:.1f} % (принимается с фактическим результатом; запас допустимой потерей не считался)." if v <= g else "цель не достигнута."), ""]
    out += ["М17 full и М17 full без HYDR (диагностика (45), просмотр (71): определение М17 не меняется):", ""] + hydr_table(h, ids_ok) + [""] + why(h, rec, cx) + [""]
    return out
