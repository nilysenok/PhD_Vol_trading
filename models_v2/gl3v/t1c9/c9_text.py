"""T1 цикл 9: тексты отчётов C9_DEV.md и C9_FULL.md из таблиц снимка (`docs/otchety/gl3v/T1/C9/*.csv`); живой реестр не читается."""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.kal import render
from . import c9_spec as S

f4, f2 = render._f, (lambda x: render._f(x, 2))
STAGE = {"I1": "итерированный h1, 22 шага", "I2": "½·ln F_B0 + ½·ln F_I1", "CL": "только уровень (КЛ3)", "CM-I1": "механизм разрушен, уровень I1 сохранён",
         "CM-I2": "механизм разрушен, уровень I2 сохранён"}
NOTE = ("Статус: **исследовательский результат, {w}**; окно 2022–2025 в циклах 1–8 просмотрено (толкование (70)). Карточка `C9_CARD.md` sha {c}, код sha {k}. "
        "База B0 = FINAL (КЛ0). Снижение — положительное, если вариант лучше B0. До аудита не применимо — после аудита.")


def _read(*names) -> list:
    return [pd.read_csv(S.DOCS / n) for n in names]


def fails(r) -> str:
    """Какие условия правила не выполнены (по номерам разд. 3 карточки)."""
    bad = [n for n, ok in (("(1а) снижение ≥ 0,5 %", r["rel_pct"] >= 0.5), ("(1б) лет лучше ≥ 3", r["years_better"] >= 3), ("(1в) p DM < 0,10", r["dm_p1"] < 0.10),
                           ("(2) лучше CL", r["M17"] < r["M17_CL"]), ("(3) лучше CM", r["M17"] < r["M17_CM"]), ("(4) p перм. < 0,10", r["p_perm"] < 0.10),
                           ("(5) лучше I1", bool(r["abl_ok"]))) if not ok]
    return "; ".join(bad) or "—"


def _years(yr: pd.DataFrame, order: list, base_name="B0") -> list:
    y = yr.pivot(index="variant", columns="year", values="M17").reindex(order)
    L = ["| вариант | " + " | ".join(str(c) for c in y.columns) + " |", "|---|" + "---|" * len(y.columns),
         f"| {base_name} | " + " | ".join(f4(x) for x in yr.groupby("year")["M17_B0"].first().sort_index()) + " |"]
    return L + [f"| {n} | " + " | ".join(f4(x) for x in row) + " |" for n, row in y.iterrows()]


def dev_text() -> str:
    v, dr, co, yr, cor, dl = _read("dev_variants.csv", "dev_draws.csv", "dev_coef.csv", "dev_years.csv", "dev_corr.csv", "dev_delta.csv")
    dec = json.loads((S.DOCS / "decision.json").read_text(encoding="utf-8"))
    cl = v[v["variant"] == "CL"].iloc[0]
    L = ["# C9_DEV — T1 цикл 9, h = 22 (dev)", "", NOTE.format(w="разработка (dev, t⁺ ≤ 31.12.2021, шкала О, М17)", c=S.card_sha()[:12], k=S.code_sha()[:12]), "",
         f"Решение: выбран **{dec['selected'] or 'ничего'}**; принятые: {dec['accepted'] or 'нет'}; seed {dec['seed']}, сеточных дат {dec['n_dates_grid']}.", "",
         "| вариант | что делает | М17 dev | М17 B0 | снижение % | лет лучше | p DM | М17 CL | М17 CM | контроль CU мин/мед/макс | p перм. | абляция | принят |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in v.iterrows():
        if r["variant"] in S.VARIANTS:
            L.append(f"| {r['variant']} | {STAGE[r['variant']]} | {f4(r['M17'])} | {f4(r['M17_KL0'])} | {f2(r['rel_pct'])} | {r['years_better']} | {f4(r['dm_p1'])} | "
                     f"{f4(r['M17_CL'])} | {f4(r['M17_CM'])} | {f4(r['ctrl_min'])}/{f4(r['ctrl_median'])}/{f4(r['ctrl_max'])} | {f4(r['p_perm'])} | "
                     f"{'да' if r['abl_ok'] else 'нет'} | {'да' if r['accepted'] else 'нет'} |")
        else:
            L.append(f"| {r['variant']} | {STAGE[r['variant']]} | {f4(r['M17'])} | {f4(r['M17_KL0'])} | {f2(r['rel_pct'])} | {r['years_better']} | {f4(r['dm_p1'])} | — | — | — | — | — | — |")
    L += ["", "Не выполнено по вариантам (разд. 3 карточки):", ""] + [f"- {r['variant']}: {fails(r)}" for _, r in v[v["variant"].isin(S.VARIANTS)].iterrows()]
    L += ["", "Вклад уровня (B0 → CL) и механизма (CM → вариант), % снижения М17 dev:", "", "| вариант | уровень | механизм (CM → вариант) | всего (B0 → вариант) |", "|---|---|---|---|"]
    L += [f"| {r['variant']} | {f2((1 - cl['M17'] / r['M17_KL0']) * 100)} | {f2((1 - r['M17'] / r['M17_CM']) * 100)} | {f2(r['rel_pct'])} |" for _, r in v[v["variant"].isin(S.VARIANTS)].iterrows()]
    L += ["", "М17 dev по годам даты прогноза (B0 — первая строка):", ""] + _years(yr, list(v["variant"]))
    L += ["", "Ошибки e = ln(y/F) на dev: связь с ошибками B0 и средний сдвиг ln F (δ = ln F_вариант − ln F_B0):", "", "| вариант | строк | корреляция e с e_B0 | среднее e_B0 | среднее e | среднее δ |", "|---|---|---|---|---|---|"]
    L += [f"| {r['variant']} | {r['n']} | {f4(r['corr_e'])} | {f4(r['mean_e_B0'])} | {f4(r['mean_e'])} | {f4(r['mean_delta'])} |" for _, r in cor.iterrows()]
    L += ["", "Средний δ по годам даты прогноза:", "", "| вариант | " + " | ".join(str(c) for c in sorted(dl["year"].unique())) + " |", "|---|---|---|---|---|---|"]
    L += [f"| {n} | " + " | ".join(f4(x) for x in g.sort_values("year")["mean_delta"]) + " |" for n, g in dl.groupby("variant", sort=False)]
    L += ["", "Модель h1 шага Y (обучение — пары года < Y − 1): наклоны ln RV_d, ln RV_w, ln RV_m и их сумма (карточка разд. 5: оценка порядка около 0,9):", "",
          "| шаг | пар в обучении | b_d | b_w | b_m | сумма |", "|---|---|---|---|---|---|"]
    L += [f"| {int(r['step'])} | {int(r['n_train'])} | {f4(r['b0'], 3)} | {f4(r['b1'], 3)} | {f4(r['b2'], 3)} | {f4(r['sum_dwm'], 3)} |" for _, r in co.iterrows()]
    L += ["", f"Реализаций контроля CU на вариант: {dr.groupby('variant').size().iloc[0]}. Full — только для принятых; цель {S.GOAL:.3f} в выборе не участвует.", ""]
    return "\n".join(L) + harc_dev()


def harc_dev() -> str:
    if not (S.DOCS / "harc_dev.csv").exists():
        return ""
    h, = _read("harc_dev.csv")
    sel = json.loads((S.DOCS / "harc_decision.json").read_text(encoding="utf-8"))["selected"]
    L = ["", "## HAR-C h22 (отдельно, толкование (81)) — калибровка на dev", "", "Справочная строка, не ступень HAR-J и не в зачёт цели HAR-J. Калибровка — правило (24)/(37) на собственном ряде.", "",
         "| КЛ | М17 dev | М17 КЛ0 | снижение % | лет лучше | p DM | принят |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['variant']} | {f4(r['M17'])} | {f4(r['M17_KL0'])} | {f2(r['rel_pct'])} | {r['years_better']} | {f4(r['dm_p1'])} | {'да' if r['accepted'] else 'нет'} |" for _, r in h.iterrows()]
    return "\n".join(L + ["", f"Выбрано: **{sel}**.", ""])


def full_text() -> str:
    L = ["# C9_FULL — T1 цикл 9, h = 22 (full, просмотр принятых на dev)", "", NOTE.format(w="full 2017–2025, просмотр", c=S.card_sha()[:12], k=S.code_sha()[:12]), ""]
    if (S.DOCS / "full_variants.csv").exists():
        v, yr, tk = _read("full_variants.csv", "full_years.csv", "full_tick.csv")
        cl = v[v["variant"] == "CL"].iloc[0]
        L += [f"Full — оценка принятых вариантов, не функция выбора (толкования (70), (71)). Цель М17 full ≤ {S.GOAL:.3f}, FINAL (КЛ0) {S.FINAL_FULL:.4f}.", "",
              "| вариант | М17 full | против FINAL, % | против цели 0,900 | вклад уровня (B0 → CL), % | вклад модели (CL → вариант), % | М17 без 2022 | B0 без 2022 | бумаг лучше B0 |", "|---|---|---|---|---|---|---|---|---|"]
        for _, r in v[v["variant"] != "CL"].iterrows():
            k = tk[tk["variant"] == r["variant"]]
            L.append(f"| {r['variant']} | {f4(r['M17'])} | {f2(r['rel_pct'])} | {'достигнута' if r['M17'] <= S.GOAL else 'не достигнута'} ({f4(r['M17'] - S.GOAL)}) | "
                     f"{f2((1 - cl['M17'] / r['M17_KL0']) * 100)} | {f2((1 - r['M17'] / cl['M17']) * 100)} | {f4(r['M17_no2022'])} | {f4(r['M17_B0_no2022'])} | {int((k['qlike'] < k['qlike_B0']).sum())} из 17 |")
        L += ["", f"CL (только уровень, КЛ3): М17 full {f4(cl['M17'])}; B0 {f4(cl['M17_KL0'])}. «Цель достигнута» засчитывается только по толкованию (29) (независимая проверка).", "",
              "М17 full по годам (по году даты прогноза):", ""] + _years(yr, list(v["variant"]))
    else:
        L += ["Full для вариантов HAR-J не считался: ни один вариант не принят на dev (разд. 3 карточки).", ""]
    return "\n".join(L) + harc_full()


def harc_full() -> str:
    if not (S.DOCS / "harc_full.csv").exists():
        return ""
    h, yr = _read("harc_full.csv", "harc_years.csv")
    r, sel = h.iloc[0], json.loads((S.DOCS / "harc_decision.json").read_text(encoding="utf-8"))["selected"]
    L = ["", "## HAR-C h22 (отдельно, толкование (81))", "", f"Справочная строка «HAR-C (отдельно)»: модификация HAR-J, **не в зачёт цели HAR-J** ({S.GOAL:.3f}; FINAL {S.FINAL_FULL:.4f}). "
         f"Калибровка выбрана на dev на собственном ряде: **{sel}**. Сильный контроль проверяющего (сдвиг только C): собственная часть C +0,16 %, p 0,095 (`VERIFY_R3_HG.md`).", "",
         "| ряд | М17 full | М17 без 2022 | против цели 0,900 | против FINAL HAR-J |", "|---|---|---|---|---|",
         f"| HAR-C, КЛ0 | {f4(r['M17_KL0'])} | {f4(r['M17_B0_no2022'])} | {f4(r['M17_KL0'] - S.GOAL)} | {f2((1 - r['M17_KL0'] / S.FINAL_FULL) * 100)} % |"]
    if sel != "KL0":  # выбрана калибровка — вторая строка; КЛ0 выбрана — строка одна
        L.append(f"| HAR-C, {sel} | {f4(r['M17'])} | {f4(r['M17_no2022'])} | {f4(r['M17'] - S.GOAL)} | {f2((1 - r['M17'] / S.FINAL_FULL) * 100)} % |")
    L += ["", "М17 full по годам:", ""] + _years(yr, [] if sel == "KL0" else [sel], "HAR-C КЛ0")
    return "\n".join(L + [""])
