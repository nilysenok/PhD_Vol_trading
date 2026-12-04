"""Лист С: SPEC_SRAVNENIE.md — только из csv. Все числа берутся из таблиц, ничего не вписано руками; слова «лучше/хуже» — по знаку разницы (`spec_calc.word`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import spec_calc as C

HS = (1, 5, 22)
NAME = {"orig": "исходная (печатный ряд)", "cur": "текущая", "cur_i5": "UPR8.XG5.I5 (R14)", "print_t19": "печатный «тест 2019»"}


def f(x, nd: int = 4) -> str:
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}".replace(".", ",")


def sg(x, nd: int = 2) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}".replace(".", ",") + " %"


def num_or_text(v) -> str:
    """Число — в 6 значащих цифрах, текст — как есть (ячейка гиперпараметров бывает числом или словами)."""
    try:
        return f"{float(v):.6g}"
    except (TypeError, ValueError):
        return str(v)


def pv(x) -> str:
    return "—" if not np.isfinite(x) else ("<0,0001" if x < 1e-4 else f(x, 4))


def table(head: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def first_lines(T: dict) -> str:
    """Расхождения и пробелы — первыми строками: всё, что не «подтверждается», нет рядов, расхождение цели."""
    out = []
    for r in T["S1_PROISHOZHDENIE"].itertuples():
        if r.verdict != "подтверждается":
            out.append(f"- С1 {r.id} — {r.verdict}: {r.check}. {r.observed}.")
    bad = T["S1_D1_PECHAT"][T["S1_D1_PECHAT"]["ok"] != "да"]
    out += [f"- С1 D1 не совпал с печатью: h{int(r.h)}, {r.kind}: {f(r.computed, 4)} против {f(r.print, 3)}." for r in bad.itertuples()]
    y = T["S0_Y"]
    out.append("- Цель y: на общих строках совпадает у всех пар (доля совпадений " + f(y['share_equal'].min(), 1) + ", макс. расхождение " + f(y['max_abs'].max(), 1) + ")."
               if (y["share_equal"] == 1).all() and (y["max_abs"] == 0).all() else
               "- РАСХОЖДЕНИЕ ЦЕЛИ y: доля совпадений минимум " + f(y['share_equal'].min(), 6) + ", максимум расхождения " + f(y['max_abs'].max(), 6) + " — таблицы нужно читать на обеих целях.")
    miss = T["S3_DM"][(T["S3_DM"]["status"] != "ок") & (T["S3_DM"]["window"] == "full")]
    out += [f"- С3: {r.spec} h{int(r.h)} против {r.base} ({r.base_id}): {r.status}." for r in miss.itertuples()]
    return "\n".join(out) + "\n"


PROC_IDS, VAL_IDS = ("C01", "C04", "C05", "C06", "C07", "C08", "C10"), ("C02", "C03", "C16")  # процедура ряда; источник значений гиперпараметров


def c1_conclusion(T: dict) -> str:
    """Вывод С1 из csv: процедура, источник значений гиперпараметров, число ячеек вне диапазонов таблицы 2.6 (params_h*.json и best_params.json)."""
    v = T["S1_PROISHOZHDENIE"].set_index("id")["verdict"]
    g = T["S1_GIPERPARAMETRY"]
    num = g[g["in_docx"].isin(["да", "нет"]) & g["docx_range"].str.match(r"^[\d.]+-[\d.]+$")]
    proc, val = all(v[i] == "подтверждается" for i in PROC_IDS), all(v[i] == "подтверждается" for i in VAL_IDS)
    return (f"\nВывод С1: процедура {'подтверждается' if proc else 'не подтверждается'} (проверки {', '.join(PROC_IDS)}; C09 — {v['C09']}); "
            f"значения гиперпараметров печатного ряда — `params_h*.json` ({', '.join(VAL_IDS)}: {'подтверждается' if val else 'не подтверждается'}); "
            f"с диапазонами таблицы 2.6 расходятся {int((num['in_docx'] == 'нет').sum())} из {len(num)} ячеек `params_h*.json`; "
            f"`best_params.json` вне диапазонов таблицы в {int((num['best_in_docx'] == 'нет').sum())} из {len(num)} ячеек.\n")


def sec_origin(T: dict) -> str:
    s = "## 1. С1. Происхождение печатного ряда\n\n### 1.1 Проверки происхождения\n\n"
    s += table(["№", "что проверяется", "ожидание", "наблюдение", "вердикт", "источник"], [[r.id, r.check, r.expected, r.observed, r.verdict, r.source] for r in T["S1_PROISHOZHDENIE"].itertuples()])
    g = T["S1_GIPERPARAMETRY"]
    s += "\n### 1.2 Гиперпараметры `params_h*.json` против таблицы 2.8 (docx-таблица 2.6, столбец XGBoost) по ячейкам\n\n«в» — значение внутри диапазона таблицы, «вне» — снаружи; пространство поиска — `train_xgboost.py`. Значения `best_params.json` — другой набор (см. проверку С11).\n\n"
    rows = []
    for p in g["parameter"].unique():
        sub = g[g["parameter"] == p].set_index("h")
        cell = lambda h: num_or_text(sub.loc[h, "value"]) + {"да": " (в)", "нет": " (вне)", "частично": " (частично)", "—": ""}[sub.loc[h, "in_docx"]]  # noqa: E731
        rows.append([p, sub.iloc[0]["docx_range"], cell(1), cell(5), cell(22), sub.iloc[0]["optuna_range"]])
    s += table(["параметр", "диапазон таблицы 2.6", "h1", "h5", "h22", "поиск в коде"], rows)
    num = g[g["in_docx"].isin(["да", "нет"]) & g["docx_range"].str.match(r"^[\d.]+-[\d.]+$")]
    s += f"\nЧисловых ячеек с диапазоном в таблице: {len(num)}; вне диапазона: {int((num['in_docx'] == 'нет').sum())}. Источники ячеек — столбцы `source_*` в `S1_GIPERPARAMETRY.csv`.\n" + c1_conclusion(T)
    s += "\n### 1.3 Состав печатного ряда\n\n" + table(["h", "строк до 2025", "rv ≤ 0", "бумаг", "даты", "дубли ключей", "источник"], [[int(r.h), r.n_rows, r.n_rv_nonpos, r.n_tickers, f"{r.date_min} … {r.date_max}", r.n_dup_keys, r.source] for r in T["S1_RYAD"].itertuples()])
    s += "\n### 1.4 D1 против печати (допуск 0,001)\n\n" + table(["h", "что", "посчитано", "печать", "|разность|", "в допуске", "источник печати"], [[int(r.h), r.kind, f(r.computed), f(r.print, 3), f(r.abs_diff), r.ok, r.source_print] for r in T["S1_D1_PECHAT"].itertuples()])
    y = T["S0_Y"]
    s += "\n### 1.5 Определение цели y на общих строках\n\n" + table(["h", "сравнение", "ряд", "общих строк", "доля точных совпадений", "доля (rtol 1e-9)", "макс. абс.", "макс. отн."], [[int(r.h), r.compare, r.other_id, r.n_common, f(r.share_equal, 6), f(r.share_close, 6), f(r.max_abs, 6), f(r.max_rel, 6)] for r in y.itertuples()])
    return s


def sec_years(T: dict, h: int) -> str:
    Y, I = T["S2_GODY"], T["S2_ITOG"]
    ks = ["orig", "cur"] + (["cur_i5"] if h == 5 else [])
    yy = {k: Y[(Y["spec"] == k) & (Y["h"] == h)].set_index("year") for k in ks}
    it = {k: I[(I["spec"] == k) & (I["h"] == h)].iloc[0] for k in ks}
    head = ["год", "строк"] + [x for k in ks for x in (f"{NAME[k]}: пул", f"{NAME[k]}: М17 года")]
    rows = [[y, int(yy["orig"].loc[y, "n_rows"])] + [x for k in ks for x in (f(yy[k].loc[y, "pool"]), f(yy[k].loc[y, "m17_year"]))] for y in yy["orig"].index]
    rows.append(["D1 (среднее годовых пулом) / М17 full", int(it["orig"].n_rows)] + [x for k in ks for x in (f(it[k].D1), f(it[k].M17))])
    rows.append(["строгое full (t⁺ ≤ 31.12.2025): D1 / М17", int(it["orig"].n_rows_strict)] + [x for k in ks for x in (f(it[k].D1_strict), f(it[k].M17_strict))])
    s = f"### 2.{HS.index(h) + 1} h{h}\n\nПо годам 2017–2025: в каждой спецификации две графы — годовое значение пулом (слагаемое D1) и М17 года. Цель full — {f(it['orig'].target_full, 3)}.\n\n" + table(head, rows)
    s += "\nОтклонение от цели full, %: " + "; ".join(f"{NAME[k]}: М17 {sg(it[k].dev_M17_pct)}, D1 {sg(it[k].dev_D1_pct)}, строгое М17 {sg(it[k].dev_M17_strict_pct)}" for k in ks) + ".\n"
    t = T["S2_BUMAGI"]
    t = t[t["h"] == h]
    cols = ["бумага", "строк (исх.)", "строк (тек.)", "исходная", "текущая", "Δ тек./исх."] + (["UPR8.XG5.I5"] if h == 5 else [])
    s += f"\nПо бумагам h{h} (средняя потеря бумаги за 2017–2025 — слагаемое М17):\n\n" + table(cols, [[r.ticker, r.n_orig, r.n_cur, f(r.q_orig), f(r.q_cur), sg(r.delta_pct)] + ([f(r.q_cur_i5)] if h == 5 else []) for r in t.itertuples()])
    return s


def sec_2019(T: dict) -> str:
    t = T["S2_2019"]
    s = "### 2.4 2019 рядом с целями теста 2019\n\nГод 2019: пул и М17 года совпадают, потому что у всех бумаг в 2019 одинаковое число строк. Цель — таблица 3.3 (тест 2019), `Целевые_значения_глава3.md`.\n\n"
    return s + table(["ряд", "h", "примечание", "строк", "пул 2019", "М17 2019", "цель теста 2019", "откл. пула", "откл. М17"], [[NAME[r.spec] + f" ({r.spec_id})", int(r.h), r.note, r.n_rows_2019, f(r.pool_2019), f(r.M17_2019), f(r.target_test2019, 3), sg(r.dev_pool_pct), sg(r.dev_M17_pct)] for r in t.itertuples()])


def sec_dm(T: dict) -> str:
    d = T["S3_DM"]
    cols = ["ряд", "h", "база", "окно", "строк", "T", "лаг", "М17 XGB", "М17 базы", "разница", "лучше/хуже", "DM (HLN)", "p (XGB лучше)", "p (обратная)", "p двусторонний", "p Холм"]

    def row(r):
        w = C.word(r.rel_pct) if np.isfinite(r.rel_pct) else "—"
        return [NAME[r.spec], int(r.h), f"{r.base_id} ({r.base})", r.window, "—" if not np.isfinite(r.n_rows) else int(r.n_rows), "—" if not np.isfinite(r.T) else int(r.T), "—" if not np.isfinite(r.lag) else int(r.lag),
                f(r.m17_x), f(r.m17_base), sg(r.rel_pct), w, f(r.dm_hln, 3), pv(r.p_one), pv(r.p_rev), pv(r.p_two), pv(r.p_holm) if np.isfinite(r.p_holm) else "—"]
    m = d[d["main"] == "да"]
    s = ("## 3. С3. Против HAR-J\n\nОсновная таблица: точная HAR-J выпуска R14 (роль exact), окно full, шесть строк (2 спецификации × 3 горизонта). Разница = 100·(М17 XGBoost / М17 HAR-J − 1): отрицательная — XGBoost лучше. "
         "DM — `stat.core.dm_m17` (Ньюи — Уэст, Бартлетт, поправка HLN); положительная статистика — XGBoost лучше; p — односторонний (H1: XGBoost лучше), обратной гипотезы и двусторонний. Холм — по шести строкам (m = 6; строка без ряда имеет p = 1). Описательная таблица, решений по ней нет.\n\n")
    s += "### 3.1 Основные строки\n\n" + table(cols, [row(r) for r in m.itertuples()])
    for r in m[m["status"] != "ок"].itertuples():
        s += f"\nСтрока {NAME[r.spec]} h{int(r.h)}: {r.status}.\n"
    rest = d[(d["main"] == "нет") & (d["status"] == "ок")]
    s += "\n### 3.2 Справочные строки (простая R14, печатный HAR-J, окна 2022–2025 и 2019, UPR8.XG5.I5)\n\nОкно 2019 — один год, мало наблюдений.\n\n" + table(cols, [row(r) for r in rest.itertuples()])
    return s


BASE_NAME = {"exact": "точная R14", "simple": "простая / рекомендованная R14", "print": "печатная HAR-J диссертации"}
BASE_VS = {"exact": "точной R14", "simple": "простой / рекомендованной R14", "print": "печатной HAR-J диссертации"}  # «против …»


def sign_note(d: pd.DataFrame) -> str:
    """Одна нейтральная строка из csv: у каких (спецификация, h) знак разницы зависит от выбранной HAR-J — перечень разниц и p (одност.) по всем базам этого горизонта."""
    out = []
    for r in d.itertuples():
        av = [(b, getattr(r, f"{b}_rel_pct"), getattr(r, f"{b}_p_one")) for b in ("exact", "simple", "print") if getattr(r, f"{b}_status") == "ок" and np.isfinite(getattr(r, f"{b}_rel_pct"))]
        if len({np.sign(x[1]) for x in av}) > 1:
            out.append(f"{NAME[r.spec]} h{int(r.h)}: " + ", ".join(f"против {BASE_VS[b]} {sg(x)} (p одност. {pv(p)})" for b, x, p in av))
    return ("Знак сравнения с HAR-J зависит от того, какая HAR-J взята — " + "; ".join(out) + ".") if out else "Знак сравнения с HAR-J не зависит от того, какая HAR-J взята."


def protiv_block(T: dict) -> str:
    """Сводка «против какой HAR-J» (S5_PROTIV_HARJ): три базы рядом, разница % и p (одност. «XGBoost лучше», двуст.), графа «по целям»; под таблицей — одна нейтральная строка."""
    d = T["S5_PROTIV_HARJ"]
    head = ["ряд", "h"] + [f"{BASE_NAME[b]}: {x}" for b in ("exact", "simple", "print") for x in ("разница", "p одност.", "p двуст.")] + ["по целям документа (бустинг против HAR-J)"]
    rows = []
    for r in d.itertuples():
        cells = []
        for b in ("exact", "simple", "print"):
            ok = getattr(r, f"{b}_status") == "ок"
            cells += [sg(getattr(r, f"{b}_rel_pct")), pv(getattr(r, f"{b}_p_one")), pv(getattr(r, f"{b}_p_two"))] if ok else ["—", "—", "—"]
        rows.append([NAME[r.spec], int(r.h)] + cells + [sg(r.target_pct, 1)])
    s = ("Окно full, М17 на общих строках пары (дата × бумага); разница = 100·(М17 XGBoost / М17 HAR-J − 1); p — DM проекта (Ньюи — Уэст, HLN): односторонний (H1: XGBoost лучше) и двусторонний, без поправки. "
         "«По целям» — число документа `" + str(d["target_source"].iloc[0]) + "` (строка XGBoost таблицы «Бустинги против HAR-J»), не измерение.\n\n" + table(head, rows))
    s += "\nHAR-J: " + "; ".join(f"h{int(r.h)} — точная {r.exact_id}, простая {r.simple_id}, печатная {r.print_id}" for r in d[d["spec"] == "orig"].itertuples()) + ".\n"
    miss = [f"{NAME[r.spec]} h{int(r.h)}, {BASE_NAME[b]}: {getattr(r, f'{b}_status')}" for r in d.itertuples() for b in ("exact", "simple", "print") if getattr(r, f"{b}_status") != "ок"]
    s += ("Нет ряда: " + "; ".join(miss) + ".\n" if miss else "") + "\n" + sign_note(d) + "\n"
    return s


def sec_protiv(T: dict) -> str:
    return "### 3.3 Сводка: против какой HAR-J\n\n" + protiv_block(T)


def sec_para(T: dict) -> str:
    p = T["S4_PARA"]
    s = "## 4. С4. Исходная против текущей\n\na — текущая, b — исходная (печатный ряд). Разница = 100·(М17 текущей / М17 исходной − 1): отрицательная — текущая лучше. Общие строки — пересечение (дата × бумага); DM — только на общих. Число строк напечатано.\n\n"
    s += "Столбец «p Холм (m = 3)» (дополнение 04.12, круг 2): Холм по трём горизонтам внутри окна, только для строк «общие строки» основной текущей версии; сырые p — рядом без изменений.\n\n"
    return s + table(["h", "текущая", "строки", "окно", "строк исх.", "строк тек.", "строк общих", "М17 исх.", "М17 тек.", "D1 исх.", "D1 тек.", "разница", "лучше/хуже", "DM (HLN)", "p (тек. лучше)", "p (обратная)", "p двусторонний", "p Холм (m = 3)"],
                     [[int(r.h), NAME[r.cur_spec], r.scope, r.window, r.n_rows_orig, r.n_rows_cur, r.n_rows, f(r.m17_orig), f(r.m17_cur), f(r.d1_orig), f(r.d1_cur), sg(r.rel_pct), C.word(r.rel_pct), f(r.dm_hln, 3), pv(r.p_one), pv(r.p_rev), pv(r.p_two), pv(r.p_holm)] for r in p.itertuples()])


def render_key(T: dict) -> str:
    """Ключевые числа: на каждую спецификацию и h — D1, М17 full, 2019 (М17 года) и отклонения, разница к точной HAR-J R14 и p (из csv)."""
    from . import spec_md2  # noqa: PLC0415 — как в `render`
    I, Y, D = T["S2_ITOG"], T["S2_2019"], T["S3_DM"]
    rows = []
    for r in I.itertuples():
        y = Y[(Y["spec"] == r.spec) & (Y["h"] == r.h)].iloc[0]
        d = D[(D["spec"] == r.spec) & (D["h"] == r.h) & (D["base"] == "exact") & (D["window"] == "full")].iloc[0]
        rows.append([NAME[r.spec], r.spec_id, int(r.h), f(r.D1), f(r.M17), f(r.M17_strict), f(y.M17_2019), f(y.target_test2019, 3), sg(y.dev_M17_pct), sg(r.dev_M17_pct),
                     f"{d.base_id}: {sg(d.rel_pct)}" if np.isfinite(d.rel_pct) else f"{d.base_id}: нет ряда", pv(d.p_one), pv(d.p_two), pv(d.p_holm) if np.isfinite(d.p_holm) else "—"])
    return ("# KLYUCH_CHISLA — ключевые числа листа С (из csv)\n\nРазница к точной HAR-J R14 = 100·(М17 XGBoost / М17 HAR-J − 1), отрицательная — XGBoost лучше. p — односторонний (XGBoost лучше) и двусторонний, Холм m = 6.\n\n"
            + table(["ряд", "id", "h", "D1", "М17 full", "М17 строгое", "М17 2019", "цель 2019", "откл. 2019", "откл. М17 от цели full", "разница к точной HAR-J", "p (одност.)", "p (двуст.)", "p Холм"], rows)
            + "\n## Против какой HAR-J (окно full)\n\n" + protiv_block(T) + spec_md2.key_extra(T))  # дополнение 04.12 (круг 2)


def render(T: dict) -> str:
    """Весь документ из словаря таблиц."""
    s = ("# SPEC_SRAVNENIE — исходная спецификация XGBoost диссертации против текущей (лист С, h1 / h5 / h22)\n\n"
         "Статус: разработка, после аудита выпуска R14; ничего не обучалось. Файл собран скриптом `models_v2/gl3v/xgbfix/spec_run.py --write` из csv этого каталога; `--check` сверяет и ничего не пишет. Окна и определения — `docs/plany/xgb/PRAVILA.md` п. 0.\n"
         "Строки с датой прогноза позже 31.12.2025 в печатных рядах не читались (обрезка при чтении). М17 — по бумагам, D1 — по годам.\n"
         f"Входы: {len(T['VHODY_SHA'])} файлов, sha256 каждого — раздел 10 и `VHODY_SHA.csv` (цели, манифесты FIX, STUPENI.csv, печатные ряды, params_h*.json, источники фактов); `spec_run --check` сверяет sha и называет изменившийся вход. "
         "Дополнение 04.12 (круг 2), после счёта: разделы 5–10 (калибровка, особенности исходного ряда, окно «без 2022», отбор и окна, расхождение с целевым документом, входы).\n\n## Расхождения и пробелы (первыми строками)\n\n" + first_lines(T) + "\n")
    s += sec_origin(T) + "\n## 2. С2. По годам, итоги, 2019, бумаги\n\n" + "\n".join(sec_years(T, h) for h in HS) + "\n" + sec_2019(T)
    it = T["S2_ITOG"]
    s += "\n### 2.5 Итоги и цели full\n\n" + table(["ряд", "h", "строк full", "D1", "М17 full", "строк строгое", "М17 строгое", "цель full", "откл. М17", "откл. D1"],
                                              [[NAME[r.spec] + f" ({r.spec_id})", int(r.h), r.n_rows, f(r.D1), f(r.M17), r.n_rows_strict, f(r.M17_strict), f(r.target_full, 3), sg(r.dev_M17_pct), sg(r.dev_D1_pct)] for r in it.itertuples()])
    from . import spec_md2  # noqa: PLC0415 — дополнение 04.12 (круг 2): разделы 5–10; импорт здесь, чтобы не было цикла (spec_md2 берёт форматирование отсюда)
    return s + "\n" + sec_dm(T) + "\n" + sec_protiv(T) + "\n" + sec_para(T) + spec_md2.render_extra(T)
