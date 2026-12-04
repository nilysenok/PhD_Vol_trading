"""Тексты выходов: `USTOYCHIVOST.md` и csv. Все числа берутся из словаря `build.compute`; вписанных чисел нет (м11)."""
from __future__ import annotations

from . import build, meas, spec


def f4(x, nd: int = 4) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def pc(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f} %".replace(".", ",")


def yn(b) -> str:
    return "да" if b else "нет"


def _row(*cells) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def first_line(R: dict) -> str:
    """Вывод: «цель держится / не держится при …» — механически из чисел; условия потери цели перечислены с числами."""
    v, m = build.verdict(R), R["boots"][0]
    g = f4(spec.GOAL, 3)
    head = f"Вывод: цель {g} " + ("не держится по точке" if v["point_lost"] else f"держится по точке (М17 full {f4(R['point'])}, запас {pc((spec.GOAL - R['point']) / spec.GOAL, 2)})")
    parts = []
    if v["case"] != "П1":
        parts.append(f"блочном бутстрапе по датам (цель {'внутри' if v['case'] == 'П2' else 'ниже'} [p10; p90] = [{f4(m['p10'], 3)}; {f4(m['p90'], 3)}], М17* ≤ {g} в {pc(m['share_le'])} выборок)")
    n_t, n_y, n_w = len(R["loto"]), len(R["without_year"]), len(R["windows"])
    if v["tickers"]:
        parts.append(f"исключении одной бумаги ({len(v['tickers'])} из {n_t}: {', '.join(v['tickers'])})")
    if v["years"]:
        parts.append(f"исключении одного года ({len(v['years'])} из {n_y}: {', '.join(map(str, v['years']))})")
    if v["windows"]:
        parts.append(f"сдвиге окна ({len(v['windows'])} из {n_w})")
    return head + ("; не держится при " + "; ".join(parts) if parts else "; держится при всех проверках карточки") + "."


def sec_boot(R: dict) -> list:
    o = ["## 2. Блочный бутстрап по датам (М2)", "",
         f"Единица — дата целиком (17 бумаг вместе), стационарный Политис–Романо, циркулярно; `stat.boot.resample` без правки; a = потеря N1, b ≡ 1, М17* = 1 + Λ*/100. Центровки нет. "
         f"Тождество единичной выборки (вес 1 на каждую дату): {R['identity']!r} против М17 {R['point']!r}, разность {abs(R['identity'] - R['point']):.1e}.", "",
         _row("строка", "блок", "seed", "B", "доля М17* ≤ цели", "p10", "p50", "p90", "2,5 %", "97,5 %", "смещение", "sd", "невалидных"), _row(*["---"] * 13)]
    for b in R["boots"]:
        o.append(_row(b["label"], b["block"], b["seed"], b["B"], pc(b["share_le"]), f4(b["p10"], 3), f4(b["p50"], 3), f4(b["p90"], 3), f4(b["p2_5"], 3), f4(b["p97_5"], 3),
                      f4(b["bias"], 4), f4(b["sd"], 3), b["n_invalid"]))
    m = R["boots"][0]
    ym = R["yearly"]["m17y"]
    o += ["", f"Исход §4 карточки: **{R['case']}** (положение цели {f4(spec.GOAL, 3)} относительно [p10; p90] основной строки). Интервал 10–90 % — по карточке; 2,5–97,5 % — дополнительно, по просьбе владельца о доверительном интервале "
          f"(процентильный, без поправок). Ширина: sd М17* {f4(m['sd'], 3)} при точке {f4(R['point'])}; годовые М17_y различаются от {f4(ym.min())} до {f4(ym.max())} (раздел 4), и число дат каждого года в выборке случайно. "
          "Вклад дат отдельного года в ширину интервала в этом листе не измерялся.", ""]
    return o


def sec_tickers(R: dict) -> list:
    o = ["## 3. Бумаги (М1) и без каждой бумаги (М3)", "", _row("бумага", "q_i (QLIKE за full)", "М17 без бумаги", "цель теряется"), _row(*["---"] * 4)]
    for t in R["q"].index:
        o.append(_row(t, f4(R["q"][t]), f4(R["loto"][t]), yn(meas.lose(R["loto"][t]))))
    lo = R["loto"]
    o += ["", f"Цель теряется при исключении {len(build.verdict(R)['tickers'])} из {len(lo)} бумаг; min {f4(lo.min())} ({lo.idxmin()}), max {f4(lo.max())} ({lo.idxmax()}), размах {f4(lo.max() - lo.min())}. "
          f"Бумаг с q_i > цели: {int((R['q'] > spec.GOAL).sum())}. Механика среднего: исключение бумаги с q_i ниже порога (17·М17 − 16·цель = {f4(17 * R['point'] - 16 * spec.GOAL)}) поднимает среднее выше цели — свойство среднего, не вывод о модели.", ""]
    return o


def sec_years(R: dict) -> list:
    y, t = R["yearly"], R["totals"]
    o = ["## 4. По годам 2017–2025 в двух усреднениях (владелец) и без каждого года (М4)", "",
         "«По годам, как в таблице 3.2» — годовое значение: пул строк года (`evalq.by_year`, evalq.py:66-68), итог — простое среднее девяти годовых (D1: `evalq.d1`, evalq.py:71-74; `tab3/metr.py:81-83`, итог таблицы 3.2 — `tab3/tabs_full.py:32`; "
         "m17.py:3-4: исходный способ диссертации). Замечание: годовые строки таблицы 3.2 R14 (`tabs_full.py:24`) печатают М17_y, а итог — D1; здесь оба усреднения даны полностью и раздельно. "
         "«По бумагам» — за год среднее по 17 бумагам от средней потери бумаги за год (`m17.m17_by_year`).", "",
         _row("год", "по годам (пул строк)", "по бумагам (М17_y)", "строк", "бумаг", "М17 без этого года", "цель теряется"), _row(*["---"] * 7)]
    for yr in y.index:
        o.append(_row(yr, f4(y.loc[yr, "pooled"]), f4(y.loc[yr, "m17y"]), int(y.loc[yr, "n_rows"]), int(y.loc[yr, "n_tickers"]), f4(R["without_year"][yr]), yn(meas.lose(R["without_year"][yr]))))
    o += [_row("**итог: среднее девяти годовых**", f"**{f4(t['mean_pooled'])}** (= D1 {f4(t['d1'])})", f"**{f4(t['mean_m17y'])}**", int(y["n_rows"].sum()), "", "", ""),
          _row("**М17 full (бумага → все годы)**", "", f"**{f4(t['m17_full'])}**", "", "", "", "")]
    c = R["crisis"]
    o += ["", f"М17 full не равен среднему годовых М17_y ({f4(t['m17_full'])} против {f4(t['mean_m17y'])}) и пулу ({f4(t['d1'])}): другое взвешивание лет. Срезы `m17.CRISES` (целые годы): "
          + "; ".join(f"{k} {f4(v)}" for k, v in c.items()) + " («только …» — справка, с целью не сравнивается). "
          f"Цель теряется при исключении {len(build.verdict(R)['years'])} из {len(R['without_year'])} лет: исключение обычного года поднимает долю кризисных 2020 и 2022 — свойство среднего.", ""]
    return o


def sec_windows(R: dict) -> list:
    o = ["## 5. Окна (М5) и справка (М6)", "", _row("окно", "лет", "М17", "цель теряется"), _row(*["---"] * 4)]
    for w in R["windows"]:
        o.append(_row(f"{w['from']}–{w['to']}", w["len"], f4(w["m17"]), yn(meas.lose(w["m17"]))))
    e, d = R["extra"], R["D"]
    o += ["", f"Окон с М17 > цели: {len(build.verdict(R)['windows'])} из {len(R['windows'])}. Справка без порогов: М17 2022–2025 {f4(e['m17_2022_2025'])}; без сессий выходного дня (толкование (8); исключено {e['n_weekend']} строк) "
          f"{f4(e['m17_no_weekend'])}; dev (t⁺ ≤ 31.12.2021) из ряда {f4(R['D']['m17_dev'])}.", ""]
    return o


def sec_2019(R: dict) -> list:
    t, s = R["t2019"], R["y2019_series"]
    eq = abs(t["qlike_m17"] - round(s["m17"], 4)) < 1e-4
    return ["## 6. Год 2019 двумя способами (цель теста 2019: " + f4(spec.GOAL_2019, 3) + ")", "",
            _row("способ", "QLIKE (М17)", "строк", "против цели"), _row(*["---"] * 4),
            _row("год 2019 скользящей валидации (из ряда full)", f4(s["m17"]), s["n"], f"{f4(s['m17'] - spec.GOAL_2019, 4)} ({'ниже цели' if s['m17'] <= spec.GOAL_2019 else 'выше цели'})"),
            _row(f"протокол «тест 2019» проекта (`{t['id']}`, `TAB/T2019/T2019.csv`, только чтение)", f4(t["qlike_m17"]), t["n"], f"{f4(t['qlike_m17'] - spec.GOAL_2019, 4)} ({'ниже цели' if t['qlike_m17'] <= spec.GOAL_2019 else 'выше цели'})"),
            "", f"Числа {'совпадают' if eq else 'РАСХОДЯТСЯ'} (обучение шага 2019 — только пары с t⁺ ≤ 31.12.2018; отбор версии шёл на dev 2017–2021, включающем 2019 — тест не вне выборки отбора, (58)). "
            f"Для справки: исходное число диссертации (табл. 3.5) {f4(t['diss_t35'], 3)}.", ""]


def sec_params(R: dict) -> list:
    p = R["params"]
    c = p["cfg"]
    return ["## 7. Параметры, оценки, переоценка (по `decisions_HJ22.json` шаг N1; `upr8/harj.py`; `t1s5/spec.py:92-96`)", "",
            f"- Параметров: **{p['params']}** = {p['slopes']} наклона ({', '.join(p['regs'])}) + {p['intercepts']} свободных членов (по бумагам, `het = {c['het']}`); число сверено с `cx.params`.",
            f"- Переоценка: каждые {p['k']} г. (`k = {p['k']}`), расширяющееся окно, МНК по ln(y + 1e-10), якоря {p['anchors_full'][0]}…{p['anchors_full'][-1]} "
            f"(`C5.anchor(y, k)`, harj.py:89).",
            f"- Оценок (якоря × параметры): dev — {len(p['anchors_dev'])} × {p['params']} = **{p['est_dev']}**; full — {len(p['anchors_full'])} × {p['params']} = **{p['est_full']}**. "
            "Якоря dev входят в якоря full (те же обучающие пары), поэтому 100 и 180 не складываются.", ""]


def sec_n1(R: dict) -> list:
    p = R["params"]
    return ["## 8. Что содержит N1 и чем отличается от канонической HAR-J", "",
            _row("компонента", "N1", "каноническая HAR-J (Corsi 2009; Andersen–Bollerslev–Diebold 2007)"), _row(*["---"] * 3),
            _row("дневная ln RV^d", yn(p["d"]), "да"), _row("недельная ln RV^w", yn(p["w"]), "да"), _row("месячная ln RV^m", yn(p["m"]), "да"),
            _row("w и m раздельно", yn(p["w_separate"]), "да"),
            _row("скачок", f"{yn(p['jump'])}: доля скачка за 22 сессии (`{p['jump_form']}`), одна компонента", "да: компонента скачка (в проекте на h1, h5 — ln J_t)"),
            _row("свободный член", f"{p['intercepts']} (по бумагам)", "один общий"), _row("калибровка поправкой", yn(p["calibration"]), "нет"),
            _row("прибавка σ̂²/2 к ln-прогнозу", yn(p["sigma2_half"]), "нет"), "",
            "N1 — HAR-J без дневного члена, со свободными членами по бумагам и скачком в форме доли за 22 сессии; версия не менялась, обучений в этом листе нет.", ""]


def sec_gates() -> list:
    return ["## 9. Что не сделано и оговорки", "",
            "- Часть Б карточки (переоценка раз в 24 месяца) не считалась, по заданию. Реестр не писался, N не менялось (умолчание карточки §5).",
            "- Бутстрап — описательный интервал положения цели, не проверка гипотезы; p-значений в семействе Холма нет.",
            "- Число протокола «тест 2019» — из готового `T2019.csv`, не пересчитывалось; независимой проверки этого листа нет (автор и проверяющий не разделены).",
            "- Статус: исследовательский результат, full просмотрен ранее ((70)); до аудита. Данные 2026 не читались.", ""]


def md(R: dict) -> str:
    D, p = R["D"], R["params"]
    o = [first_line(R), "",
         "Статус: исследовательский результат, до аудита; часть А карточки `docs/plany/ustojchivost_HJ22/KARTOCHKA.md`; 0 обучений; не регистрировалось.", "",
         f"Шапка: sha карточки `{R['card_sha']}`; sha кода листа `{R['code_sha']}`; sha манифеста FIX_h22 `{D['manifest_sha']}`.",
         *[f"Вход `{k}`: `{v}`" for k, v in D["shas"].items()],
         f"Параметры бутстрапа: seed {spec.SEED}, B {spec.B_MAIN}, средний блок {spec.BLOCK_MAIN}; seeds {', '.join(map(str, spec.SEEDS[1:]))} и блоки 22/88 — чувствительность; B {spec.B_NI} — как в UPR8.", "",
         "## 1. Ц0 — сверка", "",
         f"sha обоих рядов совпали с манифестом; М17 full из ряда {R['point']!r} = манифест (отн. допуск {spec.TOL_REL:g}); строк full {len(D['full'])} (после `evalq.align`: rv > 0), бумаг 17, годы 2017–2025; "
         f"М17 dev {R['D']['m17_dev']!r}. Цель {f4(spec.GOAL, 3)}, запас {pc((spec.GOAL - R['point']) / spec.GOAL, 2)} ({f4(spec.GOAL - R['point'], 6)} абсолютно).", "",
         *sec_boot(R), *sec_tickers(R), *sec_years(R), *sec_windows(R), *sec_2019(R), *sec_params(R), *sec_n1(R), *sec_gates()]
    return "\n".join(o)


def _csv(header: list, rows: list) -> str:
    return "\n".join([",".join(header)] + [",".join(repr(x) if isinstance(x, float) else str(x) for x in r) for r in rows]) + "\n"


def csvs(R: dict) -> dict:
    y, wy = R["yearly"], R["without_year"]
    return {
        spec.PREFIX + "BOOT.csv": _csv(["label", "block", "seed", "B", "n_invalid", "share_le_goal", "p2_5", "p10", "p50", "p90", "p97_5", "bias", "sd"],
                                       [[b["label"], b["block"], b["seed"], b["B"], b["n_invalid"], b["share_le"], b["p2_5"], b["p10"], b["p50"], b["p90"], b["p97_5"], b["bias"], b["sd"]] for b in R["boots"]]),
        spec.PREFIX + "TICKERS.csv": _csv(["ticker", "q_i", "m17_without", "goal_lost"], [[t, float(R["q"][t]), float(R["loto"][t]), meas.lose(R["loto"][t])] for t in R["q"].index]),
        spec.PREFIX + "YEARS.csv": _csv(["year", "pooled_by_year", "m17_by_ticker", "n_rows", "n_tickers", "m17_without_year", "goal_lost"],
                                        [[int(a), float(y.loc[a, "pooled"]), float(y.loc[a, "m17y"]), int(y.loc[a, "n_rows"]), int(y.loc[a, "n_tickers"]), float(wy[a]), meas.lose(wy[a])] for a in y.index]
                                        + [["mean_of_nine", R["totals"]["mean_pooled"], R["totals"]["mean_m17y"], "", "", "", ""], ["m17_full", "", R["totals"]["m17_full"], "", "", "", ""]]),
        spec.PREFIX + "WINDOWS.csv": _csv(["window", "years", "m17", "goal_lost"], [[f"{w['from']}-{w['to']}", w["len"], w["m17"], meas.lose(w["m17"])] for w in R["windows"]]
                                          + [["2022-2025", 4, R["extra"]["m17_2022_2025"], ""], ["no_weekend", "", R["extra"]["m17_no_weekend"], ""],
                                             ["y2019_series", 1, R["y2019_series"]["m17"], ""], ["y2019_protocol", 1, R["t2019"]["qlike_m17"], ""]]),
    }


def outputs(R: dict) -> dict:
    return {"USTOYCHIVOST.md": md(R) + "\n", **csvs(R)}
