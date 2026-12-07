"""Описание модели для раздела 2.2.3 (проект текста; в диссертацию не вносится): общая часть и отличия по горизонтам. Собирается из `m` (`tabl_k7.merge`: мета ячеек), констант кода
и файлов выбора; числа в текст не вписаны. Каждое утверждение несёт ссылку «[n]»; приложение — файл:строка, строки ищутся в коде при сборке (`tabl_refs`). Названия ступеней и форм
в основном тексте — только в скобках при первом упоминании; полный перечень — в приложении.
"""
from __future__ import annotations

import csv
from pathlib import Path

from . import st7_har, st10_har, st12_har, st24_md, tabl_gp, tabl_k7_md
from .consts import EPS, FIXED, NS, OWN_NAMES, RANGES
from .st14_stages import K_SEL
from .tabl_cfg import BLOCK, H1, OPIS, SPRAVKA, VECHER
from .tabl_fmt import num
from .tabl_gp import PARAMS
from .tabl_refs import FORM_REF, Refs


def ru(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def years(ys: list) -> str:
    """Годы подряд — диапазоном: 2017–2020, 2022."""
    out, i = [], 0
    while i < len(ys):
        j = i
        while j + 1 < len(ys) and ys[j + 1] == ys[j] + 1:
            j += 1
        out.append(str(ys[i]) if i == j else f"{ys[i]}–{ys[j]}")
        i = j + 1
    return ", ".join(out)


def groups(c: dict, h: int) -> list:
    """[(якоря, точка сетки, {параметр: значение})] — якоря с одинаковыми гиперпараметрами сведены вместе."""
    by = {}
    for y, mt in sorted(tabl_gp.reps(c["cells"], h).items()):
        by.setdefault((mt.get("setka_point", mt["point"]), tuple(tabl_gp.value(mt, n) for n in PARAMS)), []).append(y)
    return [(ys, pt, dict(zip(PARAMS, vals))) for (pt, vals), ys in by.items()]


def hyper_lines(m: dict, h: int) -> str:
    rows = [f"- {'якорь' if len(ys) == 1 else 'якоря'} {years(ys)}: точка сетки {pt}; " + ", ".join(f"{n} {num(v)}" for n, v in vals.items()) for ys, pt, vals in groups(m["parts"][h]["c"], h)]
    return "\n".join(rows)


def vybor_row(path, stupen: str, forma: str, h: int) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter=";") if (r["stupen"], r["forma"], int(r["h"])) == (stupen, forma, h) and r.get("status", "vybrana") == "vybrana"]
    if len(rows) != 1:
        raise ValueError(f"{Path(path).name}: строк для {stupen} · {forma} h{h} — {len(rows)}, нужна одна")
    return rows[0]


def stupeni_row(path, stupen: str, forma: str, h: int) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter=";") if (r["stupen"], r["forma"], int(r["h"])) == (stupen, forma, h)]
    if len(rows) != 1:
        raise ValueError(f"{Path(path).name}: строк для {stupen} · {forma} h{h} — {len(rows)}, нужна одна")
    return rows[0]


def rel_to(path, R: Refs) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path(R.root).resolve()))
    except ValueError:  # файл вне репозитория (тесты): путь как есть
        return str(path)


def f4(s: str) -> float:
    return float(s.replace(",", "."))


def verdict_word(mine: str, ref: str) -> str:
    a, b = f4(mine), f4(ref)
    return "лучше" if b < a else ("хуже" if b > a else "не отличается")


def head(m: dict) -> str:
    vs = "; ".join(f"h{h} (ступень `{p['stupen']}`, форма прогноза `{p['forma']}`)" for h, p in m["parts"].items())
    return ("# Описание модели «XGBoost по каждому тикеру» для раздела 2.2.3 (проект)\n\n"
            "Проект текста: в диссертацию не вносится. Собирается кодом `python3 -m models_v2.gl3v.xgbtik.tabl_run --write` из меты ячеек, кода пакета и файлов выбора версий; "
            "сверка — `--check`. Каждое утверждение имеет ссылку [n] на файл и строку в приложении А. Модель одна по устройству, версии по горизонтам различаются: "
            f"{vs}. Названия ступеней и форм — только в скобках здесь и в приложении Б.\n")


def general(m: dict, R: Refs) -> str:
    fx, hs = m["fx"], m["horizons"]
    regs = "; ".join(f"{a} — {b}" for a, b in fx["regs"])
    y0, y1 = fx["years"]
    return "\n\n".join([
        "## 1. Общая часть",
        f"**Что прогнозируется.** Для каждой из {m['n_tick']} бумаг и каждого дня t строится прогноз реализованной волатильности RV_{{t+h}} на горизонтах {', '.join(f'h{h}' for h in hs)}. "
        f"Каждый горизонт — отдельная модель (прямой прогноз). Обучается не сама RV, а её логарифм: цель — ln(RV_{{t+h}} + ε), ε = {EPS:.0e} {R('target')}{R('target_group')}{R('eps')}. "
        "Модель бумаги состоит из двух частей: простой линейной опоры и деревьев, которые поправляют опору.",
        f"**Опора.** Это линейная регрессия (метод наименьших квадратов) логарифма цели на: константу; {regs} {R('design')}{R('d0_w0')}{R('m0')}{R('sn0')}{R('v0')}. "
        f"Длины окон средних (в днях): {st10_har.W_DAYS} и {st10_har.M_DAYS} {R('windows_days')}.Опора считается для каждой бумаги отдельно и оценивается только на обучающих строках той же модели: "
        f"у модели настройки — до валидационного года, у итоговой — до прогнозного {R('base_fit')}{R('ols')}.",
        f"*Пол.* Значения d0, w0, m0 не опускаются ниже {st12_har.FLOOR_PCT:g}-го процентиля RV обучающих строк модели {R('floor_pct')}{R('floor_apply')}; цель при оценке опоры тоже ограничена "
        f"снизу этим полом {R('floor_target')}. Цель деревьев пол не меняет.",
        f"*Границы объёма.* Для строк валидации и прогноза v0 ограничивается отрезком от наименьшего до наибольшего v0 на обучающих строках модели (своя бумага, свой якорь) {R('bounds')}{R('clip')}; "
        "обучающие строки границами не затрагиваются.",
        f"*Когда опору посчитать нельзя.* Если у строки хоть один логарифмируемый регрессор не положителен или не определён, её опорой служит средний ln RV обучающих строк {R('fallback')}{R('fallback_use')}; "
        f"если пригодных обучающих строк меньше {st7_har.MIN_ROWS}, так для всех строк {R('minrows')}{R('minrows_def')}.",
        f"**Деревья от опоры.** Деревья — градиентный бустинг XGBoost с потерей MSE ({FIXED['objective']}). Начальное приближение каждой строки — её опора, а не константа: base_score = 0, опора "
        f"передаётся как base_margin {R('booster')}{R('base_margin')}{R('fixed')}. Деревья учатся на разности между целью и опорой, прогноз ŷ = опора + деревья. Входы деревьев: {K_SEL} собственных "
        f"признаков бумаги из {len(OWN_NAMES)} плюс w0 и m0 {R('tree_extra')}{R('k_sel')}. Отбор — по якорю и горизонту: берутся признаки с наибольшим средним по бумагам суммарным приростом (total_gain) "
        f"моделей прошлого якоря, ничья — раньше в списке {R('tree_cols')}{R('select')}; на первом якоре отбора нет — берутся все {len(OWN_NAMES)} {R('first_anchor_all')}. "
        "Какие признаки отобраны на каждом якоре и горизонте — в `OTBOR_PRIZNAKOV_TIK.csv`.",
        f"**Переобучение.** Раз в год, на расширяющемся окне. Якоря — годы {y0}–{y1} {R('anchors')}; модель якоря Y прогнозирует все дни года Y и обучается на строках, у которых дата цели раньше "
        f"1 января года Y {R('split_final')}{R('window_none')}.",
        f"**Выбор гиперпараметров.** Для якоря Y на строках с датой цели раньше 1 января года Y−1 {R('split_tune')} обучается модель, и на валидационном годе Y−1 {R('split_val')} для каждой "
        f"точки сетки и каждого числа деревьев из {', '.join(str(n) for n in NS)} считается QLIKE — среднее r − ln r − 1, где r = RV / exp(ŷ), прогноз снизу ограничен ε, строки RV ≤ 0 не входят "
        f"{R('curve')}{R('qlike')}{R('ns')}. Выбирается одно сочетание на все бумаги: наименьшее среднее по бумагам QLIKE, усреднённое с равными весами по валидационным годам всех якорей до Y "
        f"включительно; ничья — меньшая точка, затем меньшее число деревьев {R('pick_mean')}{R('pick_years')}{R('pick_tie')}{R('pick_common')}. Кривые прошлых якорей берутся из их ячеек; будущих якорей нет "
        f"{R('load_per_year')}. Итоговая модель обучается в выбранной точке на обучающих строках года {R('final_model')}{R('final_fit')}. Все значения проверяются на диапазоны таблицы 2.6 {R('check_params')}{R('ranges')}. "
        "Если на горизонте точка сетки задана заранее (раздел 2), выбирается только число деревьев.",
        f"**Обратное преобразование.** Из логарифма к RV возвращаются с поправкой: прогноз = exp(ŷ + c·s²), снизу не меньше ε {R('form_shifted')}. Здесь s² — дисперсия остатков ln RV − ŷ "
        f"(ddof = 1, строки RV ≤ 0 исключены) {R('s2')}; для итогового прогноза она считается на обучающих строках итоговой модели, то есть в выборке {R('s2_tr_final')}. Доля c — свойство формы, "
        "не обучаемая величина; её значение для каждого горизонта — в разделе 2.",
        f"**Срез времени признаков.** {VECHER} {R('vecher')}. Это слова блока владельца; в коде расчёта признаков это не проверялось (см. оговорки).",
    ])


def form_line(m: dict, p: dict, R: Refs) -> str:
    f = m["forms"][p["h"]]
    ref = R(FORM_REF[p["forma"]]) if p["forma"] in FORM_REF else ""
    return f"**Форма прогноза.** exp(ŷ + {ru(f['c'])}·s²) (форма `{p['forma']}`); {f['s2_text']} {ref}{R('form_shifted')}."


def sec_own(m: dict, p: dict, R: Refs) -> str:
    g = p["c"]["gp"]["grid"]
    grid = f"из сетки из {g['k']} точек (латинский гиперкуб и явные точки)" if g else "из точек сетки (значения ячеек не совпали с файлом сетки — число точек не установлено)"
    return (f"Деревья своей бумаги: {m['n_tick']} моделей на якорь, каждая учится на строках только своей бумаги. Входы — {K_SEL} отобранных признаков + w0 + m0 (на первом якоре все {len(OWN_NAMES)} + w0 + m0). "
            f"Точка сетки и число деревьев выбираются {grid} × {len(NS)} значений числа деревьев, одни на все бумаги {R('grid_t5')}{R('pick_common')}.")


def sec_group(m: dict, p: dict, R: Refs) -> str:
    n, a = m["n_tick"], m["n_anchor"]
    return (f"Деревья общие для {n} бумаг: одна модель на якорь. Она обучается на строках всех {n} бумаг; начальное приближение каждой строки — опора её бумаги {R('g_margin')}, признаки бумаг не нормируются. "
            f"Вес строки равен {num(p['omega'])} у всех бумаг, поэтому своя бумага ничем не выделена {R('g_weight')}{R('g_one')}. "
            f"Каждая бумага даёт строки с датой цели раньше первого дня года модели (настройка — валидационного, итог — прогнозного); опора, пол и границы объёма у каждой бумаги свои {R('g_pool')}. "
            f"Точка сетки не выбирается: она задана заранее (в сетке одна точка — номер {p['point']} файла сетки) {R('g_point')}{R('g_stage')}; на валидации выбирается только число деревьев из {', '.join(str(x) for x in NS)}: "
            f"QLIKE считается отдельно по строкам каждой бумаги {R('g_curve')}, затем усредняется по бумагам и по годам якорей до текущего {R('g_pick')}. Итоговых моделей деревьев — {a} (по одной на якорь), "
            f"а не {n * a}; ещё по одной модели на якорь (без валидационного года) нужно лишь для s² и остатков валидации {R('g_final')}{R('g_val')}. s² считается по строкам своей бумаги, поэтому у каждой бумаги он свой.")


def sec_shrink(m: dict, p: dict, R: Refs) -> str:
    return (f"Деревья своей бумаги, выбранные тем же общим выбором по сетке, что описан в разделе h1; гиперпараметры, опора и входы берутся из ячеек ступени-источника (`{p['src']}`) для h{p['h']} {R('u_source')}. Прогноз усаженный: "
            f"ŷ = опора + {ru(p['w'])} × (ŷ деревьев − опора) {R('u_shrink')}. Доля {ru(p['w'])} задана ступенью, внутри не подбирается {R('u_stage')}. Усадка применена к обучающим строкам, строкам года и строкам "
            f"валидации; s² — дисперсия остатков усаженного ŷ на обучающих строках итоговой модели {R('u_apply')}{R('u_s2')}. Ячейки этой ступени деревьев не хранят, поэтому при её построении деревья "
            f"источника переобучены в его точке {R('u_retrain')}; сверка с источником при w = 1 дала нулевое расхождение (журнал листа, не код) {R('u_repro')}.")


SEC = {"own": sec_own, "group": sec_group, "shrink": sec_shrink}


def by_horizon(m: dict, R: Refs) -> str:
    out = ["## 2. Отличия по горизонтам"]
    for h, p in m["parts"].items():
        out += [f"### h{h}", SEC[p["kind"]](m, p, R), form_line(m, p, R),
                f"**Гиперпараметры по якорям** (из меты ячеек; число деревьев — n_estimators):\n\n{hyper_lines(m, h)}"]
    return "\n\n".join(out)


def direct(m: dict, stupeni, R: Refs) -> str:
    """Прямые строки о слабых местах версий h5 и h22: сравнение со справкой без деревьев той же формы, числа из файлов выбора и STUPENI."""
    out = ["## 3. Прямо о том, что деревья дают"]
    vyb = m["vybor_files"][1][0]
    for h, p in m["parts"].items():
        if h == H1:
            continue
        mine, ref = vybor_row(vyb, p["stupen"], p["forma"], h), stupeni_row(stupeni, SPRAVKA, p["forma"], h)
        dev, full = verdict_word(mine["M17_dev"], ref["M17_dev"]), verdict_word(mine["M17_full"], ref["M17_full"])
        share = f"на h{h} доля деревьев в прогнозе — {ru(p['w'])}; " if p["w"] is not None else f"на h{h} деревья общие для бумаг; "
        r_ref = R.at(rel_to(stupeni, R), f"{SPRAVKA};{p['forma']};{h};", "строка справки без деревьев (dev и full)")
        r_ver = R.at(rel_to(vyb, R), f"{p['stupen']};{p['forma']}", "строка выбранной версии (dev и full)")
        out.append(f"- Прямо: {share}справка без деревьев (опора одна, `{SPRAVKA}`, та же форма `{p['forma']}`) на dev {dev} версии ({ref['M17_dev']} против {mine['M17_dev']}), на full {full} версии "
                   f"({ref['M17_full']} против {mine['M17_full']}) (меньше — лучше; M17 QLIKE; числа из файлов выбора и таблицы ступеней круга 7) {r_ref}{r_ver}.")
    out.append(f"- На h5 и h22 gamma (штраф на разбиение) и остальные параметры, которых нет в таблице 2.6, — как есть в выбранных ступенях: gamma = {FIXED['gamma']}, max_bin = {FIXED['max_bin']}, "
               f"tree_method = {FIXED['tree_method']}, зерно {FIXED['seed']}; отдельной настройки под эти горизонты нет {R('fixed')}.")
    return "\n\n".join(out)


def opora_rows(m: dict):
    """Строки таблицы «опора / итог / HAR-J» (`st24_opora`, csv рядом с описанием); нет файла — None, но для боевого пути описания файл обязателен. Версия итога не совпала с m — ошибка."""
    if not m.get("opis"):
        return None
    p = Path(m["opis"]).with_name(st24_md.CSV_NAME)
    if not p.exists():
        if Path(m["opis"]).resolve() == Path(OPIS).resolve():
            raise ValueError(f"{p.name}: нет файла; сначала `st24_opora --write`")
        return None
    rows = st24_md.parse_csv(p.read_text(encoding="utf-8"))
    for h, part in m["parts"].items():
        r = st24_md.pick(rows, "versiya", h)
        if r is None or (r["stupen"], r["forma"]) != (part["stupen"], part["forma"]):
            raise ValueError(f"{p.name}: версия h{h} не совпала с версией описания; пересобрать `st24_opora --write`")
    return rows


def opora_line(rows: list, h: int, stupeni) -> str:
    """Строка по горизонту: опора без деревьев против итоговой версии на full и 2019 (числа таблицы); если опора на full лучше — причина по строке справки в STUPENI."""
    o, v = st24_md.pick(rows, "opora", h), st24_md.pick(rows, "versiya", h)
    of, vf, o9, v9 = (st24_md.f4(x) for x in (o["full"], v["full"], o["t19"], v["t19"]))  # опора и версия: full и 2019
    s = f"- На h{h} опора без деревьев на full {verdict_word(vf, of)} итоговой версии ({of} против {vf}), на {st24_md.T19} {verdict_word(v9, o9)} ({o9} против {v9})"
    if h == H1 or f4(of) >= f4(vf):
        return s + "."
    r = stupeni_row(stupeni, SPRAVKA, o["forma"], h)
    why = [("эта пара — справка, в выбор версий справки не входят" if r["spravka"] == "да" else ""),
           (f"условие отбора не выполнено: {r['prichina_otkaza']}" if r["prichina_otkaza"] else "по условиям отбора отказа нет")]
    return s + "; " + "; ".join(x for x in why if x) + f" (строка справки в {Path(stupeni).name})."


def opora_section(rows: list, stupeni) -> str:
    """Две фразы о вкладе опоры и деревьев, строки по горизонтам и таблица из построителя `st24_md` (без названий ступеней — они в приложении Б)."""
    head = ("На h5 и h22 основную точность даёт HAR-опора, деревья вносят поправку. Рядом — опора без деревьев, итоговая версия и базовая HAR-J по трём горизонтам, "
            f"на full и на {st24_md.T19} (меньше — лучше).")
    if st24_md.pick(rows, "sravn", max(st24_md.HS)):
        head += f" Строка сравнения — прежняя версия h22 по правилу блока {BLOCK} (деревья с усадкой к опоре)."
    return "\n\n".join(["### Опора и деревья: что даёт каждая часть", head, "\n".join(opora_line(rows, h, stupeni) for h in st24_md.HS), st24_md.tables_block(rows)])


def ranges(m: dict) -> str:
    n_in, n_all, bad = m["gp"]["pairs"]
    word = "все внутри диапазонов" if not bad else "вне диапазонов: " + ", ".join(f"h{h} {y}" for h, y in bad)
    lim = "; ".join(f"{n} {num(RANGES[n][0])}–{num(RANGES[n][1])}" for n in PARAMS)
    return (f"## 4. Диапазоны таблицы 2.6\n\nПроверено кодом по каждой паре (h, якорь), все восемь параметров: {n_in} из {n_all} пар — {word}. Диапазоны: {lim}.\n\n{tabl_k7_md.pair_matrix(m)}")


def caveats(m: dict) -> str:
    return "\n".join([
        "## 5. Оговорки: чего по коду установить нельзя", "",
        "- Число листьев деревьев не сохраняется: в ячейках только параметры, число деревьев и коэффициенты опоры.",
        f"- Версия по горизонтам выбрана по правилу блока {BLOCK} (лучшая по dev среди допущенных пар); код этого правила не содержит. Доли c и w заданы формой и ступенью, не обучаются.",
        "- Для горизонта с усадкой ячейки хранят только параметры, точку и ключ источника: опора, входы и коэффициенты взяты из ячеек источника; их соответствие проверено по ключу источника и параметрам "
        "(`tabl_k7.check_shrink`), а не по самим деревьям.",
        "- Для горизонта с общими деревьями в мете ячеек `point` = номер в сетке из одной точки, а номер точки в файле сетки — в поле `setka_point`; в таблице использован второй.",
        "- Фраза о вечерней сессии — слова блока владельца; определения самих признаков (перечень — `consts.OWN_NAMES`) и расчёт RV по сессиям в этом файле не проверялись.",
        "- Смысл поправки c·s² в коде не объяснён; здесь описана только формула.",
        "- Отсутствие утечки будущего в выборе и обучении закрыто тестами пакета, а не этим файлом; здесь описаны только правила окон.",
    ])


def text(m: dict, stupeni, refs: Refs | None = None) -> str:
    R = refs or Refs()
    op = opora_rows(m)
    direct_md = direct(m, stupeni, R) + (("\n\n" + opora_section(op, stupeni)) if op else "")
    body = [head(m), general(m, R), by_horizon(m, R), direct_md, ranges(m), caveats(m)]
    vers = "\n".join(f"- h{h}: ступень `{p['stupen']}`, форма `{p['forma']}`, {tabl_k7_md.KIND[p['kind']]}" for h, p in m["parts"].items())
    vers += "".join(f"\n- {st24_md.LABEL[r['kind']]} h{r['h']}: ступень `{r['stupen']}`, форма `{r['forma']}`" for r in (op or []) if r["kind"] in ("opora", "sravn"))
    body += ["## Приложение А. Ссылки на код: файл:строка\n\n" + R.appendix(), "## Приложение Б. Версии по горизонтам\n\n" + vers]
    return "\n\n".join(body) + "\n"
