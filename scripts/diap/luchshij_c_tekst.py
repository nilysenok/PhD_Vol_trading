"""Ц6: текст пакета «для лучшего варианта» — правила словами (заготовка для раздела 2.3, генерируется из полей описания) и таблицы
(десятичная запятая, проценты, каждая строка таблицы ≤ 60 знаков). Данных не читает. Файл вне маски `c_*.py` (`sha_koda`)."""
from __future__ import annotations

import math
import textwrap

import c_variant as VA  # только имена полей и OtkazVarianta; код счёта не меняется

SHIRINA = 60
POLYA = frozenset(VA.OBSHCHIE) | {"strategiya", "urovni", "podtverzhdenie", "vwap", "otkl_atr"}  # все поля описания варианта (нормализованного)
POLYA_VTOROGO = POLYA - set(VA.NELZYA_VO_VTOROM)


class OtkazTeksta(ValueError):
    """В описании поле, для которого у текста правил нет фразы: молчать нельзя."""


def proverit_polya(op):
    """Неизвестное поле варианта или второго правила — отказ (текст не должен молча терять поле)."""
    lishnie = set(op) - POLYA
    vt = op.get("vtoroe")
    if vt:
        lishnie |= {"vtoroe." + k for k in set(vt["opisanie"]) - POLYA_VTOROGO}
        lishnie |= {"vtoroe." + k for k in set(vt) - {"opisanie", "ves_pervogo"}}
    if lishnie:
        raise OtkazTeksta(f"для полей описания нет фразы в тексте правил: {sorted(lishnie)}")
TIRE = "—"
BAR = {"H1": ("часовых барах", 60), "M10": ("10-минутных барах", 10)}
VWAP_YAKOR = {"den": "от начала дня", "ned": "от начала недели (с понедельника)", "mes": "от начала календарного месяца"}
UROVNI = {"S2": "S2", "S1": "S1", "P": "опорного уровня P", "R1": "R1", "R2": "R2"}


def z(x, znakov=2):
    """Число с десятичной запятой; NaN и None — тире; «-0,00» не бывает."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return TIRE
    t = f"{x:.{znakov}f}"
    return (f"{0:.{znakov}f}" if float(t) == 0 else t).replace(".", ",")


def _n(x):
    """Число без хвостовых нулей, запятая."""
    return f"{x:g}".replace(".", ",")


def stroka(t):
    """Строка таблицы: длиннее 60 знаков — ValueError."""
    if len(t) > SHIRINA:
        raise ValueError(f"строка таблицы длиннее {SHIRINA} знаков ({len(t)}): {t!r}")
    return t


def _abzac(t, otstup="- "):
    return textwrap.wrap(t, width=100, initial_indent=otstup, subsequent_indent=" " * len(otstup))


def _sobytie_s5(op):
    p, tv, uv = op["podtverzhdenie"], op["rezhim"] == "proboj", ", ".join(op["urovni"])
    if tv:
        dl = ("закрытие предыдущего бара не выше уровня X, закрытие текущего бара выше X" if p
              else "закрытие предыдущего бара не выше уровня X, максимум текущего бара выше X")
        imya = "пробой"
    else:
        dl = ("закрытие предыдущего бара выше X, минимум текущего бара ≤ X, закрытие текущего бара выше X" if p
              else "закрытие предыдущего бара выше X, минимум текущего бара ≤ X")
        imya = "отскок"
    kor = "Короткое событие — зеркально (сторона определяется тем, откуда пришла цена)." if op["storony"] == "obe" else "Коротких позиций нет."
    return _abzac(f"Уровни X, дающие события: {uv}. Режим «{imya}»{', с подтверждением закрытием бара' if p else ', без подтверждения'}. "
                  f"Длинное событие: {dl}. {kor} Если на баре событий несколько, берётся уровень с наибольшей силой |закрытие − X| / ATR.")


def _sobytie_s6(op):
    k, yakor = _n(op["otkl_atr"]), VWAP_YAKOR[op["vwap"]]
    verh, nizh = f"закрытие ≥ VWAP + {k}·ATR", f"закрытие ≤ VWAP − {k}·ATR"
    dl, imya = (verh, "пробой") if op["rezhim"] == "proboj" else (nizh, "отскок")
    kor = "Короткое событие — вход в противоположную зону." if op["storony"] == "obe" else "Коротких позиций нет."
    return _abzac(f"VWAP считается {yakor} по типичной цене бара (H + L + C)/3, взвешенной на объём, включая текущий бар; ATR — простое среднее "
                  f"истинного диапазона за 14 прошлых торговых дней. Порог отклонения — {k}·ATR. Режим «{imya}». Длинное событие — вход в зону "
                  f"({dl}): на предыдущем баре в зоне не было. {kor}")


def _spisok_filtrov(op):
    s = []
    if op.get("filtr_obem"):
        s.append(f"объём бара не меньше {_n(op['filtr_obem'])} × средний объём бара за 20 прошлых торговых дней")
    if op.get("filtr_rynok"):
        n = op["rynok_sma"]
        s.append(f"индекс IMOEX (закрытие прошлого дня) {'выше' if op['filtr_rynok'] == 'vyshe' else 'по стороне сделки относительно'} SMA({n})"
                 + ("" if op["filtr_rynok"] == "vyshe" else ": длинные выше, короткие ниже"))
    if op.get("filtr_trend"):
        s.append(f"тренд бумаги (закрытие прошлого дня против SMA({op['trend_sma']})): "
                 + ("по тренду" if op["filtr_trend"] == "po_trendu" else "против тренда"))
    if op.get("filtr_shirina"):
        s.append(f"в этот день сигнал той же стороны уже был не менее чем у {op['filtr_shirina']} бумаг")
    return s


def _filtry(op):
    s = _spisok_filtrov(op)
    return _abzac("Фильтры входа: " + "; ".join(s) + ".") if s else _abzac("Фильтров входа нет.")


def _vyhody(op):
    s = []
    if op["perenos"]:
        k = op.get("derzhat_dnej")
        s.append(f"Позиция переносится через ночь и закрывается по цене открытия первого бара, начавшегося не раньше {op['vremya_vyhoda']}, "
                 f"на {k}-й торговый день бумаги после дня {'события' if op.get('vhod_s') else 'входа'}." if k else "Позиция переносится через ночь, по времени не закрывается.")
    else:
        s.append(f"Ночью позиции нет: с открытия первого бара, начавшегося не раньше {op['vremya_vyhoda']}, позиция равна нулю; входов позже нет.")
    if op["vyhod_uroven"]:
        s.append("Выход «возврат к уровню»: " + {("S5", "otskok"): "закрытие достигло соседнего уровня дня в сторону сделки (S2→S1→P→R1→R2)",
                                               ("S5", "proboj"): "закрытие вернулось за пробитый уровень",
                                               ("S6", "otskok"): "закрытие дошло до VWAP",
                                               ("S6", "proboj"): "закрытие вернулось за VWAP"}[(op["strategiya"], op["rezhim"])] + ".")
    for pole, tx in (("stop_atr", "стоп: закрытие хуже цены входа на {} ATR дня входа"), ("cel_atr", "цель: закрытие лучше цены входа на {} ATR"),
                     ("maks_barov", "выход по времени: после {} баров в позиции")):
        if op.get(pole):
            t = tx.format(_n(op[pole]))
            s.append(t[0].upper() + t[1:] + ".")
    s.append("Встречное событие закрывает позицию, не переворачивает; бумага, вышедшая на баре, на нём же не входит.")
    return [x for t in s for x in _abzac(t)]


def _razmer(op):
    s = [f"Размер: доля капитала на бумагу — {_n(op['razmer'])}/17" + (f" × 17/{op['top_n']}" if op["ves"] == "1/N" else "")
         + " (портфель — равные веса, делитель 17, плеча нет)."]
    if op.get("top_n"):
        s.append(f"Одновременно открыто не больше {op['top_n']} бумаг; при нехватке мест — события с наибольшей силой, при равенстве — по алфавиту.")
    if op.get("dopusk_bumagi"):
        d = op["dopusk_bumagi"]
        s.append(f"Допуск бумаги: сумма её результатов за {d['okno_dnej']} прошлых дней больше {_n(d['porog'])}.")
    if op.get("vybor"):
        v = op["vybor"]
        s.append(f"Параметры выбираются по окну {v['okno_dnej']} прошлых дней ({v['kriterij']}), шаг — {v['shag']}, {v['po']}: {len(v['kandidaty'])} кандидатов ({'; '.join(', '.join(f'{k} = {x}' for k, x in c.items()) for c in v['kandidaty'])}).")
    return [x for t in s for x in _abzac(t)]


def _ispolnenie(op):
    """Строка «Исполнение»: обычная (следующий бар) или с отложенным входом `vhod_s` (контракт C_KONTRAKT_DOP2, раздел 2)."""
    if not op.get("vhod_s"):
        return _abzac("Исполнение: решение — по закрытию бара, сделка — по цене открытия следующего бара; на баре сигнала не исполняется, "
                      "разрыв закрытие→открытие достаётся прежней позиции.")
    v = op["vhod_s"]
    mesto = (f"место «не больше {op['top_n']} бумаг» занято с бара сигнала" if op.get("top_n") else "бумага с отложенным входом нового события не берёт")
    return _abzac(f"Исполнение (отложенный вход, vhod_s = {v}): решение о входе — по закрытию бара сигнала; сделка — по цене открытия первого бара "
                  f"того же дня с началом не раньше {v} (если такого бара нет — по открытию первого бара следующего торгового дня бумаги); "
                  f"если следующий бар сам начинается не раньше {v} или лежит в другом дне — обычный вход по его открытию. До входа позиции нет, "
                  f"выходы и события этой бумаги не действуют; {mesto}. Комиссия, стоп и цель считаются от бара фактического входа; "
                  "на баре сигнала не исполняется, разрыв закрытие→открытие достаётся прежней позиции.")


def _vtoroe_vyhod(v2):
    """Выходы второго правила: перенос и срок, возврат к VWAP/уровню, стоп, цель, число баров."""
    if v2["perenos"]:
        k = v2.get("derzhat_dnej")
        s = [", с переносом через ночь" + (f" (закрытие на {k}-й торговый день после дня входа, по открытию первого бара не раньше {v2['vremya_vyhoda']})"
                                          if k else " (по времени не закрывается)")]
    else:
        s = [f", ночью позиции нет (нуль с {v2['vremya_vyhoda']})"]
    if v2["vyhod_uroven"]:
        s.append(", выход при возврате к VWAP" if "vwap" in v2 else ", выход при возврате к уровню")
    for pole, tx in (("stop_atr", "стоп {} ATR"), ("cel_atr", "цель {} ATR"), ("maks_barov", "выход по времени после {} баров")):
        if v2.get(pole):
            s.append(", " + tx.format(_n(v2[pole])))
    return "".join(s)


def _vtoroe(op):
    vt = op.get("vtoroe")
    if not vt:
        return []
    v2 = vt["opisanie"]
    imya = "пробой" if v2["rezhim"] == "proboj" else "отскок"
    fl = _spisok_filtrov(v2)
    return _abzac(f"Второе правило той же стратегии (режим «{imya}», {'только длинные' if v2['storony'] == 'long' else 'обе стороны'}, "
                  f"окно входа {v2['okno_vhoda'][0]}–{v2['okno_vhoda'][1]}"
                  + (f", VWAP {VWAP_YAKOR[v2['vwap']]}" if "vwap" in v2 else "")
                  + (f", уровни {', '.join(v2['urovni'])}" if "urovni" in v2 else "")
                  + (", с подтверждением закрытием бара" if v2.get("podtverzhdenie") else "")
                  + (f", порог {_n(v2['otkl_atr'])}·ATR" if "otkl_atr" in v2 else "")
                  + (f", фильтры: {'; '.join(fl)}" if fl else "")
                  + _vtoroe_vyhod(v2)
                  + f"); итоговая позиция = размер · max({_n(vt['ves_pervogo'])} · позиция первого правила, позиция второго).")


def pravila_slovami(op):
    """Строки заготовки раздела 2.3 по полям описания `op` (канонический JSON): уровни/отклонение, бары, подтверждение, фильтры, окно входа,
    исполнение, выход, перенос, число бумаг, размер, комиссия, второе правило."""
    proverit_polya(op)
    bar, _ = BAR[op["tf"]]
    s = _abzac(f"{op['strategiya']}: сигналы и сделки на {bar}; «день» — бары с началом 10:00–18:59, торги выходных исключены. "
               + ("Уровни дня считаются по максимуму H, минимуму L и закрытию C предыдущего торгового дня: P = (H+L+C)/3, R1 = 2P−L, S1 = 2P−H, "
                  "R2 = P+(H−L), S2 = P−(H−L)." if op["strategiya"] == "S5" else ""))
    s += _sobytie_s5(op) if op["strategiya"] == "S5" else _sobytie_s6(op)
    s += _abzac(f"Входы — только на барах с началом в [{op['okno_vhoda'][0]}; {op['okno_vhoda'][1]}).")
    s += _filtry(op)
    s += _ispolnenie(op)
    s += _vyhody(op) + _razmer(op) + _vtoroe(op)
    return s + _abzac("Комиссия 0,05 % за сторону на каждое изменение позиции.")


def tablica_bumag(pb, sred):
    """Строки таблицы 17 бумаг + «среднее по 17»: доходность в год, просадка, прибыльных дней, экспозиция, сделок в год, сумма результата."""
    w = [8, 8, 8, 8, 8, 8, 8]
    fm = lambda r: [z(r["dohodnost_pct"]), z(r["prosadka_pct"]), z(r["dolya_pribylnyh_dnej_pct"], 1), z(r["ekspoziciya_pct"], 1),  # noqa: E731
                    z(r["sdelok_vhodov_v_god"], 1), z(r["summa_net"] * 100.0)]
    zag = ["Бумага", "Дох.%/г", "Просад.", "Приб.дн", "Эксп.", "Сд/год", "Сумма"]
    st = [stroka(zag[0].ljust(w[0]) + "".join(x.rjust(w[i + 1]) for i, x in enumerate(zag[1:])))]
    for t, r in pb.iterrows():
        st.append(stroka(t.ljust(w[0]) + "".join(x.rjust(w[i + 1]) for i, x in enumerate(fm(r)))))
    st.append(stroka("среднее".ljust(w[0]) + "".join(x.rjust(w[i + 1]) for i, x in enumerate(fm(sred)))))
    return st


def tablica_godov(stroki_r, stroki_v, itog_r, itog_v):
    """Шарп по годам: 2015–2021 (разработка), 2022–2025 и январь–февраль 2026 отдельной строкой; рядом доходность % и входы."""
    st = [stroka("Период".ljust(18) + "Шарп".rjust(8) + "Дох.,%".rjust(9) + "Входов".rjust(8) + "Дней".rjust(7))]

    def r(m, nazv):
        return stroka(nazv.ljust(18) + z(m["sharpe_ew"]).rjust(8) + z(m["dohodnost_pct"]).rjust(9) + str(m["vhodov"]).rjust(8) + str(m["n_dnej"]).rjust(7))
    st += [r(m, f"{m['god']} разр.") for m in stroki_r] + [r(itog_r, "2015–2021 (в год)")]
    st += [r(m, f"{m['god']} пров.") for m in stroki_v[:-1]] + [r(itog_v, "2022–2026 (в год)")]
    st.append(r(stroki_v[-1], "янв–фев 2026*"))
    return st


def tablica_bez_bumag(bez):
    st = [stroka("Без бумаги".ljust(14) + "Шарп".rjust(9) + "Мера,%".rjust(10) + "Дох.,%/г".rjust(10))]
    st += [stroka(t.ljust(14) + z(sh).rjust(9) + z(100 * m, 1).rjust(10) + z(d).rjust(10)) for t, sh, m, d in bez]
    return st


def tablica_butstrapa(boot):
    st = [stroka("Бутстрап".ljust(14) + "Ш>0,%".rjust(7) + "Ш>0,5,%".rjust(8) + "Ш>1,%".rjust(7) + "p5".rjust(7) + "p50".rjust(7) + "p95".rjust(7))]
    for imya, nazv in (("prostoj", "по дням"), ("blochnyj", "блоки ~10 дн.")):
        b = boot[imya]
        st.append(stroka(nazv.ljust(14) + z(100 * b["dolya_0"], 1).rjust(7) + z(100 * b["dolya_05"], 1).rjust(8) + z(100 * b["dolya_1"], 1).rjust(7)
                         + z(b["p5"]).rjust(7) + z(b["p50"]).rjust(7) + z(b["p95"]).rjust(7)))
    return st


def tablica_itoga(pok, ots, mery):
    """Шесть показателей, отставания и мера: R / V / V25 (словари; `ots` — отставания, `mery` — меры по окнам)."""
    okna = ("R", "V", "V25")
    st = [stroka("показатель".ljust(16) + "".join(o.rjust(11) for o in okna))]
    for nazv, k, n in (("Шарп", "sharpe_ew", 2), ("Доходность, %", "dohodnost_pct", 2), ("Просадка, %", "prosadka_pct", 2),
                       ("Приб. дней, %", "dolya_pribylnyh_dnej_pct", 2), ("Экспозиция, %", "ekspoziciya_pct", 2), ("Сделок в год", "sdelok_vhodov_v_god", 2)):
        st.append(stroka(nazv.ljust(16) + "".join(z(pok[o][k], n).rjust(11) for o in okna)))
    for nazv, k in (("Отст. Шарп, %", "sharpe_ew"), ("Отст. дох., %", "dohodnost_pct"), ("Отст. просад, %", "prosadka_pct"), ("Отст. приб.дн, %", "dolya_pribylnyh_dnej_pct")):
        st.append(stroka(nazv.ljust(16) + "".join(z(100 * ots[o][k], 1).rjust(11) for o in okna)))
    st.append(stroka("Мера, %".ljust(16) + "".join(z(100 * mery[o], 1).rjust(11) for o in okna)))
    return st


def tablica_sosedej(stroki, baza):
    """Соседи (строки `ustoj_prosmotry.csv` одной базы): подпись, Шарп R, Шарп V, мера V; итог — доля Шарпа V > 0 и с тем же знаком, что у базы."""
    st = [stroka("Сосед (параметр → куда)".ljust(28) + "Шарп R".rjust(10) + "Шарп V".rjust(11) + "Мера V,%".rjust(11))]
    for r in stroki:
        st.append(stroka(f"{r['parametr']} {r['kuda']}"[:28].ljust(28) + z(_f(r["R_sharpe_ew"])).rjust(10) + z(_f(r["V_sharpe_ew"])).rjust(11)
                         + z(100 * _f(r["V_mera"]), 1).rjust(11)))
    return st


def _f(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")
