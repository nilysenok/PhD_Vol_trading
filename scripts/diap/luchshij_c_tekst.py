"""Ц6: текст пакета «для лучшего варианта» — правила словами (заготовка для раздела 2.3, генерируется из полей описания) и таблицы
(десятичная запятая, проценты, каждая строка таблицы ≤ 60 знаков). Данных не читает. Файл вне маски `c_*.py` (`sha_koda`)."""
from __future__ import annotations

import math
import textwrap

import c_variant as VA  # только имена полей и OtkazVarianta; код счёта не меняется

SHIRINA = 60
NOVYE = frozenset(VA.NOVYE_POLYA)  # поля круга 10 (ДОП3 разделы 2–3): фразы проверяет `test_c_c10_otchet`
POLYA = (frozenset(VA.OBSHCHIE) - NOVYE) | {"strategiya", "urovni", "podtverzhdenie", "vwap", "otkl_atr"}  # поля до круга 10 (их обходит прежний тест)
POLYA_C11 = frozenset(VA.POLYA_C11)  # поля круга 11 (ДОП4 разделы 1 и 12): фразы — `_propusk_indeks`, `_propusk_pered_pereryvom`, `_predel_dnya`
POLYA_VSE = POLYA | NOVYE  # поля описания варианта до круга 11 (нормализованного); поля круга 11 — `POLYA_C11` (их обходят тесты листа Ц13е)
POLYA_C12 = frozenset(VA.POLYA_C12)  # поля круга 12 (ДОП5 раздел 1): фразы — `_otbor_bumag`, `_ves_atr`, `_sobytie_s6`, `_chast_vyhod`; во втором правиле их нет
POLYA_C13 = frozenset(VA.POLYA_C13)  # поле круга 13 (ДОП6 раздел 1): абзац — `luchshij_c_portfel.slovami`; во втором правиле портфеля нет
POLYA_C23 = frozenset(VA.POLYA_C23)  # поле круга 23 (ДОП7): фраза — `_vyhod_rost`; во втором правиле его нет
POLYA_C43 = frozenset(VA.POLYA_C43)  # поле круга 43 (ДОП8): фраза — в `_sobytie_s5` (`_ryad_signala`); во втором правиле его нет
POLYA_VTOROGO = POLYA -set(VA.NELZYA_VO_VTOROM) - {"top_n"}  # прежний состав; `top_n` второго правила — круг 10 (ДОП3 раздел 9, п. 7)
POLYA_VTOROGO_VSE = POLYA_VSE - set(VA.NELZYA_VO_VTOROM)
POLYA_VTOROGO_C11 = POLYA_C11 - set(VA.NELZYA_VO_VTOROM)  # `predel_ubytka_dnya_pct` во втором правиле нельзя


class OtkazTeksta(ValueError):
    """В описании поле, для которого у текста правил нет фразы: молчать нельзя."""


def proverit_polya(op):
    """Неизвестное поле варианта или второго правила — отказ (текст не должен молча терять поле)."""
    lishnie = set(op) - POLYA_VSE - POLYA_C11 - POLYA_C12 - POLYA_C13 - POLYA_C23 - POLYA_C43 - set(VA.POLYA_C65)  # POLYA_C65 (ДОП9): фраза — `_vyhod_plyus`; во втором правиле поля нет
    vt = op.get("vtoroe")
    if vt:
        lishnie |= {"vtoroe." + k for k in set(vt["opisanie"]) - POLYA_VTOROGO_VSE - POLYA_VTOROGO_C11}
        lishnie |= {"vtoroe." + k for k in set(vt) - {"opisanie", "ves_pervogo"}}
    if lishnie:
        raise OtkazTeksta(f"для полей описания нет фразы в тексте правил: {sorted(lishnie)}")
TIRE = "—"
BAR = {"H1": ("часовых барах", 60), "M10": ("10-минутных барах", 10)}
VWAP_YAKOR = {"den": "от начала дня", "ned": "от начала недели (с понедельника)", "mes": "от начала календарного месяца"}
UROVNI = {"S3": "S3", "S2": "S2", "S1": "S1", "P": "опорного уровня P", "R1": "R1", "R2": "R2", "R3": "R3"}
PERIOD = {"den": "предыдущего торгового дня", "ned": "предыдущей торговой недели (ISO)", "mes": "предыдущего календарного месяца"}
VID = {"klass": "P = (H+L+C)/3, R1 = 2P−L, S1 = 2P−H, R2 = P+(H−L), S2 = P−(H−L)",
       "fibo": "P = (H+L+C)/3, R1, R2, R3 = P + 0,382·(H−L), P + 0,618·(H−L), P + 1,000·(H−L); S1, S2, S3 — зеркально вниз от P",
       "kamarilya": "P = C, R1, R2, R3 = C + 1,1·(H−L)/12, C + 1,1·(H−L)/6, C + 1,1·(H−L)/4; S1, S2, S3 — зеркально вниз от C",
       "vudi": "P = (H+L+2C)/4, остальные уровни — по формулам классических (R1 = 2P−L, S1 = 2P−H, R2 = P+(H−L), S2 = P−(H−L), "
               "R3 = H+2(P−L), S3 = L−2(H−P))"}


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


def _urovni_tekst(op):
    """Фраза об уровнях S5: вид (`urovni_vid`) и период H, L, C (`urovni_period`); прежний вариант — прежняя фраза."""
    vid, per = op.get("urovni_vid", "klass"), op.get("urovni_period", "den")
    f = VID[vid] + (", R3 = H+2(P−L), S3 = L−2(H−P)" if vid == "klass" and {"S3", "R3"} & set(op["urovni"]) else "")
    nazv = "Уровни дня" if (vid, per) == ("klass", "den") else f"Уровни ({'классические' if vid == 'klass' else vid})"
    return f"{nazv} считаются по максимуму H, минимуму L и закрытию C {PERIOD[per]}: {f}."


def _lestnica(op):
    """Лестница уровней для выхода «возврат к уровню»: семь столбцов, если вид не классический или есть S3/R3, иначе прежние пять."""
    sem = op.get("urovni_vid", "klass") != "klass" or bool({"S3", "R3"} & set(op["urovni"]))
    return "S3→S2→S1→P→R1→R2→R3" if sem else "S2→S1→P→R1→R2"


def _ryad_signala(r, uv):
    """Фраза о ряде сигнала «цена относительно индекса остальных бумаг» (`ryad_signala`; ДОП8)."""
    sd = ("индекс берётся на один шаг сетки времени раньше (на момент предыдущего бара), " if r["sdvig"] else
          "индекс берётся на момент начала самого бара, ")
    return _abzac(f"Событие считается не по цене, а по ряду x = ln(закрытие бумаги) − индекс. Индекс — накопленная по сетке времени сумма "
                  f"среднего изменения ln закрытия остальных 16 бумаг (изменение — от прошлого бара той же бумаги, в том числе через ночь; "
                  f"бумага без бара в этот момент в среднее не входит, бара нет ни у одной — ноль); {sd}используются только закрытия баров, "
                  f"начавшихся не позже. Уровни X, дающие события: {uv} — по максимуму, минимуму и последнему значению ряда x предыдущего "
                  f"торгового дня бумаги, формулы те же, что для цены. Длинное событие — пробой: x предыдущего бара не выше X, x текущего "
                  f"бара выше X. Если на баре событий несколько, берётся уровень с наибольшей силой x − X. Фильтры входа, выходы, ATR, "
                  f"дивиденды и результат — по цене самой бумаги.")


def _sobytie_s5(op):
    p, tv, uv = op["podtverzhdenie"], op["rezhim"] == "proboj", ", ".join(op["urovni"])
    if op.get("ryad_signala"):
        return _ryad_signala(op["ryad_signala"], uv)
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
    if op.get("tf_sobytij"):
        kor += (" Сигнал по закрытию получаса: событие базового правила проверяется только на баре закрытия 30-минутного блока (блоки с :00 и :30 "
                "по часам, закрывающий бар начинается в :20 или :50; нет такого бара — события нет); зона — по закрытию этого бара, VWAP и ATR — "
                "как выше, событие — зона верна на нём и не верна на предыдущем закрытии блока; вход и выходы — на 10-минутных барах.")
    return _abzac(f"VWAP считается {yakor} по типичной цене бара (H + L + C)/3, взвешенной на объём, включая текущий бар; ATR — простое среднее "
                  f"истинного диапазона за 14 прошлых торговых дней. Порог отклонения — {k}·ATR. Режим «{imya}». Длинное событие — вход в зону "
                  f"({dl}): на предыдущем баре в зоне не было. {kor}")


PERERYV = {2: "любой перерыв: хотя бы один календарный день без торгов",
           3: "перерыв не короче выходных",
           4: "перерыв длиннее обычных выходных: праздники и длинные выходные"}


def _propusk_indeks(p):
    """Фраза о пропуске входа по изменению IMOEX внутри дня (`propusk_indeks`: `porog_pct` — снизу, `rost_pct` — сверху; ДОП4 разделы 2 и 12)."""
    usl = []
    if "porog_pct" in p:
        usl.append(f"строго больше {_n(p['porog_pct']).replace('-', '−')} %")
    if "rost_pct" in p:
        usl.append(f"строго меньше {_n(p['rost_pct']).replace('-', '−')} %")
    return (f"изменение индекса IMOEX с закрытия прошлого дня до последнего бара индекса, закрытого строго до бара сигнала (в начале дня, пока "
            f"бара индекса нет, — ноль), {' и '.join(usl)}; равенство границе или нет данных об индексе — вход пропускается, событие не "
            f"переносится, место среди «не больше N бумаг» не занимает, выходы не меняются")


def _propusk_pered_pereryvom(g):
    """Фраза о пропуске входа в день перед перерывом торгов (`propusk_pered_pereryvom` = g ∈ {2, 3, 4}; ДОП4 разделы 3 и 12)."""
    return (f"вход не исполняется в день перед перерывом торгов — после него следующий день общего календаря (объединение дней 17 бумаг) наступает "
            f"не раньше чем через {g} календарных дня после него ({PERERYV[g]}); последний день окна считается днём перед перерывом; событие "
            f"снимается, не переносится, позиция, открытая раньше, держится по своим правилам")


def _chast_vyhod(c):
    """Фраза о частичном выходе по цели у S6 (`chast_vyhod`; ДОП5 раздел 5)."""
    dolya = "половина" if c["dolya"] == 0.5 else f"доля {_n(c['dolya'])}"
    return (f"Частичный выход: {dolya} позиции закрывается после роста на "
            f"{_n(c['cel_atr'])} ATR: когда закрытие бара не ниже цены входа (открытия первого бара отрезка позиции) плюс {_n(c['cel_atr'])} ATR "
            f"дня входа (для короткой — зеркально), эта доля уходит по открытию следующего бара, остаток — по прежним выходам; срабатывает один раз "
            f"на отрезок, на последнем баре отрезка — нет; комиссия — на изменении позиции, код причины и число сделок не меняются.")


def _ves_atr(v):
    """Фраза о весе позиции по прошлому ATR бумаги (`ves_atr`; ДОП5 раздел 3)."""
    pr = f"; вес не больше {_n(v['predel'])}" if v.get("predel") is not None else ""
    return (f"Вес позиции — доля обратно прошлому разбросу цены: ATR бумаги за {v['dnej']} прошлых торговых дней строго до дня входа, делённый на "
            f"её закрытие, обратная величина делится на среднюю по бумагам (среднее весов равно 1); нет такой истории — вес 1{pr}; вес берётся в "
            f"день входа и внутри сделки не меняется, комиссия и результат — от взвешенной позиции; если сумма позиций больше 17/17 капитала, "
            f"позиции этого момента сжимаются пропорционально.")


def _otbor_bumag(o):
    """Фраза об отборе бумаг по прошлому результату этого же правила (`otbor_bumag`; ДОП5 раздел 2)."""
    shag = {"mesyac": "месяца", "kvartal": "квартала", "polgoda": "полугодия"}[o["shag"]]
    okno = f"за {o['okno_mes']} прошлых календарных месяцев" if o["okno_mes"] else "за всю прошлую историю"
    kak = (f"{o['top_k']} бумаг с наибольшей такой суммой (при равенстве — по алфавиту)" if "top_k" in o
           else f"бумаги, где сумма строго больше {_n(o['porog'])}")
    nach = ("Отбор бумаг по прошлому: торгуются только бумаги, где правило в плюсе за прошлую историю: " if "top_k" not in o
            else "Отбор бумаг по прошлому: торгуются только лучшие по прошлой истории: ")
    return (f"{nach}в первый календарный день каждого {shag} считается сумма дневных результатов бумаги по тому же правилу без ограничений "
            f"на число бумаг, {okno}, до этого дня; допускаются {kak}; истории меньше {o['min_mes']} мес. — допущены все 17; новый вход недопущенной бумаги в периоде снимается, "
            f"не переносится, позиции, открытые раньше, выходят по своим правилам.")


def _predel_dnya(x):
    """Фраза о пределе убытка на день (`predel_ubytka_dnya_pct`; ДОП4 раздел 4)."""
    return (f"Предел убытка на день: если суммарный результат всех позиций с начала дня (в % капитала при размере 1; ночной разрыв, комиссия и "
            f"дивиденд — в результате дня) на закрытии бара достигает −{_n(x)} % или хуже, позиции всех бумаг закрываются по открытию следующих "
            f"баров, новых входов до конца дня нет, а отрезки позиций, шедшие через конец этого дня, не продолжаются до конца отрезка; правило "
            f"применяется после остальных выходов (хвост окна, ночной предел, второе правило, стоп по бумаге).")


def _spisok_filtrov(op):
    s = []
    if op.get("propusk_indeks"):
        s.append(_propusk_indeks(op["propusk_indeks"]))
    if op.get("propusk_pered_pereryvom"):
        s.append(_propusk_pered_pereryvom(op["propusk_pered_pereryvom"]))
    if op.get("filtr_obem"):
        s.append(f"объём бара не меньше {_n(op['filtr_obem'])} × средний объём бара за 20 прошлых торговых дней")
    if op.get("filtr_obem_vremya"):
        f = op["filtr_obem_vremya"]
        s.append(f"объём бара не меньше {_n(f['k'])} × средний объём баров бумаги с тем же временем начала за {f['dnej']} её предыдущих дней "
                 f"(дней с таким баром меньше {f['dnej']} — входа нет)")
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


def _vyhod_okno(okno, bar, strategiya=None):
    """Фраза о выходе по средней цене окна [a; b): равные доли по открытию каждого бара окна (раздел 2 ДОП3)."""
    a, b = okno
    n = (int(b[:2]) * 60 + int(b[3:]) - int(a[:2]) * 60 - int(a[3:])) // bar
    return (f"Выход по средней цене окна [{a}; {b}): позиция уходит равными долями по открытию каждого из {n} баров окна, цена выхода — среднее "
            f"этих открытий; нет бара окна — его доля уходит по открытию следующего имеющегося бара; комиссия — на каждом баре хвоста; стоп, цель, "
            f"возврат к уровню и встречное событие в хвосте не проверяются.")


def _vyhod_rost(v):
    """Фраза о выходе по первому растущему бару (`vyhod_rost`; ДОП7)."""
    return (f"Утренний выход: у длинной позиции, открытой в прошлые дни, в день выхода решение о выходе принимается на закрытии первого бара "
            f"этой бумаги с началом не раньше {v['s']}, у которого закрытие выше открытия; исполнение — по открытию следующего бара; нет такого "
            f"бара до бара с началом {v['do']} — позиция уходит по открытию бара {v['do']}; стоп и цель не затрагиваются.")


def _vyhod_plyus(v):  # фраза о закреплении плюса утром (ДОП9)
    return (f"Закрепление плюса утром: у длинной позиции, открытой в прошлые дни, в день выхода на закрытии каждого бара этой бумаги с началом от {v['s']} "
            f"до {v['do']} (не включая), после которого есть ещё бар до выхода по времени, проверяется: закрытие выше закрытия последнего бара "
            f"дня входа не меньше чем на {_n(v['porog_pct'])} % (по логарифму); при первом таком баре выход — по открытию следующего бара; иначе — по времени.")


def _sila(op):
    """Чем мерится сила события (для «не больше N бумаг» и предела ночных бумаг)."""
    if op.get("sila_po") == "obem":
        return ("объём бара, делённый на средний объём (баров того же времени дня, если задан фильтр по объёму того же времени, иначе за 20 "
                "прошлых торговых дней)")
    return "|закрытие − X| / ATR" if op["strategiya"] == "S5" else "|закрытие − VWAP| / ATR"


def _vyhody(op):
    s = []
    if op["perenos"]:
        k = op.get("derzhat_dnej")
        s.append(f"Позиция переносится через ночь и закрывается по цене открытия первого бара, начавшегося не раньше {op['vremya_vyhoda']}, "
                 f"на {k}-й торговый день бумаги после дня {'события' if op.get('vhod_s') else 'входа'}." if k else "Позиция переносится через ночь, по времени не закрывается.")
    else:
        s.append(f"Ночью позиции нет: с открытия первого бара, начавшегося не раньше {op['vremya_vyhoda']}, позиция равна нулю; входов позже нет.")
    if op.get("vyhod_okno"):
        s.append(_vyhod_okno(op["vyhod_okno"], BAR[op["tf"]][1], op["strategiya"]))
    if op.get("vyhod_rost"):
        s.append(_vyhod_rost(op["vyhod_rost"]))
    if op.get("vyhod_plyus"): s.append(_vyhod_plyus(op["vyhod_plyus"]))  # noqa: E701
    if op["vyhod_uroven"]:
        s.append("Выход «возврат к уровню»: " + {("S5", "otskok"): f"закрытие достигло соседнего уровня дня в сторону сделки ({_lestnica(op) if 'urovni' in op else ''})",
                                               ("S5", "proboj"): "закрытие вернулось за пробитый уровень",
                                               ("S6", "otskok"): "закрытие дошло до VWAP",
                                               ("S6", "proboj"): "закрытие вернулось за VWAP"}[(op["strategiya"], op["rezhim"])] + ".")
    for pole, tx in (("stop_atr", "стоп: закрытие хуже цены входа на {} ATR дня входа"), ("cel_atr", "цель: закрытие лучше цены входа на {} ATR"),
                     ("maks_barov", "выход по времени: после {} баров в позиции"),
                     ("stop_pct", "стоп по бумаге на итоговой позиции: закрытие хуже цены входа (открытие первого бара отрезка позиции) на {} %; "
                                  "после него позиции нет до конца отрезка, повторного входа нет")):
        if op.get(pole):
            t = tx.format(_n(op[pole]))
            s.append(t[0].upper() + t[1:] + ".")
    if op.get("chast_vyhod"):
        s.append(_chast_vyhod(op["chast_vyhod"]))
    if op.get("predel_ubytka_dnya_pct"):
        s.append(_predel_dnya(op["predel_ubytka_dnya_pct"]))
    s.append("Встречное событие закрывает позицию, не переворачивает; бумага, вышедшая на баре, на нём же не входит.")
    return [x for t in s for x in _abzac(t)]


def _razmer(op):
    s = [f"Размер: доля капитала на бумагу — {_n(op['razmer'])}/17" + (f" × 17/{op.get('top_n') or op.get('predel_nochi')}" if op["ves"] == "1/N" else "")
         + " (портфель — равные веса, делитель 17, плеча нет)."]
    if op.get("top_n"):
        s.append(f"Одновременно открыто не больше {op['top_n']} бумаг; при нехватке мест — события с наибольшей силой, при равенстве — по алфавиту.")
    if op.get("top_n") or op.get("predel_nochi") or op.get("sila_po") == "obem":
        s.append(f"Сила события: {_sila(op)}." if op.get("sila_po") == "obem" or op.get("predel_nochi") else "")
    if op.get("predel_nochi"):
        s.append(f"В ночных правилах (с переносом через ночь; база и второе правило вместе) одновременно не больше {op['predel_nochi']} бумаг: "
                 f"из отрезков, начинающихся в один момент, принимаются сильнейшие (при равенстве — по алфавиту), непринятый отрезок не "
                 f"открывается; правила без переноса предел не трогает.")
    s = [x for x in s if x]
    if op.get("dopusk_bumagi"):
        d = op["dopusk_bumagi"]
        s.append(f"Допуск бумаги: сумма её результатов за {d['okno_dnej']} прошлых дней больше {_n(d['porog'])}.")
    if op.get("otbor_bumag"):
        s.append(_otbor_bumag(op["otbor_bumag"]))
    if op.get("ves_atr"):
        s.append(_ves_atr(op["ves_atr"]))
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


def _vtoroe_vyhod(v2, bar=60):
    """Выходы второго правила: перенос и срок, возврат к VWAP/уровню, стоп, цель, число баров, выход по окну."""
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
    if v2.get("vyhod_okno"):
        s.append(", " + _vyhod_okno(v2["vyhod_okno"], bar).rstrip(".").replace("Выход по", "выход по", 1))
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
                  + (f" (вид {v2['urovni_vid']})" if v2.get("urovni_vid") else "")
                  + (f" (период H, L, C: {PERIOD[v2['urovni_period']]})" if v2.get("urovni_period") else "")
                  + (f", не больше {v2['top_n']} бумаг (события одного момента — по силе, между моментами — кто раньше)" if v2.get("top_n") else "")
                  + (", с подтверждением закрытием бара" if v2.get("podtverzhdenie") else "")
                  + (f", порог {_n(v2['otkl_atr'])}·ATR" if "otkl_atr" in v2 else "")
                  + (f", фильтры: {'; '.join(fl)}" if fl else "")
                  + _vtoroe_vyhod(v2, BAR[op["tf"]][1])
                  + f"); итоговая позиция = размер · max({_n(vt['ves_pervogo'])} · позиция первого правила, позиция второго).")


def pravila_slovami(op):
    """Строки заготовки раздела 2.3 по полям описания `op` (канонический JSON): уровни/отклонение, бары, подтверждение, фильтры, окно входа,
    исполнение, выход, перенос, число бумаг, размер, комиссия, второе правило."""
    proverit_polya(op)
    bar, _ = BAR[op["tf"]]
    s = _abzac(f"{op['strategiya']}: сигналы и сделки на {bar}; «день» — бары с началом 10:00–18:59, торги выходных исключены. "
               + (_urovni_tekst(op) if op["strategiya"] == "S5" else ""))
    s += _sobytie_s5(op) if op["strategiya"] == "S5" else _sobytie_s6(op)
    s += _abzac(f"Входы — только на барах с началом в [{op['okno_vhoda'][0]}; {op['okno_vhoda'][1]}).")
    s += _filtry(op)
    s += _ispolnenie(op)
    s += _vyhody(op) + _razmer(op) + _vtoroe(op)
    if op.get("portfel") is not None:
        import luchshij_c_portfel as PF  # ленивый импорт: модуль портфеля берёт `NAZVANIYA` отсюда
        s += PF.slovami(op)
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


NAZVANIYA = {  # имя параметра сдвига (`luchshij_c_ustoj.sosedi`) → русское название; неизвестное имя — отказ сборки, не обрезка
    "otkl_atr": "порог отклонения от VWAP, ATR", "filtr_obem": "порог объёма, ×", "stop_atr": "стоп, ATR", "cel_atr": "цель, ATR",
    "top_n": "не больше бумаг", "maks_barov": "выход по времени, баров", "derzhat_dnej": "держать дней", "filtr_shirina": "ширина сигнала, бумаг",
    "stop_pct": "стоп по бумаге, %", "predel_nochi": "предел ночных бумаг", "predel_ubytka_dnya_pct": "предел убытка дня, %",
    "vyhod_rost": "утренний выход по росту", "vyhod_rost.s": "выход по росту, с", "vyhod_rost.do": "выход по росту, не позже",
    "vyhod_plyus": "закрепление плюса утром", "vyhod_plyus.porog_pct": "закрепление плюса, порог, %", "vyhod_plyus.s": "закрепление плюса, с", "vyhod_plyus.do": "закрепление плюса, до",
    "vyhod_okno": "окно выхода", "vremya_vyhoda": "время выхода", "vhod_s": "отложенный вход, не раньше",
    "okno_vhoda[0]": "окно сигнала, начало", "okno_vhoda[1]": "окно сигнала, конец", "trend_sma": "длина SMA тренда", "rynok_sma": "длина SMA индекса",
    "urovni": "уровень", "propusk_indeks.porog_pct": "порог падения индекса, %", "propusk_indeks.rost_pct": "порог роста индекса, %",
    "propusk_pered_pereryvom": "пропуск перед перерывом, дней", "ves_pervogo": "вес первого правила",
    "otbor_bumag.okno_mes": "окно отбора бумаг, мес.", "otbor_bumag.top_k": "отбор: сколько бумаг", "otbor_bumag.shag": "шаг пересчёта отбора",
    "tf_sobytij": "таймфрейм событий", "filtr_rynok": "фильтр по индексу",
    "ryad_signala": "ряд сигнала", "ryad_signala.sdvig": "сдвиг индекса ряда, шагов сетки", "ryad_signala.indeks": "индекс ряда сигнала",
    "otbor_bumag": "отбор бумаг", "propusk_indeks": "пропуск по индексу", "ves_atr.dnej": "окно ATR для веса, дней", "chast_vyhod.cel_atr": "цель частичного выхода, ATR", "chast_vyhod.dolya": "доля частичного выхода"}
VTOROE = "vtoroe."
PORTFEL = "portfel."
SOKRASHCHENIYA = {"Порог отклонения от VWAP, ATR": "Откл. от VWAP, ATR", "Окно сигнала, начало": "Окно, начало",
                  "Окно сигнала, конец": "Окно, конец"}  # только для строк длиннее 60 знаков (портфель с вторым правилом)


def opisat_soseda(parametr, kuda):
    """Строка «Название: было → стало» по имени параметра и подписи «было→стало»; второе правило — «(второе правило)». Неизвестное имя или
    подпись без «→» — `OtkazTeksta` (имя латиницей и обрезка в пакет не попадают)."""
    portfel = parametr.startswith(PORTFEL)  # приставка «portfel.» — сдвиг всего портфеля (ДОП6 раздел 6)
    imya_p = parametr[len(PORTFEL):] if portfel else parametr
    vtoroe = imya_p.startswith(VTOROE)
    imya = NAZVANIYA.get(imya_p[len(VTOROE):] if vtoroe else imya_p)
    if imya is None or "→" not in str(kuda):
        raise OtkazTeksta(f"у соседа {parametr!r} ({kuda!r}) нет русского названия или подписи «было→стало»")
    nazv = imya[0].upper() + imya[1:]
    hvost = (" (второе правило)" if vtoroe else "") + (" (портфель)" if portfel else "") + f": {str(kuda).replace('→', ' → ')}"
    if len(nazv + hvost) > SHIRINA:  # длинное название — короче, смысл тот же (Ц19п); не помогло — строка отказом в `stroka`
        nazv = SOKRASHCHENIYA.get(nazv, nazv)
    return nazv + hvost


def tablica_sosedej(stroki, baza):
    """Соседи (строки `ustoj_prosmotry.csv` одной базы): на соседа две строки — «название: было → стало» и под ней Шарп R, Шарп V, мера V (%);
    каждая строка ≤ 60 знаков, длиннее — `ValueError`. Итог (доля Шарпа V > 0 и с тем же знаком, что у базы) — вне таблицы."""
    st = [stroka("Сосед: параметр, было → стало"), stroka("  R — Шарп разработки; V — Шарп проверки; мера V, %")]
    for r in stroki:
        st.append(stroka(opisat_soseda(r["parametr"], r["kuda"])))
        st.append(stroka(f"  R {z(_f(r['R_sharpe_ew']))}; V {z(_f(r['V_sharpe_ew']))}; мера V, % {z(100 * _f(r['V_mera']), 1)}"))
    return st


def _f(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def perenos(stroki, shirina=100):
    """Прозу вне блоков ``` длиннее `shirina` знаков переносит по словам (отступ «- » сохраняется); блоки не трогает."""
    vyh, v_bloke = [], False
    for ln in stroki:
        if ln.startswith("```"):
            v_bloke = not v_bloke
        if v_bloke or len(ln) <= shirina or ln.startswith("```"):
            vyh.append(ln)
            continue
        otstup = " " * 2 if ln.startswith("- ") else ""
        vyh += textwrap.wrap(ln, width=shirina, subsequent_indent=otstup, break_long_words=False, break_on_hyphens=False)
    return vyh
