"""L9a: разделы 1–5 отчёта — таблицы 1 и 2, определения, таблицы 3 и 3б, таблица 4. Все числа — из таблиц."""
import re

from l9_format import NET, Otkaz, fmt, fmt_kak_est, md_table, ochistit, stroka

NAZV = {  # показатель в l6_svod → (название, знаков, в процентах)
    "sharpe_skhema_pechati": ("Шарп (по схеме печати)", 3, False),
    "dohodnost_pct": ("Доходность, % годовых", 2, True),
    "ekspoziciya_pct": ("Экспозиция", 2, True),
    "sdelok_v_god": ("Сделок в год", 2, False),
    "prosadka_pct": ("Просадка", 2, True),
    "dolya_pribylnyh_dnej_pct": ("Доля прибыльных (дней в позиции)", 2, True),
    "korrelyaciya": ("Корреляция доходностей S5 и S6", 2, False),
}
OSNOVA = {"vhody_iz_nulya": "входы из нулевой позиции", "otrezki_odnogo_znaka":
          "отрезки позиции одного знака (разворот — два)", "dni_s_poziciej": "дни в позиции с положительной доходностью",
          "sdelki": "сделки с положительным результатом после комиссии"}
DELITEL = {"4_kalendarnyh_goda": "на 4 календарных года", "n_dnej/252": "на число дней, делённое на 252", "": ""}
USRED = {"srednee_po_17": "среднее по всем бумагам", "srednee_po_bumagam_s_poziciyami": "среднее по бумагам с позициями",
         "portfel_celikom": "сумма по портфелю целиком", "vse_vmeste": "все дни (сделки) всех бумаг вместе"}
POKAZ_OPR = {"sdelok_v_god": "Сделок в год", "dolya_pribylnyh": "Доля прибыльных, %"}
MASSIV = {"ret": ("Доходность, % годовых", True), "exp": ("Экспозиция", True), "wr": ("Доля прибыльных", True),
          "mdd": ("Просадка", True), "tpy": ("Сделок в год", False)}
DA = {"да": "да", "нет": "нет"}


def tablica1(dannye, period, nomer, podpis):
    """Таблица 1/2: шесть показателей S5, шесть S6 и корреляция — напечатано и воспроизведено."""
    rows = [r for r in dannye["l6_svod"] if r["period"] == period]
    if len(rows) != 13:
        raise Otkaz(f"в l6_svod для периода {period} строк {len(rows)}, нужно 13")
    out, vne = [f"### Таблица {nomer}. {podpis}", ""], []
    stroki = []
    for r in rows:
        imya, nd, pct = NAZV[r["pokazatel"]]
        pref = "" if r["strategiya"] == "S5-S6" else f"{r['strategiya']}: "
        stroki.append([pref + imya, fmt_kak_est(r["napechatano"], pct), fmt(r["vosproizvedeno"], nd, pct),
                       fmt(r["otklonenie_pct"], 2, True, True), r["v_predelah_5pct"]])
        if r["v_predelah_5pct"] != "да" or r["prichina"]:
            vne.append((pref + imya, r))
    out += md_table(["Показатель", "Напечатано", "Воспроизведено", "Отклонение, %", "В пределах ±5 %"], stroki)
    v = sum(r["v_predelah_5pct"] == "да" for r in rows)
    out += ["", f"В пределах ±5 %: {v} из {len(rows)}."]
    for imya, r in vne:
        gde = "Вне ±5 %" if r["v_predelah_5pct"] != "да" else "В пределах ±5 %, но с пометкой"
        out.append(f"- {gde}: {imya}. Причина из таблицы: {ochistit(r['prichina']) or NET}. "
                   f"При округлении до напечатанных знаков совпадает: {r['sovpadaet_pri_okruglenii']}.")
    return out + [""]


def opredeleniya(dannye):
    """Раздел 3: определения сделок в год и доли прибыльных; сверка со скриптом рисунка."""
    out = ["## 3. Сделки в год и доля прибыльных: откуда числа", ""]
    st = []
    for r in dannye["l6_opredeleniya"]:
        slova = f"{OSNOVA[r['osnova']]}; {USRED[r['usrednenie']]}"
        if DELITEL[r["delitel"]]:
            slova += f"; {DELITEL[r['delitel']]}"
        nap = f"{fmt_kak_est(r['napechatano_S5'])} / {fmt_kak_est(r['napechatano_S6'])}"
        st.append([POKAZ_OPR[r["pokazatel"]], slova, fmt(r["S5"], 2), fmt(r["S6"], 2), nap,
                   DA[r["stoit_v_per_ticker_stats"]]])
    out += md_table(["Показатель", "Как считается", "S5", "S6", "Напечатано (S5 / S6)",
                     "Это определение стоит в напечатанном"], st)
    out += ["", "Сверка со скриптом рисунка (числа в скрипте вписаны вручную; сравнение со средним по бумагам "
            "из файла напечатанных показателей по бумагам):", ""]
    fs = []
    for r in dannye["l6_fig41_sverka"]:
        imya, pct = MASSIV[r["massiv"]]
        fs.append([r["strategiya"], imya, fmt_kak_est(r["v_fig"], pct), fmt(r["srednee_csv"], 2, pct),
                   fmt(r["okrugleno_do_1"], 1, pct), DA[r["sovpadaet"]], fmt(r["srednee_nashe_neokrugl"], 2, pct)])
    out += md_table(["Стратегия", "Показатель", "В скрипте рисунка", "Среднее по файлу по бумагам",
                     "Округлено до одного знака", "Совпадает", "Наше среднее без округления"], fs)
    return out + [""]


_TP = {"P": "центральный уровень", "next_R": "следующий уровень R", "half_to_next": "половина пути до следующего"}
_SL = {"next_level": "следующий уровень", "next_level_half": "половина расстояния до следующего уровня"}
_PER = {"monthly": "месячные", "weekly": "недельные"}
_TYP = {"classic": "классические", "fibonacci": "Фибоначчи"}


_W = r"([^\s;,]+)"  # слово без пробела и знаков препинания
_NET_S5 = "pivot nan nan, фильтры nan; pivot tp nan sl nan"
_NET_S6 = "bias nan, фильтры nan; vwap sl_dev nan"


def _god_slovami(s):
    s = s.replace(_NET_S5, "поля сигнала и выхода не заданы в таблице")
    s = s.replace(_NET_S6, "смещение, фильтры и выход не заданы в таблице")
    s = re.sub(rf"pivot tp {_W} sl {_W}", lambda m: f"выход по уровням: цель — {_TP.get(m[1], m[1])}, стоп — "
               f"{_SL.get(m[2], m[2])}", s)
    s = re.sub(rf"atr tp {_W} sl {_W}", r"выход по ATR: цель \1, стоп \2", s)
    s = re.sub(rf"vwap sl_dev {_W}", r"выход по VWAP: стоп-отклонение \1", s)
    s = re.sub(rf"pivot {_W} {_W},", lambda m: f"опорные уровни {_PER.get(m[1], m[1])} {_TYP.get(m[2], m[2])},", s)
    s = re.sub(rf"VWAP-окно {_W}, dev {_W}", r"окно VWAP \1, отклонение \2", s)
    s = re.sub(rf"bias {_W}", lambda m: "смещение " + {"ON": "вкл", "OFF": "выкл"}.get(m[1], m[1]), s)
    s = re.sub(rf"hold {_W}", r"удержание \1", s)
    return re.sub(r"(\d)\.(\d)", r"\1,\2", s)


def parametry_slovami(s):
    """Параметры по годам из l6_po_tikeram русскими словами; подряд идущие годы с одним набором сливаются."""
    gruppy = []
    for chast in s.split(" | "):
        god, _, ostalnoe = chast.partition(": ")
        ostalnoe = _god_slovami(ostalnoe)
        if gruppy and gruppy[-1][2] == ostalnoe:
            gruppy[-1][1] = god
        else:
            gruppy.append([god, god, ostalnoe])
    return "<br>".join(f"{a if a == b else a + '–' + b}: {t}" for a, b, t in gruppy)


def po_bumagam(dannye, period, nomer, podpis, chislo):
    """Таблица 3/3б: бумага × стратегия (все S5, затем все S6)."""
    rows = [r for r in dannye["l6_po_tikeram"] if r["period"] == period]
    out = [f"### Таблица {nomer}. {podpis}", ""]
    st = []
    for s in ("S5", "S6"):
        part = [r for r in rows if r["strategiya"] == s]
        if len(part) != chislo:
            raise Otkaz(f"l6_po_tikeram: {s}, период {period}: строк {len(part)}, нужно {chislo}")
        for r in part:
            net = r["pometka"] or None
            st.append([s, r["bumaga"], net or fmt(r["sharpe_torgovyj"], 3), net or fmt(r["sharpe_stavka"], 3),
                       fmt(r["dohodnost_god_pct"], 2, True), fmt(r["ekspoziciya_pct"], 2, True),
                       fmt(r["sdelok_vhodov"], 0), parametry_slovami(r["parametry_po_godam"])])
    out += md_table(["Стратегия", "Бумага", "Торговый Шарп (без ставки)", "Шарп с учётом ставки",
                     "Доходность, % годовых", "Экспозиция", "Входов за период",
                     "Параметры по годам (первая из десяти конфигураций ансамбля)"], st)
    return out + [""]


def po_godam(dannye):
    """Раздел 5: Шарп по годам, сделки за год; хвост 2026 — отдельной строкой."""
    out = ["## 5. Таблица 4. Шарп по годам", "", "Годы считаются срезом ряда за весь период (не пересборкой портфеля "
           "на строках года). Строка «хвост 2026» — отдельно, не годовой показатель.", ""]
    st, prim = [], []
    for r in dannye["l6_po_godam"]:
        god = r["god"] + (" (хвост)" if r["pometka"] and r["god"] == "2026" else "")
        st.append([r["strategiya"], god, r["dnej"], fmt(r["sharpe_ravnye_vesa"], 3), fmt(r["sharpe_skhema_pechati"], 3),
                   fmt(r["sharpe_torgovyj_ravnye_vesa"], 3), fmt(r["sharpe_torgovyj_skhema_pechati"], 3),
                   fmt(r["sdelok_vhodov_goda"], 0)])
        if r["pometka"]:
            prim.append(f"- {r['strategiya']}, {god}: {ochistit(r['pometka'])}.")
    out += md_table(["Стратегия", "Год", "Дней", "Шарп при равных весах", "Шарп по схеме печати",
                     "Торговый Шарп без ставки (равные веса)", "Торговый Шарп без ставки (схема печати)",
                     "Сделок за год (входов)"], st)
    return out + ["", *prim, ""]


def period_iz_svoda(dannye, period):
    """Подпись периода словами — из диапазона в l7_svod."""
    from l9_format import diapazon_slovami
    return diapazon_slovami(stroka(dannye["l7_svod"], variant="V0", strategiya="S5", period=period)["diapazon"])
